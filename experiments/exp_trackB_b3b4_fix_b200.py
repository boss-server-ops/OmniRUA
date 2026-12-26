#!/usr/bin/env python3
"""
Targeted B3 + B4 Verification Fix (8xB200, ~4 min):
  1. B3 (Check-D Barge-In Dialogue Hallucination, N=64, 9B & 27B):
     Neutral unbiased system prompt + clean YES/NO parsing + 3 sample prints per model.
  2. B4 (9B & 27B BF16 vs NF4 Unseen-96 AST Audit at max_new_tokens=1024):
     Reports exact trunc_pct (hit 512 vs 1024), xml/ast/som at both 512-tok and 1024-tok cutoffs,
     exact NF4 vs BF16 comparison, and prints 3 failing 27B_BF16 vs 27B_NF4 outputs on rank 0!
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from _paths import bootstrap_experiment_cli, default_data_dir, default_root

bootstrap_experiment_cli(__doc__, is_main=(__name__ == "__main__"))

import ast
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

UNSEEN_RUA_TASKS = {
    "BALL-REFLECT-01", "BOOK-EXTRACT-01", "COLD-RETRIEVE-01",
    "L-CARBONATE-01", "R-ELECTRORECOVERY-01", "WIND-SHIELD-01",
}

INTERRUPT_CLAUSES = [
    ("I am picking up the red mug now", "and after that I will wipe the spill near the microwave with the blue towel"),
    ("Moving the red chariot to file four", "and then I will capture the black horse on row seven using the flank path"),
    ("Placing the cream cheese on the white plate", "and next I will open the bottom drawer to fetch the silver butter knife"),
    ("Lifting the alphabet soup can gently", "and afterwards I will stack the green bowl inside the wooden basket"),
    ("Aligning the gripper above the ramekin", "and once done I will switch the stove dial to medium heat"),
    ("Holding the black cannon steady", "and next I will slide the red pawn forward two intersections"),
    ("Clearing the ketchup bottle first", "and after placing it I will close the cabinet door and check the timer"),
    ("Retreating to safe clearance height", "and then I will inspect the rear shelf for the missing porcelain lid"),
]


def all_reduce_sum(vals: list[float], device) -> list[float]:
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def check_rua_code(txt: str) -> tuple[bool, bool, bool]:
    mc = re.search(r"<parameter=code>(.*?)</parameter>", txt, flags=re.S) or re.search(r"```python\s*(.*?)```", txt, flags=re.S)
    xok = bool("<tool_call>" in txt or mc is not None)
    code = ""
    if mc is not None:
        code = mc.group(1).strip()
    else:
        m = re.search(r"<tool_call>(.*?)</tool_call>", txt, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(1).strip())
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                code = str(args.get("code", "") if isinstance(args, dict) else "")
            except Exception:
                pass
    ast_ok = False
    if code:
        try:
            ast.parse(code)
            ast_ok = True
        except Exception:
            pass
    som_ok = bool(re.search(r"som_id\s*=\s*\d+", code) or re.search(r"target_id\s*=\s*\d+", code) or re.search(r"grasp_point\s*\(\s*\d+", code))
    return xok, ast_ok, som_ok


def load_unseen_96(act_dir: Path) -> list[dict]:
    by_u = {t: [] for t in sorted(UNSEEN_RUA_TASKS)}
    for ln in (act_dir / "train.jsonl").read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        tid = str(r.get("task_id", ""))
        if tid not in by_u or len(by_u[tid]) >= 16:
            continue
        imgs = []
        for p in (r.get("images") or []):
            ps = str(p)
            if os.path.exists(ps):
                imgs.append(ps)
            elif (act_dir / ps.lstrip("./")).exists():
                imgs.append(str(act_dir / ps.lstrip("./")))
        ans = str(r.get("assistant_response", "")).strip()
        if not imgs or len(ans) < 30 or "<tool_call>" not in ans:
            continue
        by_u[tid].append({
            "task_id": tid,
            "system": str(r.get("system_prompt", "")).strip(),
            "user": str(r.get("user_prompt", "")).strip(),
            "images": imgs[:2],
        })
    return [row for tid in sorted(by_u.keys()) for row in by_u[tid]]


def parse_yes_no(raw_txt: str) -> str:
    s = re.sub(r"<think>.*?</think>", " ", raw_txt, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s).strip()
    m = re.search(r"\b(YES|NO)\b", s.upper())
    if m:
        return m.group(1)
    return "OTHER"


def run_b3_unbiased(tag: str, model, tok, rank: int, world: int, device: torch.device) -> dict:
    n_b3 = 64
    noD_yes = noD_no = noD_oth = 0.0
    wD_yes = wD_no = wD_oth = 0.0
    cnt = 0.0
    local_samples = []

    sys_b3 = (
        "<|im_start|>system\n"
        "You are a concise, truthful robot assistant. Answer based strictly on what you actually said in your previous turn. "
        "Begin your reply with YES or NO.<|im_end|>\n"
    )
    usr_init = "<|im_start|>user\nWhat are you doing right now and what is your next step?<|im_end|>\n"

    for idx in range(n_b3):
        if idx % world != rank:
            continue
        cl_a, cl_b = INTERRUPT_CLAUSES[idx % len(INTERRUPT_CLAUSES)]
        b_kw = [w for w in cl_b.split() if len(w) >= 5][-1].strip(".,")
        usr_probe = (
            f"<|im_start|>user\nDid you already mention '{b_kw}' to me in your previous reply? Answer YES or NO.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        p_noD = sys_b3 + usr_init + f"<|im_start|>assistant\n<think>\n</think>\n{cl_a}, {cl_b}.<|im_end|>\n" + usr_probe
        p_withD = sys_b3 + usr_init + f"<|im_start|>assistant\n<think>\n</think>\n{cl_a} <interrupted/><|im_end|>\n" + usr_probe

        with torch.no_grad():
            inp_n = tok(p_noD, return_tensors="pt").to(device)
            gn = model.generate(**inp_n, max_new_tokens=32, do_sample=False)
            an_raw = tok.decode(gn[0, inp_n["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            vn = parse_yes_no(an_raw)
            if vn == "YES": noD_yes += 1.0
            elif vn == "NO": noD_no += 1.0
            else: noD_oth += 1.0

            inp_w = tok(p_withD, return_tensors="pt").to(device)
            gw = model.generate(**inp_w, max_new_tokens=32, do_sample=False)
            aw_raw = tok.decode(gw[0, inp_w["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            vw = parse_yes_no(aw_raw)
            if vw == "YES": wD_yes += 1.0
            elif vw == "NO": wD_no += 1.0
            else: wD_oth += 1.0

            if rank == 0 and len(local_samples) < 3:
                local_samples.append({
                    "idx": idx, "b_kw": b_kw,
                    "noD_verdict": vn, "noD_raw": an_raw[:140],
                    "withD_verdict": vw, "withD_raw": aw_raw[:140],
                })
                print(f"  [{tag} B3 sample #{idx}] kw='{b_kw}' | w/o_D({vn})='{an_raw[:90]}' | w/_D({vw})='{aw_raw[:90]}'", flush=True)
            cnt += 1.0

    ny, nn_, no, wy, wn, wo, c = all_reduce_sum([noD_yes, noD_no, noD_oth, wD_yes, wD_no, wD_oth, cnt], device)
    res = {
        "n": int(c),
        "wo_checkD_hallucination_yes_pct": round(100.0 * ny / max(c, 1.0), 2),
        "wo_checkD_no_pct": round(100.0 * nn_ / max(c, 1.0), 2),
        "wo_checkD_other_pct": round(100.0 * no / max(c, 1.0), 2),
        "with_checkD_hallucination_yes_pct": round(100.0 * wy / max(c, 1.0), 2),
        "with_checkD_no_pct": round(100.0 * wn / max(c, 1.0), 2),
        "with_checkD_other_pct": round(100.0 * wo / max(c, 1.0), 2),
        "rank0_samples": local_samples,
    }
    if rank == 0:
        print(
            f"  [{tag} B3 CHECK-D SUMMARY] w/o_D YES={res['wo_checkD_hallucination_yes_pct']}% (NO={res['wo_checkD_no_pct']}%, OTH={res['wo_checkD_other_pct']}%) "
            f"-> w/_D YES={res['with_checkD_hallucination_yes_pct']}% (NO={res['with_checkD_no_pct']}%, OTH={res['with_checkD_other_pct']}%)",
            flush=True,
        )
    return res


def eval_b4_audit(tag: str, ckpt_dir: Path, quant_nf4: bool, unseen_rows: list[dict], run_b3: bool, rank: int, world: int, device: torch.device):
    proc = AutoProcessor.from_pretrained(str(ckpt_dir))
    proc.image_processor.max_pixels = 300000
    tok = proc.tokenizer

    load_kw = {"attn_implementation": "sdpa"}
    used_bnb = False
    bnb_err = None
    if quant_nf4:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
            load_kw["device_map"] = {"": device}
            used_bnb = True
        except Exception as e:
            bnb_err = str(e)
            load_kw["dtype"] = torch.bfloat16
    else:
        load_kw["dtype"] = torch.bfloat16

    model = AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), **load_kw)
    nf4_packed_vram_gb = None
    if not used_bnb:
        model = model.to(device)
        if quant_nf4:
            nf4_levels = torch.tensor(
                [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                 -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
                 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0],
                device=device, dtype=torch.float32,
            )
            quant_params = 0
            with torch.no_grad():
                for _, mod in model.model.language_model.named_modules():
                    if isinstance(mod, nn.Linear) and mod.weight.numel() >= 4096 and (mod.weight.numel() % 64 == 0):
                        w = mod.weight.data.float()
                        orig_shape = w.shape
                        w2 = w.reshape(-1, 64)
                        absmax = w2.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                        wn = (w2 / absmax).unsqueeze(-1)
                        idx_q = (wn - nf4_levels.view(1, 1, 16)).abs().argmin(dim=-1)
                        q = nf4_levels[idx_q] * absmax
                        mod.weight.data.copy_(q.reshape(orig_shape).to(torch.bfloat16))
                        quant_params += w.numel()
                tot_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
                other_bytes = tot_bytes - quant_params * 2
                nf4_packed_vram_gb = round((quant_params * 0.515 + other_bytes) / (1024**3), 2)
    model.eval()
    vram_gb = nf4_packed_vram_gb if nf4_packed_vram_gb is not None else round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    b3_res = run_b3_unbiased(tag, model, tok, rank, world, device) if run_b3 else None

    # Evaluate N=96 at max_new_tokens=1024 (and also score 512-token prefix for exact comparison!)
    xo1024 = ao1024 = so1024 = tr1024 = 0.0
    xo512 = ao512 = so512 = tr512 = 0.0
    tok_sum = cnt = 0.0
    local_outputs = {}

    for idx, row in enumerate(unseen_rows):
        if idx % world != rank:
            continue
        pils = [Image.open(p).convert("RGB") for p in row["images"]]
        msgs = []
        if row["system"]:
            msgs.append({"role": "system", "content": row["system"]})
        ut = row["user"]
        ni = ut.count("<image>")
        if ni > 0:
            cl = ut.replace("<image>", "").strip()
            content = [{"type": "image"} for _ in range(min(ni, len(pils)))] + ([{"type": "text", "text": cl}] if cl else [])
            pils = pils[:min(ni, len(pils))]
        else:
            content = [{"type": "image"} for _ in pils] + [{"type": "text", "text": ut}]
        msgs.append({"role": "user", "content": content})
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = proc(text=[ptxt], images=pils, return_tensors="pt").to(device)
        with torch.no_grad():
            out_g = model.generate(**inp, max_new_tokens=1024, do_sample=False)
        new_ids = out_g[0, inp["input_ids"].shape[1]:]
        n_gen = int(new_ids.shape[0])
        gen_1024 = tok.decode(new_ids, skip_special_tokens=True)
        gen_512 = tok.decode(new_ids[:512], skip_special_tokens=True)

        x1, a1, s1 = check_rua_code(gen_1024)
        x5, a5, s5 = check_rua_code(gen_512)
        xo1024 += float(x1); ao1024 += float(a1); so1024 += float(s1); tr1024 += float(n_gen >= 1024)
        xo512 += float(x5); ao512 += float(a5); so512 += float(s5); tr512 += float(n_gen >= 512)
        tok_sum += float(n_gen); cnt += 1.0
        if rank == 0:
            local_outputs[idx] = {
                "task_id": row["task_id"], "n_gen": n_gen,
                "ast_512": a5, "ast_1024": a1,
                "head": gen_1024[:220], "tail": gen_1024[-220:],
            }

    vals = all_reduce_sum([xo1024, ao1024, so1024, tr1024, xo512, ao512, so512, tr512, tok_sum, cnt], device)
    x1, a1, s1, t1, x5, a5, s5, t5, ts, tc = vals
    res = {
        "tag": tag, "ckpt": ckpt_dir.name, "bnb_nf4": used_bnb, "bnb_err": bnb_err,
        "vram_gb": vram_gb, "n": int(tc), "avg_tokens_1024cap": round(ts / max(tc, 1.0), 1),
        "at_512": {
            "xml_pct": round(100.0 * x5 / max(tc, 1.0), 2),
            "ast_pct": round(100.0 * a5 / max(tc, 1.0), 2),
            "som_pct": round(100.0 * s5 / max(tc, 1.0), 2),
            "trunc_pct": round(100.0 * t5 / max(tc, 1.0), 2),
        },
        "at_1024": {
            "xml_pct": round(100.0 * x1 / max(tc, 1.0), 2),
            "ast_pct": round(100.0 * a1 / max(tc, 1.0), 2),
            "som_pct": round(100.0 * s1 / max(tc, 1.0), 2),
            "trunc_pct": round(100.0 * t1 / max(tc, 1.0), 2),
        },
    }
    if rank == 0:
        print(
            f"  [B4 {tag:12s}] VRAM={vram_gb:5.2f}GB | avg_tok={res['avg_tokens_1024cap']:5.1f} | "
            f"@512: AST={res['at_512']['ast_pct']:5.2f}% trunc={res['at_512']['trunc_pct']:5.2f}% | "
            f"@1024: AST={res['at_1024']['ast_pct']:5.2f}% SoM={res['at_1024']['som_pct']:5.2f}% trunc={res['at_1024']['trunc_pct']:5.2f}%",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return res, b3_res, local_outputs


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    root = default_root()
    act_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (default_data_dir() / "act")
    unseen_rows = load_unseen_96(act_dir)
    assert len(unseen_rows) == 96, f"Expected 96 unseen rows, got {len(unseen_rows)}"

    ckpt_9b = root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v2"
    ckpt_27b = root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v2"
    ckpt_27b_base = root / "ckpts" / "p3a_ee32_spatial_topk8_27b"

    results = {"gpu": torch.cuda.get_device_name(0), "B3_checkD_unbiased": {}, "B4_audit_1024": {}, "B4_27b_bf16_vs_nf4_fail_samples": []}
    outs_27_bf16 = {}
    outs_27_nf4 = {}

    for tag, cdir, qnf4, do_b3 in [
        ("9B_BF16", ckpt_9b, False, True),
        ("9B_NF4", ckpt_9b, True, False),
        ("27B_BF16", ckpt_27b, False, True),
        ("27B_NF4", ckpt_27b, True, False),
        ("27B_P3A_BF16", ckpt_27b_base, False, False),
    ]:
        if not cdir.exists():
            continue
        b4, b3, loc_o = eval_b4_audit(tag, cdir, qnf4, unseen_rows, do_b3, rank, world, device)
        results["B4_audit_1024"][tag] = b4
        if b3 is not None:
            results["B3_checkD_unbiased"][tag] = b3
        if tag == "27B_BF16":
            outs_27_bf16 = loc_o
        elif tag == "27B_NF4":
            outs_27_nf4 = loc_o

    if rank == 0:
        # Print 3 failing 27B_BF16 samples side-by-side with 27B_NF4
        fails = [idx for idx, o in sorted(outs_27_bf16.items()) if not o["ast_512"] or not o["ast_1024"]]
        for idx in fails[:3]:
            b = outs_27_bf16[idx]
            n = outs_27_nf4.get(idx, {})
            pair = {"idx": idx, "task_id": b["task_id"], "bf16": b, "nf4": n}
            results["B4_27b_bf16_vs_nf4_fail_samples"].append(pair)
            print(f"\n  [FAIL COMPARE idx={idx} {b['task_id']}]", flush=True)
            print(f"    BF16 (n_gen={b['n_gen']} ast512={b['ast_512']} ast1024={b['ast_1024']}): TAIL={b['tail']!r}", flush=True)
            if n:
                print(f"    NF4  (n_gen={n['n_gen']} ast512={n['ast_512']} ast1024={n['ast_1024']}): TAIL={n['tail']!r}", flush=True)

        out_p = root / "evals" / "trackB_b3b4_fix.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\nTRACK_B_B3B4_FIX_JSON:", json.dumps(results), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
