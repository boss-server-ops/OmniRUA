#!/usr/bin/env python3
"""
Remedy Pack 4 (8xB200, ~6 min):
Fair BF16 vs. NF4 Unseen-96 Audit with repetition_penalty=1.0 vs. 1.05 (max_new_tokens=1024)
=============================================================================================
Evaluates 9B_BF16, 9B_NF4, 27B_BF16, and 27B_NF4 on the EXACT SAME N=96 strictly unseen RUA tasks
under BOTH repetition_penalty=1.0 (raw greedy) and repetition_penalty=1.05 (anti-loop decoding),
reporting xml_pct, ast_pct, som_pct, trunc_pct, avg_tokens, vram_gb, gear1_hz, and gear2_ms_tok.
Also checks whether torchao / bitsandbytes is available in the container or $ROOT/pypkgs.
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
        if not ln.strip(): continue
        try: r = json.loads(ln)
        except Exception: continue
        tid = str(r.get("task_id", ""))
        if tid not in by_u or len(by_u[tid]) >= 16: continue
        imgs = []
        for p in (r.get("images") or []):
            ps = str(p)
            if os.path.exists(ps): imgs.append(ps)
            elif (act_dir / ps.lstrip("./")).exists(): imgs.append(str(act_dir / ps.lstrip("./")))
        ans = str(r.get("assistant_response", "")).strip()
        if not imgs or len(ans) < 30 or "<tool_call>" not in ans: continue
        by_u[tid].append({"task_id": tid, "system": str(r.get("system_prompt", "")).strip(), "user": str(r.get("user_prompt", "")).strip(), "images": imgs[:2]})
    return [row for tid in sorted(by_u.keys()) for row in by_u[tid]]


def eval_config(tag: str, ckpt_dir: Path, exit_layer: int, quant_nf4: bool, unseen_rows: list[dict], rank: int, world: int, device: torch.device) -> dict:
    proc = AutoProcessor.from_pretrained(str(ckpt_dir))
    proc.image_processor.max_pixels = 300000
    tok = proc.tokenizer

    model = AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    nf4_packed_vram_gb = None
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

    # Measure Gear-1 & Gear-2 latency cleanly on rank 0
    g1_ms = g2_ms = 0.0
    if rank == 0:
        tm = model.model.language_model
        dummy_ids = torch.randint(100, 1000, (1, 128), device=device)
        with torch.no_grad():
            for _ in range(5):
                _ = model(input_ids=dummy_ids, use_cache=True)
            pkv = model(input_ids=dummy_ids, use_cache=True).past_key_values
            nxt = torch.tensor([[500]], device=device)
            ts2 = []
            for _ in range(25):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                torch.cuda.synchronize(); ts2.append((time.perf_counter() - t0) * 1000.0)
                pkv = o.past_key_values
            ts2.sort(); g2_ms = ts2[12]

            emb = tm.embed_tokens(dummy_ids)
            pos_ids = torch.arange(128, device=device).unsqueeze(0).expand(3, 1, -1)
            pos_emb = tm.rotary_emb(emb, pos_ids)
            cm = torch.triu(torch.full((128, 128), torch.finfo(emb.dtype).min, device=device, dtype=emb.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
            ts1 = []
            for _ in range(25):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                h = emb
                for li in range(exit_layer):
                    ly = tm.layers[li]
                    h = ly(h, position_embeddings=pos_emb, attention_mask=(cm if getattr(ly, "layer_type", "") == "full_attention" else None), position_ids=pos_ids, use_cache=False)
                    if isinstance(h, tuple): h = h[0]
                torch.cuda.synchronize(); ts1.append((time.perf_counter() - t0) * 1000.0)
            ts1.sort(); g1_ms = ts1[12]

    # Pre-tokenize local unseen items once
    my_items = []
    for idx, row in enumerate(unseen_rows):
        if idx % world != rank: continue
        pils = [Image.open(p).convert("RGB") for p in row["images"]]
        msgs = []
        if row["system"]: msgs.append({"role": "system", "content": row["system"]})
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
        my_items.append(inp)

    out = {
        "tag": tag, "ckpt": ckpt_dir.name, "vram_gb": vram_gb,
        "gear1_llm_ms": round(g1_ms, 2), "gear1_llm_hz": round(1000.0 / max(g1_ms, 1e-3), 1),
        "gear2_ms_tok": round(g2_ms, 2),
        "by_rep_penalty": {},
    }

    for rp in (1.0, 1.05):
        xo = ao = so = tr = ts = cnt = 0.0
        for inp in my_items:
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=1024, do_sample=False, repetition_penalty=rp)
            new_ids = g[0, inp["input_ids"].shape[1]:]
            n_gen = int(new_ids.shape[0])
            gen = tok.decode(new_ids, skip_special_tokens=True)
            x1, a1, s1 = check_rua_code(gen)
            xo += float(x1); ao += float(a1); so += float(s1); tr += float(n_gen >= 1024); ts += float(n_gen); cnt += 1.0
        rx, ra, rs, rt, rts, rc = all_reduce_sum([xo, ao, so, tr, ts, cnt], device)
        entry = {
            "n": int(rc),
            "xml_pct": round(100.0 * rx / max(rc, 1.0), 2),
            "ast_pct": round(100.0 * ra / max(rc, 1.0), 2),
            "som_pct": round(100.0 * rs / max(rc, 1.0), 2),
            "trunc_pct": round(100.0 * rt / max(rc, 1.0), 2),
            "avg_tokens": round(rts / max(rc, 1.0), 1),
        }
        out["by_rep_penalty"][f"{rp:.2f}"] = entry
        if rank == 0:
            print(
                f"  [PACK-4 {tag:10s} rp={rp:.2f}] VRAM={vram_gb:5.2f}GB | Gear1={out['gear1_llm_hz']:4.1f}Hz | "
                f"AST={entry['ast_pct']:5.2f}% SoM={entry['som_pct']:5.2f}% trunc={entry['trunc_pct']:5.2f}% avg_tok={entry['avg_tokens']:5.1f}",
                flush=True,
            )

    del model
    torch.cuda.empty_cache()
    dist.barrier()
    return out


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    env_pkgs = {}
    for pkg in ("bitsandbytes", "torchao", "autoawq", "gptqmodel"):
        try:
            m = __import__(pkg)
            env_pkgs[pkg] = getattr(m, "__version__", "installed")
        except Exception as e:
            env_pkgs[pkg] = f"unavailable ({e})"
    if rank == 0:
        print("[PACK-4 ENV QUANT PKGS]", json.dumps(env_pkgs), flush=True)

    root = default_root()
    act_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (default_data_dir() / "act")
    unseen_rows = load_unseen_96(act_dir)
    assert len(unseen_rows) == 96, f"Expected 96 unseen rows, got {len(unseen_rows)}"

    ckpt_9b = root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v2"
    ckpt_27b = root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v2"

    results = {"gpu": torch.cuda.get_device_name(0), "quant_pkgs": env_pkgs, "configs": {}}
    for tag, cdir, el, qnf4 in [
        ("9B_BF16", ckpt_9b, 20, False),
        ("9B_NF4", ckpt_9b, 20, True),
        ("27B_BF16", ckpt_27b, 32, False),
        ("27B_NF4", ckpt_27b, 32, True),
    ]:
        results["configs"][tag] = eval_config(tag, cdir, el, qnf4, unseen_rows, rank, world, device)

    if rank == 0:
        out_p = root / "evals" / "remedy_pack4_pareto_reppen.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\nREMEDY_PACK4_COMPLETE_JSON:", json.dumps(results), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
