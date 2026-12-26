#!/usr/bin/env python3
"""
Rigorous Pack-4 Fair BF16 vs. W4-NF4 Precision & Semantic-Completeness Audit (8xB200 per size)
==============================================================================================
Runs directly on our unified v3b checkpoints (p3b_audio_{9b,27b}_stage01_bilingual_v3b) on the
exact same N=96 strictly unseen manipulation code tasks across BOTH BF16 and W4-NF4(g64) under:
  - Regime A (Qwen3.5 recommended low-temp coding): do_sample=True, temp=0.2, top_p=0.95, top_k=20, rp=1.0, max_new_tokens=2048
  - Regime B (Qwen3.5 official non-thinking default): do_sample=True, temp=0.6, top_p=0.95, top_k=20, rp=1.0, max_new_tokens=2048
  - Regime C (Old Pack-4 greedy anti-loop audit): do_sample=False, rp=1.05, max_new_tokens=1024

Computes complete syntax + AST semantic completeness + paired BF16-vs-NF4 agreement metrics,
plus saves paired side-by-side code dumps (including BF16-truncated & both-completed tasks).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from _paths import bootstrap_experiment_cli, default_data_dir, default_root

bootstrap_experiment_cli(__doc__, is_main=(__name__ == "__main__"))

import ast
import collections
import datetime
import json
import os
import re
import statistics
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

PY_BUILTINS_NON_API = {
    "print", "len", "range", "int", "float", "str", "bool", "list", "dict", "set", "tuple",
    "min", "max", "abs", "round", "sum", "sorted", "enumerate", "zip", "map", "filter",
    "isinstance", "type", "any", "all", "format", "repr", "open", "super", "object",
    "Exception", "ValueError", "RuntimeError", "AssertionError",
    "array", "asarray", "zeros", "ones", "eye", "linspace", "arange", "dot", "cross",
    "norm", "clip", "sqrt", "sin", "cos", "tan", "arctan2", "radians", "degrees",
    "append", "extend", "pop", "items", "keys", "values", "get", "update", "copy",
    "split", "strip", "join", "replace", "lower", "upper", "startswith", "endswith",
    "tolist", "reshape", "astype", "flatten", "squeeze", "mean", "std", "argmin", "argmax",
}

MOTION_VERBS = (
    "move", "goto", "go_to", "grasp", "pick", "place", "put", "drop", "release",
    "open", "close", "push", "pull", "slide", "pour", "rotate", "turn", "tilt",
    "lift", "lower", "approach", "retreat", "align", "insert", "extract", "press",
    "flip", "sweep", "wipe", "set_gripper", "set_pose", "set_joint", "set_ee",
    "set_arm", "set_position", "set_orientation", "execute", "step", "teleport",
    "reach", "follow", "translate", "orient", "home", "reset", "wait", "sleep",
    "stop", "hold", "attach", "detach", "scoop", "stir", "shake", "tap", "touch",
    "drag", "carry", "bring", "deliver", "stack", "unstack", "swing", "throw",
    "hit", "strike", "poke", "nudge", "shift", "adjust", "clamp", "unclamp",
    "grip", "ungrip", "screw", "unscrew", "fold", "unfold", "twist", "squeeze",
)

PERCEPTION_PREFIXES = (
    "get_", "detect", "find_", "grasp_point", "point", "bbox", "mask", "segment",
    "depth", "query", "lookup", "predict", "check_", "is_", "has_", "compute_",
    "calc_", "estimate", "observe", "sense", "scan", "locate", "identify", "som",
)

ROBOT_RECEIVERS = {"robot", "arm", "gripper", "ee", "env", "skill", "action", "manip", "ctrl", "controller", "agent", "hand", "base"}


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


def extract_code_and_xml(txt: str) -> tuple[bool, str, int]:
    mc = re.search(r"<parameter=code>(.*?)</parameter>", txt, flags=re.S) or re.search(r"```python\s*(.*?)```", txt, flags=re.S)
    xok = bool("<tool_call>" in txt or mc is not None)
    code = ""
    if mc is not None:
        code = mc.group(1).strip()
        outside_chars = len(txt) - (mc.end() - mc.start())
    else:
        outside_chars = len(txt)
        m = re.search(r"<tool_call>(.*?)</tool_call>", txt, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(1).strip())
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                code = str(args.get("code", "") if isinstance(args, dict) else "").strip()
                outside_chars = max(0, len(txt) - len(code))
            except Exception:
                pass
    return xok, code, outside_chars


def has_repetition_loop(txt: str, ngram: int = 32, min_repeats: int = 4) -> bool:
    if len(txt) < ngram * min_repeats:
        return False
    tail = txt[-1200:]
    counts: dict[str, int] = {}
    step = 8
    for i in range(0, len(tail) - ngram + 1, step):
        sub = tail[i:i + ngram]
        if len(sub.strip()) < 12:
            continue
        c = counts.get(sub, 0) + 1
        if c >= min_repeats:
            return True
        counts[sub] = c
    return False


def is_motion_call(full_name: str, base_name: str, recv_name: str) -> bool:
    bl = base_name.lower()
    if bl in PY_BUILTINS_NON_API:
        return False
    if any(bl.startswith(p) for p in PERCEPTION_PREFIXES):
        return False
    if any(bl == v or bl.startswith(v + "_") or bl.endswith("_" + v) or (len(v) >= 4 and v in bl) for v in MOTION_VERBS):
        return True
    if recv_name.lower() in ROBOT_RECEIVERS:
        return True
    return False


def is_perception_call(base_name: str) -> bool:
    bl = base_name.lower()
    return any(bl.startswith(p) for p in PERCEPTION_PREFIXES)


def extract_som_ids(code: str) -> list[int]:
    pats = [
        r"som_id\s*=\s*(\d+)",
        r"target_id\s*=\s*(\d+)",
        r"object_id\s*=\s*(\d+)",
        r"obj_id\s*=\s*(\d+)",
        r"grasp_point\s*\(\s*(\d+)",
        r"get_[a-z_]*\s*\(\s*(\d+)",
        r"som\s*\[\s*(\d+)\s*\]",
    ]
    ids = set()
    for p in pats:
        for m in re.finditer(p, code):
            ids.add(int(m.group(1)))
    return sorted(ids)


def analyze_generation(raw_txt: str, n_gen: int, max_new_tokens: int) -> dict:
    xok, code, outside_chars = extract_code_and_xml(raw_txt)
    trunc = bool(n_gen >= max_new_tokens)
    rep_loop = has_repetition_loop(raw_txt)
    som_ok = bool(re.search(r"som_id\s*=\s*\d+", code) or re.search(r"target_id\s*=\s*\d+", code) or re.search(r"grasp_point\s*\(\s*\d+", code))
    som_ids = extract_som_ids(code)

    ast_ok = False
    code_lines = 0
    comment_lines = 0
    api_calls = 0
    nonbuiltin_calls = 0
    motion_calls = 0
    perception_calls = 0
    call_names: list[str] = []

    if code:
        for ln in code.splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                comment_lines += 1
            else:
                code_lines += 1
        try:
            tree = ast.parse(code)
            ast_ok = True
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    api_calls += 1
                    fn = node.func
                    recv = ""
                    if isinstance(fn, ast.Name):
                        full_n = base_n = fn.id
                    elif isinstance(fn, ast.Attribute):
                        base_n = fn.attr
                        if isinstance(fn.value, ast.Name):
                            recv = fn.value.id
                            full_n = f"{recv}.{base_n}"
                        else:
                            full_n = base_n
                    else:
                        full_n = base_n = ""
                    if base_n:
                        call_names.append(full_n)
                        if base_n.lower() not in PY_BUILTINS_NON_API and recv.lower() not in ("np", "numpy", "math", "time", "json", "re"):
                            nonbuiltin_calls += 1
                        if is_motion_call(full_n, base_n, recv):
                            motion_calls += 1
                        elif is_perception_call(base_n):
                            perception_calls += 1
        except Exception:
            ast_ok = False

    return {
        "n_gen": n_gen,
        "xml_ok": xok,
        "ast_ok": ast_ok,
        "som_ok": som_ok,
        "som_ids": som_ids,
        "trunc": trunc,
        "rep_loop": rep_loop,
        "code_lines": code_lines,
        "comment_lines": comment_lines,
        "outside_code_chars": outside_chars,
        "api_calls": api_calls,
        "nonbuiltin_calls": nonbuiltin_calls,
        "motion_calls": motion_calls,
        "perception_calls": perception_calls,
        "call_names": call_names,
        "code": code,
        "raw_txt": raw_txt,
    }


def quantize_nf4_g64_inplace(model, device: torch.device) -> float:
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
        return round((quant_params * 0.515 + other_bytes) / (1024**3), 2)


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    toks = sorted(r["n_gen"] for r in records)
    valid = [r for r in records if r["ast_ok"]]
    nv = max(len(valid), 1)
    hist = collections.Counter()
    for r in valid:
        for cn in r["call_names"]:
            hist[cn] += 1
    return {
        "n": n,
        "xml_pct": round(100.0 * sum(r["xml_ok"] for r in records) / max(n, 1), 2),
        "ast_pct": round(100.0 * sum(r["ast_ok"] for r in records) / max(n, 1), 2),
        "som_pct": round(100.0 * sum(r["som_ok"] for r in records) / max(n, 1), 2),
        "trunc_pct": round(100.0 * sum(r["trunc"] for r in records) / max(n, 1), 2),
        "rep_loop_pct": round(100.0 * sum(r["rep_loop"] for r in records) / max(n, 1), 2),
        "avg_tokens": round(sum(toks) / max(n, 1), 1),
        "median_tokens": round(statistics.median(toks), 1) if toks else 0.0,
        "p95_tokens": toks[min(len(toks) - 1, int(0.95 * len(toks)))] if toks else 0,
        "n_ast_valid": len(valid),
        "avg_tokens_valid_only": round(sum(r["n_gen"] for r in valid) / nv, 1),
        "median_tokens_valid_only": round(statistics.median([r["n_gen"] for r in valid]), 1) if valid else 0.0,
        "avg_code_lines": round(sum(r["code_lines"] for r in valid) / nv, 2),
        "avg_comment_lines": round(sum(r["comment_lines"] for r in valid) / nv, 2),
        "avg_outside_code_chars": round(sum(r["outside_code_chars"] for r in valid) / nv, 1),
        "avg_api_calls": round(sum(r["api_calls"] for r in valid) / nv, 2),
        "avg_nonbuiltin_calls": round(sum(r["nonbuiltin_calls"] for r in valid) / nv, 2),
        "avg_motion_calls": round(sum(r["motion_calls"] for r in valid) / nv, 2),
        "avg_perception_calls": round(sum(r["perception_calls"] for r in valid) / nv, 2),
        "top_api_calls": hist.most_common(25),
    }


def compute_paired_agreement(bf_recs: list[dict], nf_recs: list[dict]) -> dict:
    assert len(bf_recs) == len(nf_recs)
    n = len(bf_recs)
    both_v = bf_only = nf_only = neither = 0
    bf_trunc_nf_ok = 0
    som_exact_all = som_exact_nonempty = nonempty_som_n = 0
    jaccards = []
    mot_ratios, cl_ratios, cm_ratios, tok_ratios = [], [], [], []
    bf_mot_paired, nf_mot_paired = [], []
    bf_cl_paired, nf_cl_paired = [], []
    bf_cm_paired, nf_cm_paired = [], []

    for b, f in zip(bf_recs, nf_recs):
        if b["trunc"] and f["ast_ok"]:
            bf_trunc_nf_ok += 1
        if b["ast_ok"] and f["ast_ok"]:
            both_v += 1
            sb, sf = set(b["som_ids"]), set(f["som_ids"])
            if sb == sf:
                som_exact_all += 1
            if sb or sf:
                nonempty_som_n += 1
                if sb == sf:
                    som_exact_nonempty += 1
                jaccards.append(len(sb & sf) / max(len(sb | sf), 1))
            else:
                jaccards.append(1.0)
            bf_mot_paired.append(b["motion_calls"]); nf_mot_paired.append(f["motion_calls"])
            bf_cl_paired.append(b["code_lines"]); nf_cl_paired.append(f["code_lines"])
            bf_cm_paired.append(b["comment_lines"]); nf_cm_paired.append(f["comment_lines"])
            if b["motion_calls"] > 0:
                mot_ratios.append(f["motion_calls"] / b["motion_calls"])
            if b["code_lines"] > 0:
                cl_ratios.append(f["code_lines"] / b["code_lines"])
            if b["comment_lines"] > 0:
                cm_ratios.append(f["comment_lines"] / b["comment_lines"])
            if b["n_gen"] > 0:
                tok_ratios.append(f["n_gen"] / b["n_gen"])
        elif b["ast_ok"] and not f["ast_ok"]:
            bf_only += 1
        elif not b["ast_ok"] and f["ast_ok"]:
            nf_only += 1
        else:
            neither += 1

    return {
        "n_tasks": n,
        "both_valid_pct": round(100.0 * both_v / max(n, 1), 2),
        "bf16_only_pct": round(100.0 * bf_only / max(n, 1), 2),
        "nf4_only_pct": round(100.0 * nf_only / max(n, 1), 2),
        "neither_valid_pct": round(100.0 * neither / max(n, 1), 2),
        "bf16_truncated_but_nf4_valid_count": bf_trunc_nf_ok,
        "n_both_valid": both_v,
        "som_id_exact_match_pct": round(100.0 * som_exact_all / max(both_v, 1), 2),
        "som_id_exact_match_nonempty_pct": round(100.0 * som_exact_nonempty / max(nonempty_som_n, 1), 2),
        "som_id_jaccard": round(sum(jaccards) / max(len(jaccards), 1), 4),
        "motion_call_ratio_mean": round(sum(mot_ratios) / max(len(mot_ratios), 1), 3) if mot_ratios else None,
        "motion_call_ratio_median": round(statistics.median(mot_ratios), 3) if mot_ratios else None,
        "code_line_ratio_mean": round(sum(cl_ratios) / max(len(cl_ratios), 1), 3) if cl_ratios else None,
        "code_line_ratio_median": round(statistics.median(cl_ratios), 3) if cl_ratios else None,
        "comment_line_ratio_median": round(statistics.median(cm_ratios), 3) if cm_ratios else None,
        "token_ratio_median": round(statistics.median(tok_ratios), 3) if tok_ratios else None,
        "paired_bf16_avg_motion_calls": round(sum(bf_mot_paired) / max(both_v, 1), 2),
        "paired_nf4_avg_motion_calls": round(sum(nf_mot_paired) / max(both_v, 1), 2),
        "paired_bf16_avg_code_lines": round(sum(bf_cl_paired) / max(both_v, 1), 2),
        "paired_nf4_avg_code_lines": round(sum(nf_cl_paired) / max(both_v, 1), 2),
        "paired_bf16_avg_comment_lines": round(sum(bf_cm_paired) / max(both_v, 1), 2),
        "paired_nf4_avg_comment_lines": round(sum(nf_cm_paired) / max(both_v, 1), 2),
    }


REGIMES = [
    ("regime_A_temp02_2048", {"do_sample": True, "temperature": 0.2, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0, "max_new_tokens": 2048}),
    ("regime_B_temp06_2048", {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0, "max_new_tokens": 2048}),
    ("regime_C_greedy_rp105_1024", {"do_sample": False, "repetition_penalty": 1.05, "max_new_tokens": 1024}),
]


@torch.no_grad()
def run_all_regimes(tag: str, model, tok, my_items: list[tuple[int, str, dict]], rank: int, world: int, device: torch.device) -> dict[str, list[dict]]:
    out_by_reg: dict[str, list[dict]] = {}
    for rname, gen_kw in REGIMES:
        t0 = time.perf_counter()
        local_recs = []
        max_nt = int(gen_kw["max_new_tokens"])
        for idx, tid, inp in my_items:
            if gen_kw.get("do_sample", False):
                torch.manual_seed(42 + idx)
                torch.cuda.manual_seed_all(42 + idx)
            g = model.generate(**inp, **gen_kw)
            new_ids = g[0, inp["input_ids"].shape[1]:]
            n_gen = int(new_ids.shape[0])
            raw_txt = tok.decode(new_ids, skip_special_tokens=True)
            rec = analyze_generation(raw_txt, n_gen, max_nt)
            rec["idx"] = idx
            rec["task_id"] = tid
            local_recs.append(rec)

        gathered = [None for _ in range(world)] if rank == 0 else None
        dist.gather_object(local_recs, gathered, dst=0)
        if rank == 0:
            merged = sorted([x for sub in gathered for x in sub], key=lambda d: d["idx"])
            out_by_reg[rname] = merged
            sm = summarize_records(merged)
            print(
                f"  [{tag:10s} | {rname:26s}] ({time.perf_counter()-t0:5.1f}s) "
                f"AST={sm['ast_pct']:5.2f}% SoM={sm['som_pct']:5.2f}% trunc={sm['trunc_pct']:5.2f}% loop={sm['rep_loop_pct']:5.2f}% | "
                f"tok avg={sm['avg_tokens']:5.1f} med={sm['median_tokens']:5.1f} | "
                f"lines={sm['avg_code_lines']:4.1f} cmts={sm['avg_comment_lines']:4.1f} api={sm['avg_api_calls']:4.1f} mot={sm['avg_motion_calls']:4.1f}",
                flush=True,
            )
        dist.barrier()
    return out_by_reg


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    size_tag = sys.argv[1].lower()  # "9b" or "27b"
    act_dir = Path(sys.argv[2])
    out_audit = Path(sys.argv[3])
    out_samples = Path(sys.argv[4])

    root = default_root()
    ckpt_dir = root / "ckpts" / f"p3b_audio_{size_tag}_stage01_bilingual_v3b"

    # Quick Part 3 check: Is MuJoCo / LIBERO installed in the B200 container?
    libero_check = {}
    if rank == 0:
        for mod_name in ("mujoco", "robosuite", "libero"):
            try:
                m = __import__(mod_name)
                libero_check[mod_name] = getattr(m, "__version__", "installed")
            except Exception as e:
                libero_check[mod_name] = f"unavailable ({type(e).__name__}: {e})"
        print(f"[PART-3 B200 LIBERO ENV CHECK] {json.dumps(libero_check)}", flush=True)

    unseen_rows = load_unseen_96(act_dir)
    assert len(unseen_rows) == 96, f"Expected 96 unseen rows, got {len(unseen_rows)}"

    proc = AutoProcessor.from_pretrained(str(ckpt_dir))
    proc.image_processor.max_pixels = 300000
    tok = proc.tokenizer

    my_items = []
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
        my_items.append((idx, row["task_id"], inp))

    # 1. Load BF16 v3b directly
    model = AutoModelForImageTextToText.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    bf16_vram_gb = round(torch.cuda.memory_allocated(device) / (1024**3), 2)
    bf16_recs = run_all_regimes(f"{size_tag.upper()}_BF16", model, tok, my_items, rank, world, device)

    # 2. Quantize in-place to W4-NF4 group-64
    nf4_vram_gb = quantize_nf4_g64_inplace(model, device)
    nf4_recs = run_all_regimes(f"{size_tag.upper()}_NF4", model, tok, my_items, rank, world, device)

    if rank == 0:
        audit = {
            "model_size": size_tag,
            "ckpt": ckpt_dir.name,
            "gpu": torch.cuda.get_device_name(0),
            "libero_env_check": libero_check,
            "vram_gb": {"BF16": bf16_vram_gb, "W4_NF4_g64": nf4_vram_gb},
            "regimes": {},
        }
        for rname, gen_kw in REGIMES:
            s_bf = summarize_records(bf16_recs[rname])
            s_nf = summarize_records(nf4_recs[rname])
            pair = compute_paired_agreement(bf16_recs[rname], nf4_recs[rname])
            audit["regimes"][rname] = {
                "decode_config": gen_kw,
                "BF16": s_bf,
                "W4_NF4_g64": s_nf,
                "paired_bf16_vs_nf4": pair,
            }
            print(
                f"  [PAIRED {size_tag.upper()} | {rname:26s}] both_valid={pair['both_valid_pct']}% bf_only={pair['bf16_only_pct']}% nf_only={pair['nf4_only_pct']}% | "
                f"SoM_exact={pair['som_id_exact_match_nonempty_pct']}% Jaccard={pair['som_id_jaccard']} | "
                f"mot_ratio(med)={pair['motion_call_ratio_median']} (BF={pair['paired_bf16_avg_motion_calls']} vs NF={pair['paired_nf4_avg_motion_calls']}) | "
                f"line_ratio(med)={pair['code_line_ratio_median']} tok_ratio(med)={pair['token_ratio_median']}",
                flush=True,
            )

        # Select rich paired side-by-side samples:
        # (a) 10 paired samples from old greedy rp=1.05 max_new_tokens=1024 (prioritizing BF16-truncated + both-completed!)
        g_bf = bf16_recs["regime_C_greedy_rp105_1024"]
        g_nf = nf4_recs["regime_C_greedy_rp105_1024"]
        trunc_idxs = [i for i in range(96) if g_bf[i]["trunc"]]
        both_ok_idxs = [i for i in range(96) if g_bf[i]["ast_ok"] and g_nf[i]["ast_ok"] and not g_bf[i]["trunc"]]
        # Pick up to 5 BF16-truncated tasks + 5 both-completed tasks spread across unseen families
        pick_greedy = trunc_idxs[:5]
        seen_fams = set()
        for i in both_ok_idxs:
            if len(pick_greedy) >= 10:
                break
            if g_bf[i]["task_id"] not in seen_fams:
                pick_greedy.append(i)
                seen_fams.add(g_bf[i]["task_id"])
        for i in both_ok_idxs:
            if len(pick_greedy) >= 10:
                break
            if i not in pick_greedy:
                pick_greedy.append(i)

        def _pack_pair(idx_i: int, rname: str) -> dict:
            b = bf16_recs[rname][idx_i]
            f = nf4_recs[rname][idx_i]
            return {
                "idx": idx_i,
                "task_id": b["task_id"],
                "regime": rname,
                "BF16": {k: b[k] for k in ("n_gen", "ast_ok", "som_ok", "som_ids", "trunc", "rep_loop", "code_lines", "comment_lines", "api_calls", "motion_calls", "code", "raw_txt")},
                "W4_NF4_g64": {k: f[k] for k in ("n_gen", "ast_ok", "som_ok", "som_ids", "trunc", "rep_loop", "code_lines", "comment_lines", "api_calls", "motion_calls", "code", "raw_txt")},
            }

        samples_out = {
            "model_size": size_tag,
            "ckpt": ckpt_dir.name,
            "greedy_rp105_1024_10paired": [_pack_pair(i, "regime_C_greedy_rp105_1024") for i in pick_greedy],
            "temp02_2048_8paired": [_pack_pair(i, "regime_A_temp02_2048") for i in pick_greedy[:8]],
            "temp06_2048_8paired": [_pack_pair(i, "regime_B_temp06_2048") for i in pick_greedy[:8]],
        }

        out_audit.parent.mkdir(parents=True, exist_ok=True)
        out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        out_samples.write_text(json.dumps(samples_out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nPACK4_FAIR_AUDIT_{size_tag.upper()}_COMPLETE -> {out_audit}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
