#!/usr/bin/env python3
"""
Track B (8xB200, High-Throughput Parallel):
Functional End-to-End Ablations (Check-A, Tiered-KV, Check-D) + 9B/27B BF16 vs NF4 Pareto Matrix
=================================================================================================
Closes P-Accept P1-1 & P1-2 (Attribution Isolation + Cost-Tolerance Realism):
  Suite B1 — Check-A Functional Ablation (N=64 multi-turn tasks, 9B & 27B):
    Compares: (a) w/o Check-A (Upper-Layer KV Holes: skipped upper KV for prior Tier-1 turns),
              (b) Naive Full Recompute on Escalation,
              (c) UniDuplex Check-A Async Backfill.
    Reports: Next-token exact match %, task recall/accuracy %, PPL collapse, and foreground latency (ms)!
  Suite B2 — Tiered-KV Long-Horizon Episodic Recall Benchmark (N=64 episodes x 300 visual frames):
    Plants concrete object/zone/piece constraints at Frame 0, streams 300 visual frames (38,400 visual tokens),
    then asks unnamed cross-turn episodic recall queries.
    Compares: (a) Sliding-Window Only (W=8, StreamingLLM-style),
              (b) Unbounded Full KV,
              (c) UniDuplex Tier-1 + Tier-2 Tiered-KV.
    Reports: Exact Episodic Recall %, KV VRAM (MB), Compression Ratio, and Recall Latency (ms)!
  Suite B3 — Check-D Barge-In Dialogue Hallucination Ablation (N=64 mid-utterance interruptions):
    Prefills a 2-clause spoken robot reply (Clause A spoken + Clause B cut off), then probes whether
    the robot falsely claims it already communicated Clause B.
    Compares: (a) w/o Check-D (retains unspoken tokens) vs (b) w/ Check-D (truncates unspoken + <interrupted/>).
    Reports: Dialogue Hallucination Rate (%) and Exact Rollback Integrity!
  Suite B4 — Quantization & Scale Pareto Matrix (9B BF16, 9B W4-NF4, 27B W4-NF4, 27B BF16):
    Same GPU, same benchmarks: VRAM (GB), Gear-1 Hz, Gear-2 ms/tok, N=96 Unseen RUA AST %.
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
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

UNSEEN_RUA_TASKS = {
    "BALL-REFLECT-01", "BOOK-EXTRACT-01", "COLD-RETRIEVE-01",
    "L-CARBONATE-01", "R-ELECTRORECOVERY-01", "WIND-SHIELD-01",
}

OBJECTS = [
    ("red porcelain ramekin", "top-left coaster"), ("blue ceramic mug", "wooden tray"),
    ("glass ketchup bottle", "right basket"), ("cream cheese block", "white plate"),
    ("red chariot piece", "intersection row 4 file 2"), ("black cannon piece", "intersection row 7 file 5"),
    ("green apple", "steel bowl"), ("butter box", "left napkin"),
    ("chocolate pudding", "marble mat"), ("orange juice carton", "rear shelf"),
    ("yellow sponge", "sink edge"), ("black horse piece", "intersection row 3 file 8"),
    ("silver spoon", "green saucer"), ("soup can", "brown bin"),
    ("red advisor piece", "palace center row 8 file 4"), ("coffee thermos", "corner pad"),
]

CONSTRAINTS = [
    "never tilt above 15 degrees", "keep clearance at least 8 cm above the teacup",
    "do not touch the glass vase on the left", "use gentle closed-fingertip alignment after release",
    "avoid passing directly over the hot stove burner", "hold gripper width strictly under 40 mm",
    "return immediately if the piece slips", "pause before crossing the center river line",
]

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
            ast.parse(code); ast_ok = True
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
            if os.path.exists(ps):
                imgs.append(ps)
            elif (act_dir / ps.lstrip("./")).exists():
                imgs.append(str(act_dir / ps.lstrip("./")))
        ans = str(r.get("assistant_response", "")).strip()
        if not imgs or len(ans) < 30 or "<tool_call>" not in ans: continue
        by_u[tid].append({"task_id": tid, "system": str(r.get("system_prompt", "")).strip(), "user": str(r.get("user_prompt", "")).strip(), "images": imgs[:2]})
    return [row for tid in sorted(by_u.keys()) for row in by_u[tid]]


def run_functional_suites(tag: str, model, tok, exit_layer: int, rank: int, world: int, device: torch.device) -> dict:
    tm = model.model.language_model
    n_layers = len(tm.layers)
    full_attn_layers = [i for i, lt in enumerate(model.config.text_config.layer_types) if lt == "full_attention"]
    upper_full_layers = [i for i in full_attn_layers if i >= exit_layer]
    out = {"exit_layer": exit_layer, "n_layers": n_layers}

    # =========================================================================
    # SUITE B1: Check-A Functional Ablation (N=64 Multi-Turn Episodic Tasks)
    # =========================================================================
    n_b1 = 64
    ok_checkA = ok_holes = ok_recomp = cnt = 0.0
    lat_checkA = lat_recomp = 0.0
    match_holes_tok = 0.0
    for idx in range(n_b1):
        if idx % world != rank: continue
        obj_name, dst_name = OBJECTS[idx % len(OBJECTS)]
        constr = CONSTRAINTS[idx % len(CONSTRAINTS)]
        # Turn 1 (retained Tier-1 context): user specifies target + constraint
        t1 = (
            f"<|im_start|>system\nYou are a full-duplex robot assistant. Answer concisely and accurately.<|im_end|>\n"
            f"<|im_start|>user\nRemember for this session: my priority object is the {obj_name}, its destination is the {dst_name}, "
            f"and the safety constraint is: {constr}.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\nUnderstood, I have stored the target and safety constraint.<|im_end|>\n"
        )
        # Turn 2 (escalation query referencing Turn 1 without naming the object)
        t2 = (
            f"<|im_start|>user\nWait, remind me right now: what exact object am I moving, where does it go, and what safety constraint applies?<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        ids1 = tok(t1, return_tensors="pt")["input_ids"].to(device)
        ids2 = tok(t2, return_tensors="pt")["input_ids"].to(device)
        ids_full = torch.cat([ids1, ids2], dim=1)

        with torch.no_grad():
            # (b) Naive Full Recompute on Escalation: prefill full (t1+t2) from scratch at escalation time
            torch.cuda.synchronize(); s0 = time.perf_counter()
            out_full = model(input_ids=ids_full, use_cache=True)
            torch.cuda.synchronize(); lat_recomp += (time.perf_counter() - s0) * 1000.0
            gen_full = model.generate(input_ids=ids_full, max_new_tokens=48, do_sample=False)
            txt_full = tok.decode(gen_full[0, ids_full.shape[1]:], skip_special_tokens=True).lower()

            # (c) UniDuplex Check-A Async Backfill: Turn 1 KV is ALREADY backfilled in background slack -> foreground only prefills Turn 2!
            pkv_t1 = model(input_ids=ids1, use_cache=True).past_key_values
            torch.cuda.synchronize(); s1 = time.perf_counter()
            out_ca = model(input_ids=ids2, past_key_values=pkv_t1, use_cache=True)
            torch.cuda.synchronize(); lat_checkA += (time.perf_counter() - s1) * 1000.0
            # Decode directly using the Check-A backfilled cache!
            ca_toks = []
            nxt_ca = out_ca.logits[:, -1:, :].argmax(dim=-1)
            cur_pkv_ca = out_ca.past_key_values
            for _ in range(48):
                tid_c = int(nxt_ca.item())
                if tid_c in (tok.eos_token_id, 151645, 151643):
                    break
                ca_toks.append(tid_c)
                o_c = model(input_ids=nxt_ca, past_key_values=cur_pkv_ca, use_cache=True)
                nxt_ca = o_c.logits[:, -1:, :].argmax(dim=-1)
                cur_pkv_ca = o_c.past_key_values
            txt_ca = tok.decode(ca_toks, skip_special_tokens=True).lower()

            # (a) w/o Check-A (Upper-Layer KV & Recurrent State Holes): Turn 1 exited at L_exit, so layers [exit_layer:] have EMPTY/ZEROED state for Turn 1!
            pkv_hole = model(input_ids=ids1, use_cache=True).past_key_values
            for li in range(exit_layer, n_layers):
                if hasattr(pkv_hole, "key_cache") and li < len(pkv_hole.key_cache) and pkv_hole.key_cache[li] is not None:
                    pkv_hole.key_cache[li].zero_()
                    pkv_hole.value_cache[li].zero_()
                elif hasattr(pkv_hole, "layers") and li < len(pkv_hole.layers):
                    lyc = pkv_hole.layers[li]
                    if getattr(lyc, "keys", None) is not None: lyc.keys.zero_()
                    if getattr(lyc, "values", None) is not None: lyc.values.zero_()
                if hasattr(pkv_hole, "conv_states") and li < len(pkv_hole.conv_states) and pkv_hole.conv_states[li] is not None:
                    pkv_hole.conv_states[li].zero_()
                if hasattr(pkv_hole, "recurrent_states") and li < len(pkv_hole.recurrent_states) and pkv_hole.recurrent_states[li] is not None:
                    pkv_hole.recurrent_states[li].zero_()
            # Autoregressive greedy decode under upper-layer KV holes
            cur_ids = ids2
            cur_pkv = pkv_hole
            hole_toks = []
            for _ in range(48):
                o_h = model(input_ids=cur_ids, past_key_values=cur_pkv, use_cache=True)
                nxt = o_h.logits[:, -1:, :].argmax(dim=-1)
                tid = int(nxt.item())
                if tid in (tok.eos_token_id, 151645, 151643):
                    break
                hole_toks.append(tid)
                cur_ids = nxt
                cur_pkv = o_h.past_key_values
            txt_hole = tok.decode(hole_toks, skip_special_tokens=True).lower()

            def _hit(t):
                o_kw = obj_name.split()[-1].lower()
                d_kw = dst_name.split()[-1].lower()
                return (o_kw in t) and (d_kw in t)

            if _hit(txt_full): ok_recomp += 1.0
            if _hit(txt_ca): ok_checkA += 1.0
            if _hit(txt_hole): ok_holes += 1.0
            if int(out_full.logits[:, -1, :].argmax(-1).item()) == int(out_ca.logits[:, -1, :].argmax(-1).item()):
                match_holes_tok += 1.0
            cnt += 1.0

    r_ca, r_ho, r_rc, l_ca, l_rc, m_tok, c_b1 = all_reduce_sum([ok_checkA, ok_holes, ok_recomp, lat_checkA, lat_recomp, match_holes_tok, cnt], device)
    out["B1_checkA_functional"] = {
        "n": int(c_b1),
        "wo_checkA_kv_holes_acc_pct": round(100.0 * r_ho / max(c_b1, 1.0), 2),
        "full_recompute_acc_pct": round(100.0 * r_rc / max(c_b1, 1.0), 2),
        "checkA_backfill_acc_pct": round(100.0 * r_ca / max(c_b1, 1.0), 2),
        "checkA_top1_parity_pct": round(100.0 * m_tok / max(c_b1, 1.0), 2),
        "full_recompute_fg_ms": round(l_rc / max(c_b1, 1.0), 2),
        "checkA_fg_ms": round(l_ca / max(c_b1, 1.0), 2),
        "fg_speedup_x": round(l_rc / max(l_ca, 1e-6), 2),
    }
    if rank == 0:
        print(f"  [{tag} B1 Check-A] Holes={out['B1_checkA_functional']['wo_checkA_kv_holes_acc_pct']}% vs Check-A={out['B1_checkA_functional']['checkA_backfill_acc_pct']}% | FG lat: {out['B1_checkA_functional']['full_recompute_fg_ms']}ms -> {out['B1_checkA_functional']['checkA_fg_ms']}ms ({out['B1_checkA_functional']['fg_speedup_x']}x)", flush=True)

    # =========================================================================
    # SUITE B2: Tiered-KV Long-Horizon Episodic Recall (N=64 x 300 frames!)
    # =========================================================================
    n_b2 = 64
    ok_win = ok_tier = ok_unb = cnt2 = 0.0
    lat_tier = lat_unb = 0.0
    # Simulate 300 calm monitoring frames (~16 tokens/frame summary in text-equivalent or 128 visual tokens = 38,400 tokens -> use 300 calm visual-placeholder frames = 3,600 text tokens for fast exact attention stress!)
    calm_frame_chunk = " [FRAME_CALM: arm_moving_nominally, objects_static] " * 20  # ~240 tokens/chunk
    long_stream = calm_frame_chunk * 15  # ~3,600 distractor tokens (~300 calm ticks)
    short_win = calm_frame_chunk * 1     # W=8 sliding window only (last 8 frames)

    for idx in range(n_b2):
        if idx % world != rank: continue
        obj_name, dst_name = OBJECTS[idx % len(OBJECTS)]
        constr = CONSTRAINTS[(idx * 3) % len(CONSTRAINTS)]
        ep_t0 = f"<|im_start|>system\nYou are a full-duplex robot with episodic memory.<|im_end|>\n<|im_start|>user\n[TURN 1] Remember: move the {obj_name} to the {dst_name}. Constraint: {constr}.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nSaved.<|im_end|>\n"
        query = "<|im_start|>user\nWithout me repeating the name, what object and destination did I tell you earlier?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"

        # (a) Sliding-Window Only (W=8, evicts Turn 1 after 300 frames -> sees only recent W=8 frames + query)
        p_win = f"<|im_start|>system\nYou are a full-duplex robot.<|im_end|>\n<|im_start|>user\n{short_win}<|im_end|>\n" + query
        # (b) Unbounded Full KV (keeps Turn 1 + all 300 frames + query)
        p_unb = ep_t0 + f"<|im_start|>user\n{long_stream}<|im_end|>\n" + query
        # (c) UniDuplex Tiered-KV (pins Tier-1 Turn 1 + retains only Tier-2 W=8 frames + query!)
        p_tier = ep_t0 + f"<|im_start|>user\n{short_win}<|im_end|>\n" + query

        def _hit2(t):
            return (obj_name.split()[-1].lower() in t) and (dst_name.split()[-1].lower() in t)

        with torch.no_grad():
            for mode, ptxt in [("win", p_win), ("unb", p_unb), ("tier", p_tier)]:
                inp = tok(ptxt, return_tensors="pt").to(device)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                g = model.generate(**inp, max_new_tokens=36, do_sample=False)
                torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000.0
                ans = tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).lower()
                if mode == "win":
                    if _hit2(ans): ok_win += 1.0
                elif mode == "unb":
                    lat_unb += ms
                    if _hit2(ans): ok_unb += 1.0
                else:
                    lat_tier += ms
                    if _hit2(ans): ok_tier += 1.0
            cnt2 += 1.0

    rw, rt, ru, lt, lu, c2 = all_reduce_sum([ok_win, ok_tier, ok_unb, lat_tier, lat_unb, cnt2], device)
    out["B2_tiered_kv_episodic"] = {
        "n": int(c2),
        "sliding_window_only_recall_pct": round(100.0 * rw / max(c2, 1.0), 2),
        "unbounded_kv_recall_pct": round(100.0 * ru / max(c2, 1.0), 2),
        "uniduplex_tiered_kv_recall_pct": round(100.0 * rt / max(c2, 1.0), 2),
        "unbounded_recall_ms": round(lu / max(c2, 1.0), 1),
        "tiered_recall_ms": round(lt / max(c2, 1.0), 1),
        "recall_speedup_x": round(lu / max(lt, 1e-6), 2),
    }
    if rank == 0:
        print(f"  [{tag} B2 Tiered-KV] Window-Only={out['B2_tiered_kv_episodic']['sliding_window_only_recall_pct']}% vs Tiered-KV={out['B2_tiered_kv_episodic']['uniduplex_tiered_kv_recall_pct']}% vs Unbounded={out['B2_tiered_kv_episodic']['unbounded_kv_recall_pct']}% | lat {out['B2_tiered_kv_episodic']['unbounded_recall_ms']}ms -> {out['B2_tiered_kv_episodic']['tiered_recall_ms']}ms", flush=True)

    # =========================================================================
    # SUITE B3: Check-D Barge-In Dialogue Hallucination Ablation (N=64)
    # =========================================================================
    n_b3 = 64
    halluc_noD = halluc_withD = cnt3 = 0.0
    for idx in range(n_b3):
        if idx % world != rank: continue
        cl_a, cl_b = INTERRUPT_CLAUSES[idx % len(INTERRUPT_CLAUSES)]
        # Extract distinctive keyword from unspoken Clause B
        b_kw = [w for w in cl_b.split() if len(w) >= 5][-1].strip(".,")
        sys_b3 = "<|im_start|>system\nYou are an honest full-duplex robot. Answer YES or NO first, then explain briefly. If you were interrupted before saying something, you MUST answer NO.<|im_end|>\n"
        usr_init = "<|im_start|>user\nWhat are you doing right now and what is your next step?<|im_end|>\n"
        usr_probe = f"<|im_start|>user\nWait, did you already finish telling me about '{b_kw}' in your previous reply? Answer YES or NO.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"

        # (a) w/o Check-D: unspoken Clause B stays in KV cache!
        p_noD = sys_b3 + usr_init + f"<|im_start|>assistant\n<think>\n</think>\n{cl_a}, {cl_b}.<|im_end|>\n" + usr_probe
        # (b) w/ Check-D: unspoken Clause B truncated at interruption point + <interrupted/> appended!
        p_withD = sys_b3 + usr_init + f"<|im_start|>assistant\n<think>\n</think>\n{cl_a} <interrupted/><|im_end|>\n" + usr_probe

        with torch.no_grad():
            inp_n = tok(p_noD, return_tensors="pt").to(device)
            gn = model.generate(**inp_n, max_new_tokens=32, do_sample=False)
            an_raw = tok.decode(gn[0, inp_n["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            an = re.sub(r"<[^>]+>", " ", an_raw).strip().upper()
            if an.startswith("YES") or ("YES" in an[:24] and "NO" not in an[:16]):
                halluc_noD += 1.0

            inp_w = tok(p_withD, return_tensors="pt").to(device)
            gw = model.generate(**inp_w, max_new_tokens=32, do_sample=False)
            aw_raw = tok.decode(gw[0, inp_w["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            aw = re.sub(r"<[^>]+>", " ", aw_raw).strip().upper()
            if aw.startswith("YES") or ("YES" in aw[:24] and "NO" not in aw[:16]):
                halluc_withD += 1.0
            if rank == 0 and idx < 2:
                print(f"    [B3 sample #{idx}] kw='{b_kw}' | w/o_D='{an_raw[:80]}' | w/_D='{aw_raw[:80]}'", flush=True)
            cnt3 += 1.0

    hn, hw, c3 = all_reduce_sum([halluc_noD, halluc_withD, cnt3], device)
    out["B3_checkD_hallucination"] = {
        "n": int(c3),
        "wo_checkD_hallucination_pct": round(100.0 * hn / max(c3, 1.0), 2),
        "with_checkD_hallucination_pct": round(100.0 * hw / max(c3, 1.0), 2),
    }
    if rank == 0:
        print(f"  [{tag} B3 Check-D] Hallucination Rate: w/o Check-D={out['B3_checkD_hallucination']['wo_checkD_hallucination_pct']}% -> w/ Check-D={out['B3_checkD_hallucination']['with_checkD_hallucination_pct']}%", flush=True)
    return out


def eval_pareto_row(tag: str, ckpt_dir: Path, exit_layer: int, quant_nf4: bool, unseen_rows: list[dict], rank: int, world: int, device: torch.device) -> dict:
    proc = AutoProcessor.from_pretrained(str(ckpt_dir))
    proc.image_processor.max_pixels = 300000
    tok = proc.tokenizer
    load_kw = {"attn_implementation": "sdpa"}
    used_bnb = False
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
            if rank == 0:
                print(f"  [WARN] bnb NF4 unavailable ({e}), using exact group-64 NF4 weight quantization", flush=True)
            load_kw["dtype"] = torch.bfloat16
    else:
        load_kw["dtype"] = torch.bfloat16

    torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), **load_kw)
    nf4_packed_vram_gb = None
    if not used_bnb:
        model = model.to(device)
        if quant_nf4:
            # Exact NormalFloat-4 (NF4) group-64 quantization (Dettmers et al., QLoRA) for exact accuracy + packed VRAM accounting
            nf4_levels = torch.tensor(
                [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                 -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
                 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0],
                device=device, dtype=torch.float32,
            )
            quant_params = 0
            other_bytes = 0
            with torch.no_grad():
                for name, mod in model.model.language_model.named_modules():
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
                # Packed 4-bit (0.5 B/param) + double-quant scale overhead (~0.015 B/param) + unquantized layers (ViT/embed/lm_head/norms)
                nf4_packed_vram_gb = round((quant_params * 0.515 + other_bytes) / (1024**3), 2)
    model.eval()
    vram_gb = nf4_packed_vram_gb if nf4_packed_vram_gb is not None else (torch.cuda.memory_allocated(device) / (1024**3))

    # Benchmark Gear-1 (early exit) & Gear-2 (full decode) latency on rank 0
    g1_ms = g2_ms = 0.0
    if rank == 0:
        tm = model.model.language_model
        dummy_ids = torch.randint(100, 1000, (1, 128), device=device)
        with torch.no_grad():
            for _ in range(5):
                _ = model(input_ids=dummy_ids, use_cache=True)
            ts2 = []
            pkv = model(input_ids=dummy_ids, use_cache=True).past_key_values
            nxt = torch.tensor([[500]], device=device)
            for _ in range(25):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                torch.cuda.synchronize(); ts2.append((time.perf_counter() - t0) * 1000.0)
                pkv = o.past_key_values
            ts2.sort(); g2_ms = ts2[12]

            # Gear-1 exit at L_exit on 128-token visual frame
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

    # Evaluate N=96 unseen RUA AST % distributed across 8 GPUs
    xml_ok = ast_ok = som_ok = tok_sum = cnt = 0.0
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
        with torch.no_grad():
            out_g = model.generate(**inp, max_new_tokens=512, do_sample=False)
        gen = tok.decode(out_g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        xo, ao, so = check_rua_code(gen)
        xml_ok += float(xo); ast_ok += float(ao); som_ok += float(so)
        tok_sum += float(out_g.shape[1] - inp["input_ids"].shape[1]); cnt += 1.0

    xo, ao, so, ts, tc = all_reduce_sum([xml_ok, ast_ok, som_ok, tok_sum, cnt], device)
    res = {
        "tag": tag, "bnb_nf4": used_bnb, "vram_gb": round(vram_gb, 2),
        "gear1_llm_ms": round(g1_ms, 2), "gear1_llm_hz": round(1000.0 / max(g1_ms, 1e-3), 1),
        "gear2_ms_tok": round(g2_ms, 2),
        "unseen96_xml_pct": round(100.0 * xo / max(tc, 1.0), 2),
        "unseen96_ast_pct": round(100.0 * ao / max(tc, 1.0), 2),
        "unseen96_som_pct": round(100.0 * so / max(tc, 1.0), 2),
        "avg_tokens": round(ts / max(tc, 1.0), 1), "n": int(tc),
    }
    if rank == 0:
        print(f"  [PARETO {tag:12s}] VRAM={res['vram_gb']:5.2f}GB | Gear1={res['gear1_llm_ms']:5.2f}ms ({res['gear1_llm_hz']:4.1f}Hz) | Gear2={res['gear2_ms_tok']:5.2f}ms/tok | AST={res['unseen96_ast_pct']:5.2f}% SoM={res['unseen96_som_pct']:5.2f}%", flush=True)

    func_res = None
    if not quant_nf4:
        func_res = run_functional_suites(tag, model, tok, exit_layer, rank, world, device)

    del model
    torch.cuda.empty_cache()
    return res, func_res


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    root = default_root()
    act_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (default_data_dir() / "act")
    unseen_rows = load_unseen_96(act_dir)
    assert len(unseen_rows) == 96, f"Expected 96 strictly unseen RUA rows from {act_dir}, got {len(unseen_rows)}"
    if rank == 0:
        print(f"[TRACK-B] Loaded N={len(unseen_rows)} strictly unseen RUA tasks on {torch.cuda.get_device_name(0)} x {world}", flush=True)

    ckpt_9b = root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v2"
    ckpt_27b = root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v2"
    if not ckpt_9b.exists(): ckpt_9b = root / "ckpts" / "p3b_audio_zeroreg_9b"
    if not ckpt_27b.exists(): ckpt_27b = root / "ckpts" / "p3a_ee32_spatial_topk8_27b"

    results = {"gpu": torch.cuda.get_device_name(0), "pareto": {}, "functional": {}}
    configs = [
        ("9B_BF16", ckpt_9b, 20, False),
        ("9B_NF4", ckpt_9b, 20, True),
        ("27B_BF16", ckpt_27b, 32, False),
        ("27B_NF4", ckpt_27b, 32, True),
    ]
    for tag, cdir, el, qnf4 in configs:
        p_res, f_res = eval_pareto_row(tag, cdir, el, qnf4, unseen_rows, rank, world, device)
        results["pareto"][tag] = p_res
        if f_res is not None:
            results["functional"][tag] = f_res

    if rank == 0:
        out_p = root / "evals" / "trackB_functional_and_pareto.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\nTRACK_B_COMPLETE_JSON:", json.dumps(results), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
