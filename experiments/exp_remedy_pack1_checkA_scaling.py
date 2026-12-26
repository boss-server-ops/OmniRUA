#!/usr/bin/env python3
"""
Remedy Pack 1 (8xB200, ~4 min):
Check-A Multi-Length Foreground Speedup Sweep (T_ctx in [128, 512, 1024, 2048] tokens)
======================================================================================
Sweeps realistic streaming visual-monitoring + multi-turn context lengths T_ctx on BOTH
9B_BF16 (L_exit=20/32) and 27B_BF16 (L_exit=32/64), N=32 tasks per T_ctx across 8 GPUs:
  (a) w/o Check-A (Upper-Layer KV & Recurrent State Holes for Turn-1 + stream context)
  (b) Naive Full Recompute on Escalation (foreground prefills T_ctx + T_q from scratch)
  (c) UniDuplex Check-A Async Backfill (T_ctx KV already backfilled in slack -> foreground prefills ONLY T_q!)
Reports exact acc_pct, full_recompute_fg_ms (median), checkA_fg_ms (median), fg_speedup_x, and top1_parity_pct.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from _paths import bootstrap_experiment_cli, default_data_dir, default_root

bootstrap_experiment_cli(__doc__, is_main=(__name__ == "__main__"))

import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoModelForImageTextToText, AutoProcessor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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

CONTEXT_LENGTHS = [128, 512, 1024, 2048]
N_PER_LEN = 32


def all_reduce_sum(vals: list[float], device) -> list[float]:
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def build_context_ids(tok, obj_name: str, dst_name: str, constr: str, target_ctx_len: int, device: torch.device):
    t1_head = (
        f"<|im_start|>system\nYou are a full-duplex robot assistant. Answer concisely and accurately.<|im_end|>\n"
        f"<|im_start|>user\nRemember for this session: my priority object is the {obj_name}, its destination is the {dst_name}, "
        f"and the safety constraint is: {constr}.<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\nUnderstood, I have stored the target and safety constraint.<|im_end|>\n"
    )
    head_ids = tok(t1_head, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    # Realistic calm visual-monitoring stream ticks to fill exactly target_ctx_len tokens
    tick_str = (
        "<|im_start|>user\n[MONITOR_TICK] arm_state=nominal | gripper_load=0.12N | "
        "workspace_scene=objects_static | human_speech=none | safety_zone=clear.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n<silence/><|im_end|>\n"
    )
    tick_ids = tok(tick_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    if head_ids.shape[0] < target_ctx_len:
        rem = target_ctx_len - head_ids.shape[0]
        reps = (rem // tick_ids.shape[0]) + 1
        pad_ids = tick_ids.repeat(reps)[:rem]
        ctx_ids = torch.cat([head_ids, pad_ids], dim=0).unsqueeze(0).to(device)
    else:
        ctx_ids = head_ids[:target_ctx_len].unsqueeze(0).to(device)

    t2_query = (
        "<|im_start|>user\nWait, remind me right now: what exact object am I moving, where does it go, "
        "and what safety constraint applies?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )
    q_ids = tok(t2_query, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    return ctx_ids, q_ids


def eval_model_scaling(tag: str, ckpt_dir: Path, exit_layer: int, rank: int, world: int, device: torch.device) -> dict:
    if rank == 0:
        print(f"\n=== PACK 1 Check-A Scaling: {tag} (L_exit={exit_layer}) ===", flush=True)
    proc = AutoProcessor.from_pretrained(str(ckpt_dir))
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    n_layers = len(model.model.language_model.layers)

    # CUDA warmup on both short and long contexts so median latency is 100% clean
    with torch.no_grad():
        w_ctx, w_q = build_context_ids(tok, OBJECTS[0][0], OBJECTS[0][1], CONSTRAINTS[0], 512, device)
        for _ in range(3):
            pkv_w = model(input_ids=w_ctx, use_cache=True).past_key_values
            _ = model(input_ids=w_q, past_key_values=pkv_w, use_cache=True)
            _ = model(input_ids=torch.cat([w_ctx, w_q], dim=1), use_cache=True)
    torch.cuda.synchronize()

    sweep_out = {"exit_layer": exit_layer, "n_layers": n_layers, "by_ctx_len": {}}

    for t_ctx in CONTEXT_LENGTHS:
        ok_holes = ok_recomp = ok_checkA = parity = cnt = 0.0
        local_recomp_ms = []
        local_checkA_ms = []
        q_len_val = 0

        for idx in range(N_PER_LEN):
            if idx % world != rank:
                continue
            obj_name, dst_name = OBJECTS[idx % len(OBJECTS)]
            constr = CONSTRAINTS[idx % len(CONSTRAINTS)]
            ctx_ids, q_ids = build_context_ids(tok, obj_name, dst_name, constr, t_ctx, device)
            ids_full = torch.cat([ctx_ids, q_ids], dim=1)
            q_len_val = int(q_ids.shape[1])

            def _hit(t: str) -> bool:
                return (obj_name.split()[-1].lower() in t) and (dst_name.split()[-1].lower() in t)

            with torch.no_grad():
                # (b) Naive Full Recompute on Escalation: foreground prefills entire T_ctx + T_q
                torch.cuda.synchronize(); s0 = time.perf_counter()
                out_full = model(input_ids=ids_full, use_cache=True)
                torch.cuda.synchronize(); dt_recomp = (time.perf_counter() - s0) * 1000.0
                local_recomp_ms.append(dt_recomp)

                # Decode full recompute answer directly from out_full
                f_toks = []
                nxt_f = out_full.logits[:, -1:, :].argmax(dim=-1)
                pkv_f = out_full.past_key_values
                for _ in range(44):
                    tid_f = int(nxt_f.item())
                    if tid_f in (tok.eos_token_id, 151645, 151643):
                        break
                    f_toks.append(tid_f)
                    o_f = model(input_ids=nxt_f, past_key_values=pkv_f, use_cache=True)
                    nxt_f = o_f.logits[:, -1:, :].argmax(dim=-1)
                    pkv_f = o_f.past_key_values
                txt_full = tok.decode(f_toks, skip_special_tokens=True).lower()
                del pkv_f, out_full

                # (c) UniDuplex Check-A Async Backfill: T_ctx KV already backfilled in background slack -> foreground prefills ONLY q_ids!
                pkv_ctx = model(input_ids=ctx_ids, use_cache=True).past_key_values
                torch.cuda.synchronize(); s1 = time.perf_counter()
                out_ca = model(input_ids=q_ids, past_key_values=pkv_ctx, use_cache=True)
                torch.cuda.synchronize(); dt_ca = (time.perf_counter() - s1) * 1000.0
                local_checkA_ms.append(dt_ca)

                ca_toks = []
                nxt_ca = out_ca.logits[:, -1:, :].argmax(dim=-1)
                top1_ca = int(nxt_ca.item())
                top1_full = f_toks[0] if f_toks else -1
                pkv_ca = out_ca.past_key_values
                for _ in range(44):
                    tid_c = int(nxt_ca.item())
                    if tid_c in (tok.eos_token_id, 151645, 151643):
                        break
                    ca_toks.append(tid_c)
                    o_c = model(input_ids=nxt_ca, past_key_values=pkv_ca, use_cache=True)
                    nxt_ca = o_c.logits[:, -1:, :].argmax(dim=-1)
                    pkv_ca = o_c.past_key_values
                txt_ca = tok.decode(ca_toks, skip_special_tokens=True).lower()
                del pkv_ca, out_ca

                # (a) w/o Check-A (Upper-Layer KV & Recurrent State Holes for T_ctx above L_exit)
                pkv_hole = model(input_ids=ctx_ids, use_cache=True).past_key_values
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
                hole_toks = []
                cur_ids = q_ids
                cur_pkv = pkv_hole
                for _ in range(44):
                    o_h = model(input_ids=cur_ids, past_key_values=cur_pkv, use_cache=True)
                    nxt_h = o_h.logits[:, -1:, :].argmax(dim=-1)
                    tid_h = int(nxt_h.item())
                    if tid_h in (tok.eos_token_id, 151645, 151643):
                        break
                    hole_toks.append(tid_h)
                    cur_ids = nxt_h
                    cur_pkv = o_h.past_key_values
                txt_hole = tok.decode(hole_toks, skip_special_tokens=True).lower()
                del cur_pkv, pkv_hole

                if _hit(txt_hole): ok_holes += 1.0
                if _hit(txt_full): ok_recomp += 1.0
                if _hit(txt_ca): ok_checkA += 1.0
                if top1_ca == top1_full: parity += 1.0
                cnt += 1.0

        # Gather latencies across all 8 GPUs for true median + mean
        g_rc = [None for _ in range(world)] if rank == 0 else None
        g_ca = [None for _ in range(world)] if rank == 0 else None
        dist.gather_object(local_recomp_ms, g_rc, dst=0)
        dist.gather_object(local_checkA_ms, g_ca, dst=0)
        r_ho, r_rc, r_ca, par, c_tot = all_reduce_sum([ok_holes, ok_recomp, ok_checkA, parity, cnt], device)

        if rank == 0:
            all_rc = sorted([x for sub in g_rc for x in sub])
            all_ca = sorted([x for sub in g_ca for x in sub])
            med_rc = all_rc[len(all_rc) // 2]
            med_ca = all_ca[len(all_ca) // 2]
            mean_rc = sum(all_rc) / max(len(all_rc), 1)
            mean_ca = sum(all_ca) / max(len(all_ca), 1)
            entry = {
                "T_ctx": t_ctx,
                "T_q": q_len_val,
                "n": int(c_tot),
                "wo_checkA_kv_holes_acc_pct": round(100.0 * r_ho / max(c_tot, 1.0), 2),
                "full_recompute_acc_pct": round(100.0 * r_rc / max(c_tot, 1.0), 2),
                "checkA_backfill_acc_pct": round(100.0 * r_ca / max(c_tot, 1.0), 2),
                "top1_parity_pct": round(100.0 * par / max(c_tot, 1.0), 2),
                "full_recompute_fg_ms_median": round(med_rc, 2),
                "checkA_fg_ms_median": round(med_ca, 2),
                "fg_speedup_x_median": round(med_rc / max(med_ca, 1e-6), 2),
                "full_recompute_fg_ms_mean": round(mean_rc, 2),
                "checkA_fg_ms_mean": round(mean_ca, 2),
                "fg_speedup_x_mean": round(mean_rc / max(mean_ca, 1e-6), 2),
            }
            sweep_out["by_ctx_len"][str(t_ctx)] = entry
            print(
                f"  [{tag} T_ctx={t_ctx:4d} T_q={q_len_val}] Holes={entry['wo_checkA_kv_holes_acc_pct']:5.1f}% -> Check-A={entry['checkA_backfill_acc_pct']:5.1f}% "
                f"(parity={entry['top1_parity_pct']:5.1f}%) | FG median: {med_rc:6.2f}ms -> {med_ca:6.2f}ms ({entry['fg_speedup_x_median']:4.2f}x)",
                flush=True,
            )

    del model
    torch.cuda.empty_cache()
    dist.barrier()
    return sweep_out


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    root = default_root()
    ckpt_9b = root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v2"
    ckpt_27b = root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v2"

    results = {"gpu": torch.cuda.get_device_name(0), "world": world, "models": {}}
    results["models"]["9B_BF16"] = eval_model_scaling("9B_BF16", ckpt_9b, 20, rank, world, device)
    results["models"]["27B_BF16"] = eval_model_scaling("27B_BF16", ckpt_27b, 32, rank, world, device)

    if rank == 0:
        out_p = root / "evals" / "remedy_pack1_checkA_scaling.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\nREMEDY_PACK1_COMPLETE_JSON:", json.dumps(results), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
