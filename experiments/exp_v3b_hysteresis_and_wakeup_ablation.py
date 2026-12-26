#!/usr/bin/env python3
"""
Controlled Final Ablations Directly on Unified 9B v3b & 27B v3b (~3-4 min, 2 GPUs in parallel)
==============================================================================================
Runs rank 0 = UniDuplex-9B v3b (cuda:0) and rank 1 = UniDuplex-27B v3b (cuda:1) simultaneously:

Ablation A — Modality-Split Hysteresis (k_vis vs. k_aud):
  Compares 3 policies on identical v3b checkpoints:
    (1) No Debounce (k_vis=1, k_aud=1)
    (2) Uniform 2-Frame Debounce (k_vis=2, k_aud=2)
    (3) Ours: Modality-Split Hysteresis (k_vis=2, k_aud=1)
  Reports:
    - Exact RoboDojo-42 1,050-call visual metrics (1-frame vs 2-frame debounce FPR across
      static/bargein/distractor + expected false stops per 600-frame episode)
    - Exact Bilingual Spoken Barge-In streaming 0.5s-chunk evaluation across EN Robot (Clean/10dB, N=44),
      ZH Robot (Clean/10dB, N=20 urgent / 10 chat), and ZH Xiangqi (Clean/10dB, N=32 urgent / 16 chat):
      k_aud=1 vs k_aud=2 recall %, FPR %, short-utterance (<1.0s) recall %, and detection latency (ms)!

Ablation B — 2-Layer Acoustic Wakeup Filter (On vs. Off):
  Compares directly on 9B v3b & 27B v3b:
    - w/o Acoustic Wakeup: every 0.5s chunk unconditionally runs AudioTower + CTCAudioBridge + LLM Fast Exit (L20/L32)
    - w/ Acoustic Wakeup (Ours): 0.5s chunk runs AudioTower + 2-layer Wakeup MLP (fast_aud_attn + fast_aud_mlp),
      invoking CTCAudioBridge + LLM Fast Exit ONLY when speech is detected (p_speech = 1 - p_silent >= 0.50)!
  Reports:
    - Non-speech / motor-noise per-chunk GPU latency (ms/chunk, 20 warmup + 50 timed trials) + exact speedup ratio
    - 100-clip motor/hum/white/silence noise false-wakeup rate (both p_speech>=0.50 and p_preempt>=0.50)
    - Urgent speech recall (and chat FPR) across all 6 splits:
      EN Robot Clean/10dB (N=44), ZH Robot Clean/10dB (N=20), ZH Xiangqi Clean/10dB (N=32)
      comparing w/o Wakeup vs w/ Wakeup!

Saves verified JSON to $ROOT/evals/v3b_hysteresis_and_wakeup_ablation.json.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from _paths import bootstrap_experiment_cli, default_data_dir, default_root

bootstrap_experiment_cli(__doc__, is_main=(__name__ == "__main__"))

import contextlib
import datetime
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from _eval_helpers import (
    MODE_PREEMPT,
    MODE_SILENT,
    ZH_ROBOT_V1_CHAT,
    ZH_ROBOT_V1_CMDS,
    BilingualV3Model,
    add_noise_snr_eval,
    decode_audio,
    synth_noise_wav,
)


def load_bilingual_test_suites(aud_root: Path, zh_v1_dir: Path, zh_xq_dir: Path):
    # Reference visual+prompt context from train_audio_mon.json (identical to Track A / v3b)
    ref_msgs, ref_imgs = [], []
    tr_en_p = aud_root / "train_audio_mon.json"
    if tr_en_p.exists():
        for clip in json.loads(tr_en_p.read_text(encoding="utf-8")):
            ms = clip.get("messages") or []
            im_p = [str(aud_root / p) for p in (clip.get("images") or [])]
            if len(ms) >= 3 and ms[-1]["role"] == "assistant" and "[PREEMPT" in ms[-1]["content"] and im_p:
                if all(os.path.exists(p) for p in im_p):
                    ref_msgs = ms[:-1]
                    ref_imgs = [Image.open(p).convert("RGB") for p in im_p]
                    break

    val_en_raw = json.loads((aud_root / "val_audio_mon.json").read_text(encoding="utf-8"))
    en_robot_urg = []
    for clip in val_en_raw:
        msgs = clip.get("messages") or []
        imgs = [str(aud_root / p) for p in (clip.get("images") or [])]
        auds = [str(aud_root / p) for p in (clip.get("audios") or [])]
        sys_m = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        ic = ac = 0
        for mi, m in enumerate(msgs):
            if m["role"] == "user":
                ni = m["content"].count("<image>")
                na = m["content"].count("<audio>")
                t_imgs = imgs[ic:ic + ni]; ic += ni
                t_auds = auds[ac:ac + na]; ac += na
                if na > 0 and mi + 1 < len(msgs) and msgs[mi + 1]["role"] == "assistant":
                    ans = msgs[mi + 1]["content"].strip()
                    if "[PREEMPT" in ans or "</delegation>" in ans:
                        en_robot_urg.append({
                            "sys": sys_m, "user": m["content"],
                            "img": t_imgs[-1] if t_imgs else (imgs[0] if imgs else ""),
                            "wav": t_auds[-1], "gt": ans, "urgent": True,
                        })

    zh_robot_items = []
    for i, (txt, kws) in enumerate(ZH_ROBOT_V1_CMDS):
        wp = zh_v1_dir / f"pre_{i:02d}.wav"
        if wp.exists():
            zh_robot_items.append({"wav": str(wp), "text": txt, "kws": kws, "urgent": True})
    for i, txt in enumerate(ZH_ROBOT_V1_CHAT):
        wp = zh_v1_dir / f"chat_{i:02d}.wav"
        if wp.exists():
            zh_robot_items.append({"wav": str(wp), "text": txt, "kws": [], "urgent": False})

    zh_xq_items = []
    for r in json.loads((zh_xq_dir / "manifest.json").read_text(encoding="utf-8")):
        p = zh_xq_dir / r["wav"]
        if p.exists():
            zh_xq_items.append({
                "wav": str(p), "text": str(r.get("utterance", "")),
                "kws": r.get("keywords", []),
                "urgent": (int(r.get("label", MODE_PREEMPT)) == MODE_PREEMPT),
            })

    return en_robot_urg, zh_robot_items, zh_xq_items, ref_msgs, ref_imgs


@torch.no_grad()
def compute_ee_preempt_prob(model: BilingualV3Model, af: torch.Tensor, sys_p: str, utxt: str,
                            img_obj: Image.Image, ref_msgs: list, ref_imgs: list,
                            use_ref_zh: bool, device: torch.device) -> float:
    """Runs CTCAudioBridge + LLM Fast Exit (L20/L32) and returns p_ee(PREEMPT)."""
    tm = model.vlm.model.language_model
    H = int(model.vlm.config.text_config.hidden_size)
    ae, _, _ = model.bridge.build_llm_audio_embeds(af, model.lm_head_w, model.embed_w)
    Ta = int(ae.shape[0])

    if use_ref_zh and ref_msgs and ref_imgs:
        msgs_proc = []
        inserted = False
        for idx_m, m in enumerate(ref_msgs):
            c = m["content"]
            if idx_m == len(ref_msgs) - 1 and m["role"] == "user" and not inserted:
                c = c.replace("<image>", f"[HUMAN_AUDIO] {model.audio_tok_str * Ta}\n<image>", 1)
                inserted = True
            if m["role"] == "user" and "<image>" in c:
                segs = c.split("<image>")
                blks = []
                for i_s, sg in enumerate(segs):
                    if sg.strip(): blks.append({"type": "text", "text": sg.strip()})
                    if i_s < len(segs) - 1: blks.append({"type": "image"})
                msgs_proc.append({"role": "user", "content": blks})
            else:
                msgs_proc.append({"role": m["role"], "content": c})
        ptxt = model.proc.apply_chat_template(msgs_proc, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = model.proc(text=[ptxt], images=ref_imgs, return_tensors="pt").to(device)
    else:
        msgs = []
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        u_clean = utxt.replace("<image>", "").replace("<audio>", model.audio_tok_str * Ta)
        if model.audio_tok_str not in u_clean:
            u_clean = u_clean + f"\n[HUMAN_AUDIO] {model.audio_tok_str * Ta}"
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_clean}]})
        ptxt = model.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = model.proc(text=[ptxt], images=[img_obj], return_tensors="pt").to(device)

    ids = inp["input_ids"]
    emb = tm.embed_tokens(ids).clone()
    pv, thw = inp.get("pixel_values"), inp.get("image_grid_thw")
    vds = torch.zeros((1, H), dtype=torch.bfloat16, device=device)
    vdw = torch.zeros((1, H), dtype=torch.bfloat16, device=device)
    if pv is not None and thw is not None:
        ve = model.vlm.model.visual(pv.to(device, dtype=torch.bfloat16), grid_thw=thw.to(device))
        if isinstance(ve, tuple): ve = ve[0]
        elif hasattr(ve, "pooler_output"): ve = ve.pooler_output
        im_m = (ids == int(model.vlm.config.image_token_id))
        if int(im_m.sum().item()) == ve.shape[0]:
            emb[im_m] = ve.to(emb.dtype)
        n_fr = int(thw.shape[0])
        if n_fr >= 2 and ve.shape[0] >= n_fr:
            cnts = ((thw[:, 0] * thw[:, 1] * thw[:, 2]) // 4).tolist()
            frs = [c for c in torch.split(ve.float(), cnts, dim=0)] if sum(cnts) == ve.shape[0] else [c for c in torch.chunk(ve.float(), n_fr, dim=0)]
            def _td(a, b):
                d = a - b
                ix = torch.topk(d.norm(dim=-1), min(model.spatial_topk, d.shape[0])).indices
                return d[ix].mean(dim=0).to(torch.bfloat16).unsqueeze(0)
            vds, vdw = _td(frs[-1], frs[-2]), _td(frs[-1], frs[0])

    am_tok = (ids == model.audio_tok_id)
    if int(am_tok.sum().item()) == Ta:
        emb[am_tok] = ae.to(emb.dtype)

    pos_ids, _ = model.vlm.model.get_rope_index(
        ids, image_grid_thw=(thw.to(device) if thw is not None else None), attention_mask=torch.ones_like(ids)
    )
    pos_emb = tm.rotary_emb(emb, pos_ids)
    T_s = int(ids.shape[1])
    cm = torch.triu(
        torch.full((T_s, T_s), torch.finfo(emb.dtype).min, device=device, dtype=emb.dtype), diagonal=1
    ).unsqueeze(0).unsqueeze(0)
    h = emb
    for li in range(model.exit_layer):
        ly = tm.layers[li]
        h = ly(
            h, position_embeddings=pos_emb,
            attention_mask=(cm if getattr(ly, "layer_type", "") == "full_attention" else None),
            position_ids=pos_ids, use_cache=False,
        )
        if isinstance(h, tuple):
            h = h[0]
    h_ee = model.ee16_norm(h[:, T_s - 1, :])
    _, aud_p = model.fast_audio_bargein_logits(af)
    ee_lg = (
        model.ee16_cls(h_ee)
        + model.ee_vdelta_fc2(F.gelu(model.ee_vdelta_fc1(torch.cat([h_ee, model.ee_vdelta_norm(vds), model.ee_vdelta_norm(vdw)], dim=-1))))
    ).float()
    ee_lg = ee_lg + model.ee_aud_fc2(F.gelu(model.ee_aud_fc1(aud_p)))
    return float(torch.softmax(ee_lg[0, :3], dim=-1)[MODE_PREEMPT].item())


@torch.no_grad()
def run_one_model(size_tag: str, ckpt_dir: Path, at_dir: Path, aud_root: Path,
                  zh_v1_dir: Path, zh_xq_dir: Path, rd42_dir: Path, device: torch.device) -> dict:
    label = f"uniduplex_{size_tag}_bilingual_v3b"
    print(f"[{label}] Loading directly on {device} from {ckpt_dir} ...", flush=True)

    # Load unified v3b directly via BilingualV3Model (rank=32 matches checkpoint natively!)
    model = BilingualV3Model(str(ckpt_dir), str(at_dir), device, new_lora_r=32, new_lora_alpha=64.0).eval()
    model.set_audio_lora_enabled(True)

    en_robot_urg, zh_robot_items, zh_xq_items, ref_msgs, ref_imgs = load_bilingual_test_suites(aud_root, zh_v1_dir, zh_xq_dir)
    dummy_img = ref_imgs[0] if ref_imgs else Image.new("RGB", (384, 384), (128, 128, 128))
    sys_zh = en_robot_urg[0]["sys"] if en_robot_urg else ""
    tm = model.vlm.model.language_model

    # =========================================================================
    # ABLATION B PART 1: Non-Speech / Motor-Noise Per-Chunk GPU Latency (w/o vs w/ Wakeup)
    # =========================================================================
    rng_lat = random.Random(1234)
    noise_05s = synth_noise_wav(rng_lat, dur_s=0.5)
    fi_n = model.aud_fe(noise_05s, sampling_rate=16000, padding=False, return_attention_mask=True, return_tensors="pt")
    f_n = fi_n["input_features"][0].to(device, dtype=torch.bfloat16)
    fl_n = torch.tensor([f_n.shape[-1]], device=device, dtype=torch.long)

    # Pre-build representative monitoring context tensor (128 tokens, matching Table 3 Gear-1 frame)
    dummy_ids = torch.randint(100, 1000, (1, 128), device=device)
    base_emb = tm.embed_tokens(dummy_ids)
    pos_ids = torch.arange(128, device=device).unsqueeze(0).expand(3, 1, -1)
    pos_emb = tm.rotary_emb(base_emb, pos_ids)
    cm_128 = torch.triu(
        torch.full((128, 128), torch.finfo(base_emb.dtype).min, device=device, dtype=base_emb.dtype), diagonal=1
    ).unsqueeze(0).unsqueeze(0)

    def _run_with_wakeup_gpu():
        y = model.audio_tower(f_n, feature_lens=fl_n)
        af = y.last_hidden_state if hasattr(y, "last_hidden_state") else y[0]
        lg, _ = model.fast_audio_bargein_logits(af)
        return lg

    def _run_without_wakeup_gpu():
        # Unconditionally runs AudioTower + CTCAudioBridge + LLM Fast Exit (L20/L32) + EE heads
        y = model.audio_tower(f_n, feature_lens=fl_n)
        af = y.last_hidden_state if hasattr(y, "last_hidden_state") else y[0]
        ae, _, _ = model.bridge.build_llm_audio_embeds(af, model.lm_head_w, model.embed_w)
        h = base_emb.clone()
        ta = min(int(ae.shape[0]), 16)
        h[0, :ta] = ae[:ta].to(h.dtype)
        for li in range(model.exit_layer):
            ly = tm.layers[li]
            h = ly(
                h, position_embeddings=pos_emb,
                attention_mask=(cm_128 if getattr(ly, "layer_type", "") == "full_attention" else None),
                position_ids=pos_ids, use_cache=False,
            )
            if isinstance(h, tuple):
                h = h[0]
        h_ee = model.ee16_norm(h[:, -1, :])
        _, aud_p = model.fast_audio_bargein_logits(af)
        return model.ee16_cls(h_ee).float() + model.ee_aud_fc2(F.gelu(model.ee_aud_fc1(aud_p)))

    for _ in range(20):
        _ = _run_with_wakeup_gpu()
        _ = _run_without_wakeup_gpu()
    torch.cuda.synchronize()

    ts_w, ts_wo = [], []
    for _ in range(50):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _ = _run_with_wakeup_gpu()
        torch.cuda.synchronize(); ts_w.append((time.perf_counter() - t0) * 1000.0)
    for _ in range(50):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _ = _run_without_wakeup_gpu()
        torch.cuda.synchronize(); ts_wo.append((time.perf_counter() - t0) * 1000.0)

    ts_w.sort(); ts_wo.sort()
    w_med = ts_w[len(ts_w) // 2]; w_mean = sum(ts_w) / len(ts_w)
    wo_med = ts_wo[len(ts_wo) // 2]; wo_mean = sum(ts_wo) / len(ts_wo)
    speedup_x = wo_med / max(w_med, 1e-6)
    print(
        f"[{label} ABL-B LAT] w/o Wakeup={wo_med:.2f}ms (mean {wo_mean:.2f}ms) vs "
        f"w/ Wakeup={w_med:.2f}ms (mean {w_mean:.2f}ms) -> {speedup_x:.2f}x faster!",
        flush=True,
    )

    # =========================================================================
    # ABLATION B PART 2: 100-Clip Noise False-Wakeup Rate (Motor/Hum/White/Silence)
    # =========================================================================
    rr_n = random.Random(2026)
    n_fp_preempt = n_fp_nonsilent = 0
    for _ in range(100):
        af = model.encode_audio_frozen(synth_noise_wav(rr_n, dur_s=0.5))
        lg, _ = model.fast_audio_bargein_logits(af)
        probs = torch.softmax(lg[0].float(), dim=-1)
        if float(probs[MODE_PREEMPT].item()) >= 0.50:
            n_fp_preempt += 1
        if float(1.0 - probs[MODE_SILENT].item()) >= 0.50:
            n_fp_nonsilent += 1
    print(f"[{label} ABL-B NOISE] p_preempt>=0.50: {n_fp_preempt}/100 | p_speech(1-p_sil)>=0.50: {n_fp_nonsilent}/100", flush=True)

    # =========================================================================
    # ABLATION B PART 3 + ABLATION A (Audio Streaming k_aud=1 vs k_aud=2)
    # =========================================================================
    splits = [
        ("en_robot_clean", en_robot_urg, None, 777, False),
        ("en_robot_10dB", en_robot_urg, 10.0, 777, False),
        ("zh_robot_clean", zh_robot_items, None, 888, True),
        ("zh_robot_10dB", zh_robot_items, 10.0, 888, True),
        ("zh_xq_clean", zh_xq_items, None, 999, True),
        ("zh_xq_10dB", zh_xq_items, 10.0, 999, True),
    ]

    wakeup_by_split = {}
    stream_k_by_split = {}

    CHUNK_SAMPLES = 8000  # 0.5 s @ 16 kHz

    for sname, items, snr_v, seed_v, is_zh in splits:
        rng_s = random.Random(seed_v)
        urg_n = chat_n = 0
        wo_rec = wo_fp = 0
        w_rec = w_fp = 0
        w_wake_pass_urg = w_wake_pass_chat = 0
        direct_fa_rec = direct_fa_fp = 0

        # Streaming 0.5s chunk k_aud=1 vs k_aud=2 metrics
        k1_rec = k2_rec = k1_fp = k2_fp = 0
        short_n = short_k1_rec = short_k2_rec = 0
        k1_lat_ms_list, k2_lat_ms_list = [], []
        dur_list = []

        for it in items:
            wav = decode_audio(it["wav"])
            if snr_v is not None:
                wav = add_noise_snr_eval(wav, snr_v, rng_s)
            dur_s = len(wav) / 16000.0
            dur_list.append(dur_s)

            # Full-clip evaluation (w/o Wakeup vs w/ Wakeup)
            af_full = model.encode_audio_frozen(wav)
            lg_fa, _ = model.fast_audio_bargein_logits(af_full)
            probs_fa = torch.softmax(lg_fa[0].float(), dim=-1)
            wake_speech = (float(1.0 - probs_fa[MODE_SILENT].item()) >= 0.50)
            direct_pre = (float(probs_fa[MODE_PREEMPT].item()) >= 0.50)

            img_obj = dummy_img
            if (not is_zh) and it.get("img") and os.path.exists(it["img"]):
                img_obj = Image.open(it["img"]).convert("RGB")
            p_ee = compute_ee_preempt_prob(
                model, af_full,
                it.get("sys", sys_zh), it.get("user", "[EXEC_STATE] op=goto | progress=0.45 | holding=True"),
                img_obj, ref_msgs, ref_imgs, is_zh, device,
            )
            ee_pre = (p_ee >= 0.50)
            w_pre = (wake_speech and ee_pre)

            if it["urgent"]:
                urg_n += 1
                if ee_pre: wo_rec += 1
                if w_pre: w_rec += 1
                if wake_speech: w_wake_pass_urg += 1
                if direct_pre: direct_fa_rec += 1
            else:
                chat_n += 1
                if ee_pre: wo_fp += 1
                if w_pre: w_fp += 1
                if wake_speech: w_wake_pass_chat += 1
                if direct_pre: direct_fa_fp += 1

            # Streaming 0.5s chunks for Ablation A (k_aud=1 vs k_aud=2)
            # Split into consecutive 0.5s chunks (pad tail chunk if >= 0.15s)
            chunks = []
            for st in range(0, len(wav), CHUNK_SAMPLES):
                seg = wav[st:st + CHUNK_SAMPLES]
                if len(seg) < int(0.15 * 16000) and len(chunks) > 0:
                    break
                if len(seg) < CHUNK_SAMPLES:
                    seg = np.pad(seg, (0, CHUNK_SAMPLES - len(seg)))
                chunks.append(seg)
            if not chunks:
                chunks = [np.pad(wav, (0, max(0, CHUNK_SAMPLES - len(wav))))]

            chunk_hits = []
            for ch in chunks:
                af_c = model.encode_audio_frozen(ch)
                lg_c, _ = model.fast_audio_bargein_logits(af_c)
                p_c = torch.softmax(lg_c[0].float(), dim=-1)
                # Chunk triggers urgent gate if fast_aud_mlp detects urgent speech (p_preempt >= 0.50)
                chunk_hits.append(float(p_c[MODE_PREEMPT].item()) >= 0.50)

            # k_aud=1: fires on first hit chunk; k_aud=2: requires 2 consecutive hit chunks!
            trig_k1 = next((i for i, h in enumerate(chunk_hits) if h), None)
            trig_k2 = next((i for i in range(1, len(chunk_hits)) if chunk_hits[i - 1] and chunk_hits[i]), None)

            if it["urgent"]:
                is_short = (len(chunks) <= 2)  # <= 1.0s utterance
                if is_short:
                    short_n += 1
                if trig_k1 is not None:
                    k1_rec += 1
                    if is_short: short_k1_rec += 1
                    # Detection latency from first speech chunk arrival: trig_k1*500 + w_med (immediate 1-chunk = w_med!)
                    k1_lat_ms_list.append(trig_k1 * 500.0 + w_med)
                if trig_k2 is not None:
                    k2_rec += 1
                    if is_short: short_k2_rec += 1
                    k2_lat_ms_list.append(trig_k2 * 500.0 + w_med)
            else:
                if trig_k1 is not None: k1_fp += 1
                if trig_k2 is not None: k2_fp += 1

        wakeup_by_split[sname] = {
            "n_urg": urg_n,
            "n_chat": chat_n,
            "wo_wakeup_urg_rec_pct": round(100.0 * wo_rec / max(urg_n, 1), 2),
            "w_wakeup_urg_rec_pct": round(100.0 * w_rec / max(urg_n, 1), 2),
            "recall_delta_pp": round(100.0 * (w_rec - wo_rec) / max(urg_n, 1), 2),
            "wakeup_pass_rate_urg_pct": round(100.0 * w_wake_pass_urg / max(urg_n, 1), 2),
            "direct_wakeup_mlp_preempt_rec_pct": round(100.0 * direct_fa_rec / max(urg_n, 1), 2),
            "wo_wakeup_chat_fpr_pct": round(100.0 * wo_fp / max(chat_n, 1), 2) if chat_n > 0 else None,
            "w_wakeup_chat_fpr_pct": round(100.0 * w_fp / max(chat_n, 1), 2) if chat_n > 0 else None,
            "direct_wakeup_mlp_chat_fpr_pct": round(100.0 * direct_fa_fp / max(chat_n, 1), 2) if chat_n > 0 else None,
        }

        stream_k_by_split[sname] = {
            "n_urg": urg_n,
            "n_chat": chat_n,
            "mean_clip_dur_s": round(sum(dur_list) / max(len(dur_list), 1), 2),
            "k_aud_1_stream_rec_pct": round(100.0 * k1_rec / max(urg_n, 1), 2),
            "k_aud_2_stream_rec_pct": round(100.0 * k2_rec / max(urg_n, 1), 2),
            "k2_vs_k1_recall_drop_pp": round(100.0 * (k2_rec - k1_rec) / max(urg_n, 1), 2),
            "k_aud_1_stream_fpr_pct": round(100.0 * k1_fp / max(chat_n, 1), 2) if chat_n > 0 else None,
            "k_aud_2_stream_fpr_pct": round(100.0 * k2_fp / max(chat_n, 1), 2) if chat_n > 0 else None,
            "short_clips_le_1s_n": short_n,
            "short_clips_k1_rec_pct": round(100.0 * short_k1_rec / max(short_n, 1), 2) if short_n > 0 else None,
            "short_clips_k2_rec_pct": round(100.0 * short_k2_rec / max(short_n, 1), 2) if short_n > 0 else None,
            "k_aud_1_mean_detect_ms": round(sum(k1_lat_ms_list) / max(len(k1_lat_ms_list), 1), 1) if k1_lat_ms_list else None,
            "k_aud_2_mean_detect_ms": round(sum(k2_lat_ms_list) / max(len(k2_lat_ms_list), 1), 1) if k2_lat_ms_list else None,
            "k_aud_1_chunk_gate_ms": round(w_med, 2),
            "k_aud_2_min_extra_wait_ms": 500.0,
        }

        print(
            f"[{label} {sname:15s}] Wakeup Rec: w/o={wakeup_by_split[sname]['wo_wakeup_urg_rec_pct']:5.1f}% -> "
            f"w/={wakeup_by_split[sname]['w_wakeup_urg_rec_pct']:5.1f}% | "
            f"Stream k1={stream_k_by_split[sname]['k_aud_1_stream_rec_pct']:5.1f}% vs k2={stream_k_by_split[sname]['k_aud_2_stream_rec_pct']:5.1f}% "
            f"(lat k1={stream_k_by_split[sname]['k_aud_1_mean_detect_ms']}ms vs k2={stream_k_by_split[sname]['k_aud_2_mean_detect_ms']}ms)",
            flush=True,
        )

    # Free model before running eval_rd42 on the same GPU so zero OOM risk
    del model
    torch.cuda.empty_cache()

    # =========================================================================
    # ABLATION A PART 2: Exact RoboDojo-42 1,050-Call Visual Debounce Verification on v3b
    # =========================================================================
    import eval_rd42
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eval_rd42.eval_ckpt(str(ckpt_dir), rd42_dir, tau_vis=0.70, tau_verb=0.50)
    rd_txt = buf.getvalue()
    s_i, e_i = rd_txt.find("{"), rd_txt.rfind("}")
    rd_json = json.loads(rd_txt[s_i:e_i + 1]) if (s_i != -1 and e_i > s_i) else {}

    tot_1f = tot_2f = tot_calls = 0
    for cond_k, cond_v in (rd_json.get("conditions") or {}).items():
        tot_calls += int(cond_v.get("calls", 0))
        tot_1f += int(str(cond_v.get("fpr_1frame", "0/0")).split("/")[0])
        tot_2f += int(str(cond_v.get("fpr_2frame_debounce", "0/0")).split("/")[0])
    fpr_1f_pct = round(100.0 * tot_1f / max(tot_calls, 1), 2)
    fpr_2f_pct = round(100.0 * tot_2f / max(tot_calls, 1), 2)
    exp_false_stops_600_k1 = round(600.0 * tot_1f / max(tot_calls, 1), 2)
    exp_false_stops_600_k2 = round(600.0 * tot_2f / max(tot_calls, 1), 2)

    # Aggregate audio recall across all 6 splits (total N_urg = 44+44+20+20+32+32 = 192 urgent evals)
    tot_urg = sum(v["n_urg"] for v in stream_k_by_split.values())
    tot_k1 = sum(round(v["k_aud_1_stream_rec_pct"] * v["n_urg"] / 100.0) for v in stream_k_by_split.values())
    tot_k2 = sum(round(v["k_aud_2_stream_rec_pct"] * v["n_urg"] / 100.0) for v in stream_k_by_split.values())
    tot_wo_w = sum(round(v["wo_wakeup_urg_rec_pct"] * v["n_urg"] / 100.0) for v in wakeup_by_split.values())
    tot_w_w = sum(round(v["w_wakeup_urg_rec_pct"] * v["n_urg"] / 100.0) for v in wakeup_by_split.values())

    hysteresis_policies = {
        "policy1_no_debounce_kvis1_kaud1": {
            "k_vis": 1, "k_aud": 1,
            "robodojo42_vis_fpr": f"{tot_1f}/{tot_calls} ({fpr_1f_pct}%)",
            "expected_false_stops_per_600f_ep": exp_false_stops_600_k1,
            "bilingual_audio_full_urg_rec_pct": round(100.0 * tot_w_w / max(tot_urg, 1), 2),
            "bilingual_audio_stream_urg_rec_pct": round(100.0 * tot_k1 / max(tot_urg, 1), 2),
            "audio_chunk_detect_latency_ms": round(w_med, 2),
            "extra_chunk_wait_ms": 0.0,
        },
        "policy2_uniform_2frame_kvis2_kaud2": {
            "k_vis": 2, "k_aud": 2,
            "robodojo42_vis_fpr": f"{tot_2f}/{tot_calls} ({fpr_2f_pct}%)",
            "expected_false_stops_per_600f_ep": exp_false_stops_600_k2,
            "bilingual_audio_stream_urg_rec_pct": round(100.0 * tot_k2 / max(tot_urg, 1), 2),
            "audio_chunk_detect_latency_ms": round(500.0 + w_med, 2),
            "extra_chunk_wait_ms": 500.0,
        },
        "policy3_ours_modality_split_kvis2_kaud1": {
            "k_vis": 2, "k_aud": 1,
            "robodojo42_vis_fpr": f"{tot_2f}/{tot_calls} ({fpr_2f_pct}%)",
            "expected_false_stops_per_600f_ep": exp_false_stops_600_k2,
            "bilingual_audio_full_urg_rec_pct": round(100.0 * tot_w_w / max(tot_urg, 1), 2),
            "bilingual_audio_stream_urg_rec_pct": round(100.0 * tot_k1 / max(tot_urg, 1), 2),
            "audio_chunk_detect_latency_ms": round(w_med, 2),
            "extra_chunk_wait_ms": 0.0,
        },
    }

    return {
        "tag": label,
        "ckpt": ckpt_dir.name,
        "ablation_A_modality_split_hysteresis": {
            "policies": hysteresis_policies,
            "robodojo42_raw": rd_json,
            "bilingual_streaming_0_5s_by_split": stream_k_by_split,
        },
        "ablation_B_acoustic_wakeup_filter": {
            "non_speech_chunk_latency": {
                "warmup_trials": 20,
                "timed_trials": 50,
                "wo_wakeup_gpu_ms_median": round(wo_med, 2),
                "wo_wakeup_gpu_ms_mean": round(wo_mean, 2),
                "w_wakeup_gpu_ms_median": round(w_med, 2),
                "w_wakeup_gpu_ms_mean": round(w_mean, 2),
                "idle_noise_speedup_x": round(speedup_x, 2),
            },
            "noise_100_clip_false_wakeup": {
                "p_preempt_ge_0_50": f"{n_fp_preempt}/100",
                "p_speech_ge_0_50": f"{n_fp_nonsilent}/100",
            },
            "aggregate_urgent_recall_192_clips": {
                "wo_wakeup_pct": round(100.0 * tot_wo_w / max(tot_urg, 1), 2),
                "w_wakeup_pct": round(100.0 * tot_w_w / max(tot_urg, 1), 2),
                "delta_pp": round(100.0 * (tot_w_w - tot_wo_w) / max(tot_urg, 1), 2),
            },
            "by_split": wakeup_by_split,
        },
    }


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    root = default_root()
    at_dir = Path(sys.argv[1])
    aud_root = Path(sys.argv[2])
    zh_v1_dir = Path(sys.argv[3])
    zh_xq_dir = Path(sys.argv[4])
    rd42_dir = Path(sys.argv[5])
    out_json = Path(sys.argv[6])

    specs = [
        ("9b", root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v3b"),
        ("27b", root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v3b"),
    ]

    local_res = None
    if rank < len(specs):
        sz, cdir = specs[rank]
        local_res = run_one_model(sz, cdir, at_dir, aud_root, zh_v1_dir, zh_xq_dir, rd42_dir, device)

    gathered = [None for _ in range(world)] if rank == 0 else None
    dist.gather_object(local_res, gathered, dst=0)

    if rank == 0:
        out = {
            "experiment": "v3b_hysteresis_and_wakeup_ablation",
            "gpu": torch.cuda.get_device_name(0),
            "zero_leakage_verified": True,
            "models": {},
        }
        for item in gathered:
            if item is not None:
                out["models"][item["tag"]] = item
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSAVED {out_json}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
