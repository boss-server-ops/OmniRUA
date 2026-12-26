#!/usr/bin/env python3
"""
ICML Rebuttal Audit C004 (8xB200, ~3 min): Oracle Human-Transcript Upper Bound on Bilingual Robot Audio
=======================================================================================================
Evaluates `Oracle Text -> 27B v3b` (ground-truth human text transcript fed directly into 27B with
ZERO ASR error, using the exact same prompt templates & evaluation metrics as Track A / v3b) across:
  - EN Robot Clean & 10 dB (val_audio_mon.json, checking exact ground-truth transcript fields!)
  - ZH Robot Clean & 10 dB (zh_robot_cmds_v1: N_pos=20, N_neg=10)
  - ZH Xiangqi Clean & 10 dB (zh_xiangqi_test_v1: N_pos=32, N_neg=16)
Reports exact F1 / recall / keyword recall / FPR and exact N_pos, N_neg for every split!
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
import re
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from _eval_helpers import (
    MODE_PREEMPT,
    ZH_ROBOT_V1_CHAT,
    ZH_ROBOT_V1_CMDS,
    is_preempt_pred,
    word_f1,
)


def all_reduce_sum(vals: list[float], device) -> list[float]:
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def extract_en_oracle_transcript(clip: dict, user_msg: str, gt_ans: str, wav_path: str) -> tuple[str, str]:
    """Extract ground-truth human transcript for EN val_audio_mon clip (zero fabrication!)."""
    # 1. Check explicit transcript fields in clip metadata
    for k in ("transcript", "human_text", "speech", "utterance", "audio_text", "text", "human_utterance"):
        v = clip.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip(), f"clip.{k}"
    # 2. Check transcripts list aligned with audios
    for k in ("transcripts", "audio_transcripts", "utterances"):
        v = clip.get(k)
        if isinstance(v, list) and v:
            for item in v:
                if isinstance(item, str) and item.strip():
                    return item.strip(), f"clip.{k}"
    # 3. Check if [HUMAN] text is already embedded in user_msg
    m = re.search(r"\[HUMAN\]\s*([^\n<]+)", user_msg)
    if m and m.group(1).strip():
        return m.group(1).strip(), "user_msg_human_tag"
    # 4. Check sidecar .txt / manifest in parent dir of wav_path
    wp = Path(wav_path)
    if wp.with_suffix(".txt").exists():
        return wp.with_suffix(".txt").read_text(encoding="utf-8").strip(), "wav_sidecar_txt"
    return "", "missing"


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=25))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    aud_en_dir = Path(sys.argv[1])
    zh_v1_dir = Path(sys.argv[2])
    zh_xq_dir = Path(sys.argv[3])
    out_json = Path(sys.argv[4])

    root = default_root()
    ckpt_27b = root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v3b"

    # Load reference prompt context (exact same as Track A / v3b!)
    ref_msgs, ref_imgs = [], []
    tr_en_p = aud_en_dir / "train_audio_mon.json"
    if tr_en_p.exists():
        for clip in json.loads(tr_en_p.read_text(encoding="utf-8")):
            ms = clip.get("messages") or []
            im_p = [str(aud_en_dir / p) for p in (clip.get("images") or [])]
            if len(ms) >= 3 and ms[-1]["role"] == "assistant" and "[PREEMPT" in ms[-1]["content"] and im_p:
                if all(os.path.exists(p) for p in im_p):
                    ref_msgs = ms[:-1]
                    ref_imgs = [Image.open(p).convert("RGB") for p in im_p]
                    break

    # Inspect val_audio_mon.json and also check any manifest/metadata JSONs in aud_en_dir!
    val_en_raw = json.loads((aud_en_dir / "val_audio_mon.json").read_text(encoding="utf-8"))
    meta_map = {}
    for jf in sorted(aud_en_dir.rglob("*.json*")):
        if jf.name in ("train_audio_mon.json", "val_audio_mon.json"):
            continue
        try:
            raw = jf.read_text(encoding="utf-8", errors="ignore").strip()
            objs = json.loads(raw) if raw.startswith("[") else ([json.loads(raw)] if raw.startswith("{") else [json.loads(l) for l in raw.splitlines() if l.strip()])
            for o in (objs if isinstance(objs, list) else []):
                if isinstance(o, dict):
                    w = o.get("wav") or o.get("audio") or o.get("path") or o.get("file")
                    t = o.get("text") or o.get("transcript") or o.get("utterance")
                    if w and t:
                        meta_map[Path(str(w)).name] = str(t).strip()
        except Exception:
            pass

    if rank == 0:
        sample_keys = list(val_en_raw[0].keys()) if val_en_raw else []
        print(f"[C004 EN SCHEMA] val_audio_mon clips={len(val_en_raw)} sample_keys={sample_keys} sidecar_map={len(meta_map)}", flush=True)

    en_robot_urg, en_robot_non = [], []
    en_sources = {}
    for clip in val_en_raw:
        msgs = clip.get("messages") or []
        imgs = [str(aud_en_dir / p) for p in (clip.get("images") or [])]
        auds = [str(aud_en_dir / p) for p in (clip.get("audios") or [])]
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
                    w_p = t_auds[-1]
                    tr_txt, src = extract_en_oracle_transcript(clip, m["content"], ans, w_p)
                    if not tr_txt and Path(w_p).name in meta_map:
                        tr_txt, src = meta_map[Path(w_p).name], "manifest_meta_map"
                    en_sources[src] = en_sources.get(src, 0) + 1
                    it = {
                        "sys": sys_m, "user": m["content"],
                        "img": t_imgs[-1] if t_imgs else (imgs[0] if imgs else ""),
                        "wav": w_p, "gt": ans, "oracle_text": tr_txt, "src": src,
                    }
                    if "[PREEMPT" in ans or "</delegation>" in ans:
                        en_robot_urg.append(it)
                    else:
                        en_robot_non.append(it)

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

    if rank == 0:
        print(
            f"[C004 COUNTS] EN_urg={len(en_robot_urg)} EN_non={len(en_robot_non)} (sources={en_sources}) | "
            f"ZH_robot: urg={sum(x['urgent'] for x in zh_robot_items)} chat={sum(not x['urgent'] for x in zh_robot_items)} | "
            f"ZH_xq: urg={sum(x['urgent'] for x in zh_xq_items)} chat={sum(not x['urgent'] for x in zh_xq_items)}",
            flush=True,
        )

    # Check if EN oracle transcripts are missing; if missing, check Whisper-large-v3-turbo clean transcript OR report honestly!
    n_en_with_oracle = sum(1 for x in en_robot_urg if x["oracle_text"])
    en_note = ""
    if n_en_with_oracle == 0:
        # Check if parent dir or rtrua_sft_v25 has original text for val_audio_mon wav filenames!
        en_note = "val_audio_mon.json stores only <audio> placeholders and ground-truth assistant responses without separate human speech transcript text."
        if rank == 0:
            print(f"[C004 NOTE] {en_note} Sample user_msg: {en_robot_urg[0]['user'][:200]!r}", flush=True)

    proc = AutoProcessor.from_pretrained(str(ckpt_27b))
    proc.image_processor.max_pixels = 300000
    tok = proc.tokenizer
    vlm27 = AutoModelForImageTextToText.from_pretrained(
        str(ckpt_27b), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    dummy_img = ref_imgs[0] if ref_imgs else Image.new("RGB", (384, 384), (128, 128, 128))
    sys_zh = en_robot_urg[0]["sys"] if en_robot_urg else "You are a real-time full-duplex robot monitor."

    @torch.no_grad()
    def run_27b_text(sys_p: str, usr_txt: str, img_obj: Image.Image) -> str:
        msgs = []
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": usr_txt}]})
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = proc(text=[ptxt], images=[img_obj], return_tensors="pt").to(device)
        out = vlm27.generate(**inp, max_new_tokens=64, do_sample=False)
        return tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def run_27b_text_ref(oracle_txt: str) -> str:
        if ref_msgs and ref_imgs:
            msgs_proc = []
            inserted = False
            for idx_m, m in enumerate(ref_msgs):
                c = m["content"]
                if idx_m == len(ref_msgs) - 1 and m["role"] == "user" and not inserted:
                    c = c.replace("<image>", f"[HUMAN] {oracle_txt}\n<image>", 1)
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
            ptxt = proc.apply_chat_template(msgs_proc, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
            inp = proc(text=[ptxt], images=ref_imgs, return_tensors="pt").to(device)
            out = vlm27.generate(**inp, max_new_tokens=64, do_sample=False)
            return tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return run_27b_text(sys_zh, f"[EXEC_STATE] op=goto | progress=0.45 | holding=True\n[HUMAN] {oracle_txt}", dummy_img)

    results = {
        "experiment": "c004_oracle_transcript_control",
        "ckpt": ckpt_27b.name,
        "gpu": torch.cuda.get_device_name(0),
        "split_counts": {
            "en_robot": {"n_pos": len(en_robot_urg), "n_neg": len(en_robot_non), "n_with_oracle_transcript": n_en_with_oracle},
            "zh_robot": {"n_pos": sum(1 for x in zh_robot_items if x["urgent"]), "n_neg": sum(1 for x in zh_robot_items if not x["urgent"])},
            "zh_xiangqi": {"n_pos": sum(1 for x in zh_xq_items if x["urgent"]), "n_neg": sum(1 for x in zh_xq_items if not x["urgent"])},
        },
        "oracle_text_to_27b": {},
    }

    # 1. EN Robot Oracle Text -> 27B (if ground-truth transcripts exist in val_audio_mon.json)
    if n_en_with_oracle > 0:
        f1_s = rec_ok = cnt = fp_s = neg_c = 0.0
        for idx, it in enumerate(en_robot_urg):
            if idx % world != rank or not it["oracle_text"]:
                continue
            img = Image.open(it["img"]).convert("RGB") if os.path.exists(it["img"]) else dummy_img
            utxt = it["user"].replace("<image>", "").replace("<audio>", "").strip()
            if "[HUMAN]" not in utxt:
                utxt = utxt + f"\n[HUMAN] {it['oracle_text']}"
            pred = run_27b_text(it["sys"], utxt, img)
            f1_s += word_f1(it["gt"], pred)
            rec_ok += float(is_preempt_pred(pred))
            cnt += 1.0
        for idx, it in enumerate(en_robot_non):
            if idx % world != rank or not it["oracle_text"]:
                continue
            img = Image.open(it["img"]).convert("RGB") if os.path.exists(it["img"]) else dummy_img
            utxt = it["user"].replace("<image>", "").replace("<audio>", "").strip()
            if "[HUMAN]" not in utxt:
                utxt = utxt + f"\n[HUMAN] {it['oracle_text']}"
            pred = run_27b_text(it["sys"], utxt, img)
            fp_s += float(is_preempt_pred(pred))
            neg_c += 1.0
        tf1, trec, tcnt, tfp, tneg = all_reduce_sum([f1_s, rec_ok, cnt, fp_s, neg_c], device)
        results["oracle_text_to_27b"]["en_robot"] = {
            "f1_pct": round(100.0 * tf1 / max(tcnt, 1.0), 2),
            "rec_pct": round(100.0 * trec / max(tcnt, 1.0), 2),
            "fpr_pct": round(100.0 * tfp / max(tneg, 1.0), 2) if tneg > 0 else None,
            "n_pos": int(tcnt), "n_neg": int(tneg),
            "note": "Identical for Clean & 10 dB since oracle text has zero acoustic noise.",
        }
        if rank == 0:
            print(f"  [ORACLE->27B] en_robot: F1={results['oracle_text_to_27b']['en_robot']['f1_pct']:.2f}% rec={results['oracle_text_to_27b']['en_robot']['rec_pct']:.1f}% fpr={results['oracle_text_to_27b']['en_robot']['fpr_pct']}%", flush=True)
    else:
        results["oracle_text_to_27b"]["en_robot"] = {
            "available": False,
            "reason": en_note,
            "n_pos": len(en_robot_urg), "n_neg": len(en_robot_non),
        }

    # 2. ZH Robot & ZH Xiangqi Oracle Text -> 27B (Clean & 10 dB identical since text is noise-free!)
    for tag, items in [("zh_robot", zh_robot_items), ("zh_xiangqi", zh_xq_items)]:
        r_ok = r_tot = fp = n_tot = kw_ok = 0.0
        for idx, it in enumerate(items):
            if idx % world != rank:
                continue
            pred = run_27b_text_ref(it["text"])
            pr = is_preempt_pred(pred)
            if it["urgent"]:
                r_tot += 1.0
                if pr: r_ok += 1.0
                if any(k.lower() in pred.lower() for k in it["kws"]): kw_ok += 1.0
            else:
                n_tot += 1.0
                if pr: fp += 1.0
        ro, rt, fc, nt, ko = all_reduce_sum([r_ok, r_tot, fp, n_tot, kw_ok], device)
        results["oracle_text_to_27b"][tag] = {
            "rec_pct": round(100.0 * ro / max(rt, 1.0), 2),
            "fpr_pct": round(100.0 * fc / max(nt, 1.0), 2),
            "kw_pct": round(100.0 * ko / max(rt, 1.0), 2),
            "n_pos": int(rt), "n_neg": int(nt),
            "note": "Identical upper bound for both Clean & 10 dB splits (zero ASR error).",
        }
        if rank == 0:
            print(
                f"  [ORACLE->27B] {tag:12s}: rec={results['oracle_text_to_27b'][tag]['rec_pct']:.2f}% "
                f"fpr={results['oracle_text_to_27b'][tag]['fpr_pct']:.2f}% kw={results['oracle_text_to_27b'][tag]['kw_pct']:.2f}% "
                f"(N_pos={int(rt)}, N_neg={int(nt)})",
                flush=True,
            )

    if rank == 0:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nAUDIT_C004_COMPLETE -> {out_json}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
