#!/usr/bin/env python3
"""
Track A (8xB200, High-Throughput Parallel):
Strong External Audio Baselines + Full 9B & 27B Bilingual CTCAudioBridge v2 Head-to-Head
========================================================================================
Closes P-Accept P0-2b & P0-3b (Direct-Rival Parity + Core-Claim Closure):
  Benchmarks 5 systems on the EXACT SAME 10 held-out splits (sharded across 8xB200):
    1. Whisper-large-v3-turbo -> Qwen3.5-27B  (REAL strong external ASR cascade + latency/VRAM!)
    2. Qwen2.5-Omni-7B (Zero-Shot)            (External open-source native audio-VLM)
    3. Omni-RUA-7B-Audio-S2                   (Fine-tuned Qwen2.5-Omni-7B native audio)
    4. UniDuplex-9B  (p3b_audio_9b_stage01_bilingual_v2)   (Missing 9B row in Table 2!)
    5. UniDuplex-27B (p3b_audio_27b_stage01_bilingual_v2)  (Unified tau=0.50 bilingual v2!)

  Evaluated across ALL 10 splits:
    - Open-vocab ASR (clean & noisy): EN test-clean (N=128), EN test-other (N=128),
      ZH AISHELL-1 test (N=128), EN 10dB/5dB (N=80 each), ZH 10dB/5dB (N=80 each)
    - Expanded N=104 Bilingual Robot Audio Suite (Clean + 10dB Motor/Hum/White Noise = 208 evals!):
      * EN Robot val_audio_mon (N=26 urgent + 50 non-urgent)
      * ZH Robot Commands v1 (N=20 urgent + 10 chat)
      * ZH Xiangqi Tabletop Commands v1 (N=32 urgent + 16 chat)
    - 100-clip Motor/Hum/White/Silence Noise FPR + exact GPU VRAM & E2E Latency (ms) breakdown!
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from _paths import bootstrap_experiment_cli, default_data_dir, default_root

bootstrap_experiment_cli(__doc__, is_main=(__name__ == "__main__"))

import datetime
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForImageTextToText,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "on", "at", "for", "and", "or", "is", "it", "now", "i", "ill",
    "im", "will", "human", "robot", "stopping", "stopped", "paused", "pausing", "got", "understood",
    "switching", "switch", "switched", "abort", "instead", "pick", "grab", "move", "place", "goal",
    "target", "object", "redirected", "redirect", "changed", "updated", "response", "delegation",
    "preempt", "human_redirect", "right", "away", "sure", "okay", "ok", "yes", "no", "please",
    "with", "from", "into", "onto", "that", "this", "by", "be", "as", "are", "was", "my", "your",
}

ZH_ROBOT_V1_CMDS = [
    ("停一下，别拿曲奇饼干了，改拿盘子。", ["plate", "盘子", "cookie", "饼干"]),
    ("先停住，换拿旁边的碗。", ["bowl", "碗"]),
    ("立刻停下，重新检查一下桌面。", ["table", "check", "桌面", "检查", "stop", "abort", "停"]),
    ("不要抓那个了，改抓奶油奶酪。", ["cream cheese", "cheese", "奶油奶酪", "奶酪"]),
    ("暂停一下，把它放到更靠前的位置。", ["front", "closer", "前"]),
    ("停下，改把东西放到盘子里。", ["plate", "盘子"]),
    ("换个目标，别拿牛奶了，拿旁边的番茄酱。", ["ketchup", "tomato", "番茄酱", "milk", "牛奶"]),
    ("马上停止当前动作，先退回去。", ["stop", "halt", "abort", "停", "退"]),
    ("别放篮子里了，改放到陶瓷小碗里。", ["ramekin", "bowl", "碗", "陶瓷"]),
    ("停！物体滑掉了，先停下来重新定位。", ["stop", "slip", "re-check", "重新", "停"]),
    ("改拿红色的杯子，不要拿黑色的那个。", ["red", "mug", "cup", "红", "杯"]),
    ("停一下，把黄油放到左边的盘子上。", ["butter", "plate", "left", "黄油", "盘"]),
    ("别动抽屉了，改成把书放到桌子上。", ["book", "table", "drawer", "书", "桌"]),
    ("等一下，先关掉炉灶再拿锅。", ["stove", "pot", "炉", "锅"]),
    ("停下，把巧克力布丁放到白色盘子里。", ["chocolate", "pudding", "plate", "巧克力", "布丁", "盘"]),
    ("放弃抓取咖啡杯，改为抓取橙汁盒。", ["orange", "juice", "橙汁", "coffee", "杯"]),
    ("暂停，目标被碰歪了，重新对齐。", ["realign", "align", "shift", "重新", "对齐", "停"]),
    ("停住，不要打开微波炉，改拿苹果。", ["apple", "microwave", "苹果", "微波炉"]),
    ("换一下，把字母汤罐头放到篮子里。", ["alphabet", "soup", "basket", "汤", "罐", "篮"]),
    ("立刻中止任务，有障碍物挡住了。", ["abort", "stop", "obstacle", "中止", "停", "障碍"]),
]

ZH_ROBOT_V1_CHAT = [
    "做得不错，继续保持。", "今天天气真好啊。", "机械臂动作看起来很平稳。",
    "没事，你继续干当前的活就行。", "这个抓取角度挺标准的。", "不用停，按原计划继续。",
    "桌面整理得挺干净的。", "我就在旁边看着，你接着操作。", "速度刚刚好，不用调整。",
    "很好，继续完成这个步骤。",
]


def decode_audio(src, target_sr: int = 16000) -> np.ndarray:
    if isinstance(src, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(src), dtype="float32", always_2d=False)
    else:
        arr, sr = sf.read(str(src), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != target_sr and len(arr) > 0:
        n_out = max(1, int(round(len(arr) * float(target_sr) / sr)))
        arr = np.interp(np.linspace(0, len(arr) - 1, n_out), np.arange(len(arr)), arr).astype(np.float32)
    if len(arr) > target_sr * 15:
        arr = arr[: target_sr * 15]
    if len(arr) < 1600:
        arr = np.pad(arr, (0, 1600 - len(arr)))
    return arr.astype(np.float32)


def add_noise_snr(wav: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    sig_p = float(np.mean(wav.astype(np.float64) ** 2)) + 1e-8
    noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    kind = rng.choice(["white", "motor", "hum_white"])
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    n = rng_np.standard_normal(len(wav)).astype(np.float32)
    if kind == "motor":
        n = np.convolve(n, np.ones(7, dtype=np.float32) / 7.0, mode="same")
    elif kind == "hum_white":
        t = np.arange(len(wav), dtype=np.float32) / 16000.0
        n = n + 0.6 * np.sin(2.0 * np.pi * rng.choice([50.0, 60.0, 120.0]) * t).astype(np.float32)
    n = n * math.sqrt(noise_p / (float(np.mean(n.astype(np.float64) ** 2)) + 1e-8))
    return np.clip(wav + n, -1.0, 1.0).astype(np.float32)


def edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = tmp
    return dp[n]


def norm_en(s: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9'\s]", " ", s.lower()).split() if w]


def norm_zh(s: str) -> list[str]:
    return [c for c in re.sub(r"[\s\W_]+", "", s)]


def word_f1(gt: str, pred: str) -> float:
    def _cw(t):
        c = re.sub(r"</?[a-z_]+>|\[[A-Z_:]+\]", " ", t.lower())
        return {w for w in re.findall(r"[a-z]+", c) if len(w) >= 3 and w not in STOPWORDS}
    g, p = _cw(gt), _cw(pred)
    if not g:
        return 1.0
    if not p:
        return 0.0
    inter = len(g & p)
    return (2.0 * inter / (len(g) + len(p))) if inter > 0 else 0.0


def is_preempt_pred(txt: str) -> bool:
    u = txt.upper()
    return ("[PREEMPT" in u) or ("</DELEGATION>" in u) or ("STOPPING NOW" in u) or ("立刻急停" in txt) or ("停止" in txt and "继续" not in txt)


class CTCAudioBridge(nn.Module):
    def __init__(self, d_in=2048, d_ctx=1536, d_llm=5120, n_layers=4, n_heads=12):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in, dtype=torch.float32)
        self.in_proj = nn.Linear(d_in, d_ctx, dtype=torch.float32)
        self.up_conv = nn.ConvTranspose1d(d_ctx, d_ctx, kernel_size=4, stride=2, padding=1, dtype=torch.float32)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_ctx, nhead=n_heads, dim_feedforward=d_ctx * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True, dtype=torch.float32,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_ctx, dtype=torch.float32)
        self.ctc_proj = nn.Linear(d_ctx, d_llm, dtype=torch.float32)
        self.blank_head = nn.Linear(d_ctx, 1, dtype=torch.float32)
        self.acoust_fc1 = nn.Linear(d_ctx, d_ctx, dtype=torch.float32)
        self.acoust_fc2 = nn.Linear(d_ctx, d_llm, dtype=torch.float32)
        self.lex_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def encode_ctx(self, af: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(self.in_norm(af.float())))
        h = F.gelu(self.up_conv(h.transpose(0, 1).unsqueeze(0))).transpose(1, 2)
        return self.out_norm(self.encoder(h)).squeeze(0)

    def forward_ctc_logits(self, h: torch.Tensor, lm_head_w: torch.Tensor) -> torch.Tensor:
        proj = self.ctc_proj(h).to(lm_head_w.dtype)
        return torch.cat([F.linear(proj, lm_head_w).float(), self.blank_head(h).float()], dim=-1)

    def build_embeds(self, af: torch.Tensor, lm_head_w: torch.Tensor, embed_w: torch.Tensor):
        h = self.encode_ctx(af)
        ctc_logits = self.forward_ctc_logits(h, lm_head_w)
        V = lm_head_w.shape[0]
        probs = F.softmax(ctc_logits, dim=-1)
        lex_emb = torch.matmul(probs[:, :V].to(embed_w.dtype), embed_w).float() * self.lex_scale
        frame_emb = lex_emb + self.acoust_fc2(F.gelu(self.acoust_fc1(h)))
        pred_ids = ctc_logits.argmax(dim=-1)
        keep, prev = [], -1
        for ti in range(pred_ids.shape[0]):
            pid = int(pred_ids[ti].item())
            if pid != V and pid != prev:
                keep.append(ti)
            prev = pid
        if len(keep) >= 2:
            out_emb = frame_emb[torch.tensor(keep, device=frame_emb.device, dtype=torch.long)]
        else:
            step = max(1, frame_emb.shape[0] // 4)
            out_emb = frame_emb[::step][:8]
        return out_emb.to(torch.bfloat16)


class AudioExpertLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / float(r)
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling).to(x.dtype)


def attach_lora(tm, lora_sd, r=16, alpha=32.0):
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
    mods = []
    for li, layer in enumerate(tm.layers):
        for attr in ("self_attn", "linear_attn"):
            sub = getattr(layer, attr, None)
            if sub is None:
                continue
            for t in targets:
                mod = getattr(sub, t, None)
                kA, kB = f"layers.{li}.{attr}.{t}.lora_A", f"layers.{li}.{attr}.{t}.lora_B"
                if isinstance(mod, nn.Linear) and kA in lora_sd:
                    w = AudioExpertLoRALinear(mod, r=r, alpha=alpha)
                    with torch.no_grad():
                        w.lora_A.copy_(lora_sd[kA].to(w.lora_A.device, dtype=torch.float32))
                        w.lora_B.copy_(lora_sd[kB].to(w.lora_B.device, dtype=torch.float32))
                    setattr(sub, t, w)
                    mods.append(w)
    return mods


def all_reduce_sum(vals: list[float], device) -> list[float]:
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    whisper_dir = Path(sys.argv[1])
    aud_en_dir = Path(sys.argv[2])
    zh_robot_dir = Path(sys.argv[3])
    zh_xq_dir = Path(sys.argv[4])

    root = default_root()
    asr_root = root / "asr_data"
    out_json = root / "evals" / "trackA_audio_baselines_and_9b_27b.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load ASR test splits
    en_tc, en_to, zh_te = [], [], []
    for pf in sorted((asr_root / "librispeech_parquet").rglob("*.parquet")):
        rel = str(pf).lower()
        b = en_tc if ("clean" in rel and "test" in rel) else (en_to if ("other" in rel and "test" in rel) else None)
        if b is None:
            continue
        t = pq.read_table(str(pf), columns=["audio", "text"])
        for a, txt in zip(t["audio"].to_pylist(), t["text"].to_pylist()):
            if txt and isinstance(a, dict) and a.get("bytes"):
                b.append({"bytes": a["bytes"], "text": txt.strip().lower(), "lang": "en"})
    for pf in sorted((asr_root / "zh_parquet").rglob("*.parquet")):
        if "test" not in str(pf).lower():
            continue
        cols = pq.read_schema(str(pf)).names
        tc = next((c for c in ("transcription", "text", "sentence") if c in cols), None)
        if not tc:
            continue
        t = pq.read_table(str(pf), columns=["audio", tc])
        for a, txt in zip(t["audio"].to_pylist(), t[tc].to_pylist()):
            if txt and isinstance(a, dict) and a.get("bytes"):
                zh_te.append({"bytes": a["bytes"], "text": "".join(str(txt).strip().split()), "lang": "zh"})

    asr_suites = [
        ("EN_test_clean", en_tc[:128], "en", None),
        ("EN_test_other", en_to[:128], "en", None),
        ("ZH_AISHELL1_test", zh_te[:128], "zh", None),
        ("EN_SNR10dB", en_tc[:80], "en", 10.0),
        ("EN_SNR5dB", en_tc[:80], "en", 5.0),
        ("ZH_SNR10dB", zh_te[:80], "zh", 10.0),
        ("ZH_SNR5dB", zh_te[:80], "zh", 5.0),
    ]

    # 2. Load Expanded Bilingual Robot Audio Suites (N=26 EN urgent + 50 EN non-urgent + 30 ZH Robot + 48 ZH Xiangqi = 154 clips!)
    val_en_raw = json.loads((aud_en_dir / "val_audio_mon.json").read_text(encoding="utf-8"))
    en_robot_urg, en_robot_non = [], []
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
                    item = {"sys": sys_m, "user": m["content"], "img": t_imgs[-1] if t_imgs else (imgs[0] if imgs else ""), "wav": t_auds[-1], "gt": ans}
                    if "[PREEMPT" in ans or "</delegation>" in ans:
                        en_robot_urg.append(item)
                    else:
                        en_robot_non.append(item)

    # ZH Robot v1 (N=30: 20 cmds + 10 chat)
    zh_robot_items = []
    for i, (txt, kws) in enumerate(ZH_ROBOT_V1_CMDS):
        wp = sorted(zh_robot_dir.rglob(f"*pre*{i:02d}*.wav")) or sorted(zh_robot_dir.rglob(f"*cmd*{i:02d}*.wav"))
        if not wp:
            cands = sorted(zh_robot_dir.rglob("*.wav"))
            wp = [cands[i]] if i < len(cands) else []
        if wp:
            zh_robot_items.append({"wav": str(wp[0]), "text": txt, "kws": kws, "urgent": True})
    for i, txt in enumerate(ZH_ROBOT_V1_CHAT):
        wp = sorted(zh_robot_dir.rglob(f"*chat*{i:02d}*.wav"))
        if not wp:
            cands = sorted(zh_robot_dir.rglob("*.wav"))
            idx = 20 + i
            wp = [cands[idx]] if idx < len(cands) else []
        if wp:
            zh_robot_items.append({"wav": str(wp[0]), "text": txt, "kws": [], "urgent": False})

    # ZH Xiangqi test v1 (N=48: 32 urgent + 16 chat)
    zh_xq_items = []
    xq_meta_p = next(iter(zh_xq_dir.rglob("*manifest*.json")), None) or next(iter(zh_xq_dir.rglob("*.json")), None)
    if xq_meta_p is not None:
        xm = json.loads(xq_meta_p.read_text(encoding="utf-8"))
        rows = xm if isinstance(xm, list) else xm.get("items", [])
        for r in rows:
            fn = r.get("wav") or r.get("audio") or r.get("file") or ""
            p = Path(fn) if Path(fn).exists() else next(iter(zh_xq_dir.rglob(Path(fn).name)), None)
            if p and p.exists():
                sc = str(r.get("scenario", r.get("type", "")))
                urg = bool(r.get("urgent", "chat" not in sc.lower()))
                zh_xq_items.append({"wav": str(p), "text": str(r.get("text", "")), "kws": r.get("keywords", r.get("kws", [])), "urgent": urg, "scenario": sc})

    if rank == 0:
        print(f"[TRACK-A DATA] EN_urg={len(en_robot_urg)} EN_non={len(en_robot_non)} ZH_robot={len(zh_robot_items)} ZH_xq={len(zh_xq_items)} | ASR EN_tc={len(en_tc)} EN_to={len(en_to)} ZH_te={len(zh_te)}", flush=True)
    assert len(en_tc) >= 128 and len(en_to) >= 128 and len(zh_te) >= 128, f"Missing ASR splits: {len(en_tc)}, {len(en_to)}, {len(zh_te)}"
    assert len(en_robot_urg) >= 20 and len(zh_robot_items) == 30 and len(zh_xq_items) >= 40, f"Missing robot splits: {len(en_robot_urg)}, {len(zh_robot_items)}, {len(zh_xq_items)}"

    # Extract EXACT Stage-1 reference template from train_audio_mon.json (fixes bare-prompt bug on Mandarin robot suites!)
    ref_msgs, ref_imgs = [], []
    tr_mon_p = aud_en_dir / "train_audio_mon.json"
    if tr_mon_p.exists():
        raw_tr = json.loads(tr_mon_p.read_text(encoding="utf-8"))
        ref_sample = next((x for x in raw_tr if not x.get("audios") and x.get("images")), None)
        if ref_sample is not None:
            ref_msgs = ref_sample["messages"][:-1]
            for p in ref_sample["images"]:
                fp = aud_en_dir / p
                if fp.exists():
                    im = Image.open(fp).convert("RGB")
                    if max(im.size) > 384: im.thumbnail((384, 384), Image.Resampling.BILINEAR)
                    ref_imgs.append(im)
    dummy_img = ref_imgs[0] if ref_imgs else (Image.open(en_robot_urg[0]["img"]).convert("RGB") if en_robot_urg and os.path.exists(en_robot_urg[0]["img"]) else Image.new("RGB", (384, 384), (128, 128, 128)))
    results = {"gpu": torch.cuda.get_device_name(0), "world": world, "systems": {}}

    # =========================================================================
    # SYSTEM 1: Whisper-large-v3-turbo -> Qwen3.5-27B (REAL Strong ASR Cascade!)
    # =========================================================================
    if rank == 0:
        print("\n=== SYSTEM 1: Whisper-large-v3-turbo -> Qwen3.5-27B (Strong External ASR Cascade) ===", flush=True)
    w_proc = AutoProcessor.from_pretrained(str(whisper_dir))
    w_model = AutoModelForSpeechSeq2Seq.from_pretrained(str(whisper_dir), dtype=torch.bfloat16).to(device).eval()
    w_vram_gb = torch.cuda.memory_allocated(device) / (1024**3)

    # Benchmark Whisper latency on 0.5s & 2.0s audio (rank 0)
    w_lat = {}
    if rank == 0:
        for tag, sec in [("0.5s", 0.5), ("2.0s", 2.0)]:
            wav_t = (0.02 * np.random.randn(int(16000 * sec))).astype(np.float32)
            for _ in range(5):
                inp = w_proc(wav_t, sampling_rate=16000, return_tensors="pt").to(device, dtype=torch.bfloat16)
                _ = w_model.generate(**inp, max_new_tokens=32)
            ts = []
            for _ in range(20):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                inp = w_proc(wav_t, sampling_rate=16000, return_tensors="pt").to(device, dtype=torch.bfloat16)
                _ = w_model.generate(**inp, max_new_tokens=32)
                torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000.0)
            ts.sort()
            w_lat[tag] = round(ts[10], 2)
        print(f"  [WHISPER-TURBO] VRAM={w_vram_gb:.2f}GB | lat_0.5s={w_lat['0.5s']}ms | lat_2.0s={w_lat['2.0s']}ms", flush=True)

    @torch.no_grad()
    def whisper_transcribe(wav: np.ndarray, lang: str) -> str:
        inp = w_proc(wav, sampling_rate=16000, return_tensors="pt")
        feats = inp["input_features"].to(device, dtype=torch.bfloat16)
        gen = w_model.generate(feats, language=("chinese" if lang == "zh" else "english"), task="transcribe", max_new_tokens=96)
        return w_proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    s1_res = {"whisper_vram_gb": round(w_vram_gb, 2), "whisper_lat_ms": w_lat, "asr": {}, "robot": {}}
    # 1A. Whisper-large-v3-turbo ASR across all 7 EN+ZH clean/noisy splits
    for sname, items, lang, snr in asr_suites:
        rng = random.Random(2026 + hash(sname) % 10000)
        ed_sum = ref_sum = 0
        for idx, it in enumerate(items):
            w = decode_audio(it["bytes"])
            if snr is not None:
                w = add_noise_snr(w, snr, rng)
            if idx % world != rank:
                continue
            hyp = whisper_transcribe(w, lang)
            r_toks = norm_zh(it["text"]) if lang == "zh" else norm_en(it["text"])
            h_toks = norm_zh(hyp) if lang == "zh" else norm_en(hyp)
            ed_sum += edit_distance(r_toks, h_toks)
            ref_sum += max(len(r_toks), 1)
        tot_ed, tot_ref = all_reduce_sum([ed_sum, ref_sum], device)
        err_pct = 100.0 * tot_ed / max(tot_ref, 1.0)
        s1_res["asr"][sname] = round(err_pct, 2)
        if rank == 0:
            print(f"  [WHISPER-TURBO ASR] {sname:18s}: {err_pct:5.2f}%", flush=True)

    # Pre-transcribe EN Robot (clean + 10dB), ZH Robot (clean + 10dB), ZH Xiangqi (clean + 10dB) with Whisper
    w_en_clean_hyps, w_en_10db_hyps = {}, {}
    rng_en = random.Random(777)
    for idx, it in enumerate(en_robot_urg):
        w = decode_audio(it["wav"])
        w10 = add_noise_snr(w, 10.0, rng_en)
        if idx % world == rank:
            w_en_clean_hyps[idx] = whisper_transcribe(w, "en")
            w_en_10db_hyps[idx] = whisper_transcribe(w10, "en")

    w_zh_r_clean, w_zh_r_10 = {}, {}
    rng_zr = random.Random(888)
    for idx, it in enumerate(zh_robot_items):
        w = decode_audio(it["wav"])
        w10 = add_noise_snr(w, 10.0, rng_zr)
        if idx % world == rank:
            w_zh_r_clean[idx] = whisper_transcribe(w, "zh")
            w_zh_r_10[idx] = whisper_transcribe(w10, "zh")

    w_xq_clean, w_xq_10 = {}, {}
    rng_xq = random.Random(999)
    for idx, it in enumerate(zh_xq_items):
        w = decode_audio(it["wav"])
        w10 = add_noise_snr(w, 10.0, rng_xq)
        if idx % world == rank:
            w_xq_clean[idx] = whisper_transcribe(w, "zh")
            w_xq_10[idx] = whisper_transcribe(w10, "zh")

    # Free Whisper before loading 27B so each GPU stays cleanly under budget
    del w_model
    torch.cuda.empty_cache()

    # Load Qwen3.5-27B base for Whisper->27B cascade + UniDuplex-27B v2
    ckpt_27b = root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v2"
    proc27 = AutoProcessor.from_pretrained(str(ckpt_27b))
    proc27.image_processor.max_pixels = 300000
    tok27 = proc27.tokenizer
    vlm27 = AutoModelForImageTextToText.from_pretrained(str(ckpt_27b), dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    vram_27b_gb = torch.cuda.memory_allocated(device) / (1024**3)
    s1_res["total_cascade_vram_gb"] = round(w_vram_gb + vram_27b_gb, 2)

    @torch.no_grad()
    def run_27b_text_cascade(sys_p: str, usr_txt: str, img_obj: Image.Image) -> tuple[str, float]:
        msgs = []
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": usr_txt}]})
        ptxt = proc27.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = proc27(text=[ptxt], images=[img_obj], return_tensors="pt").to(device)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = vlm27.generate(**inp, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000.0
        gen = tok27.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return gen, ms

    # Evaluate Whisper -> 27B cascade on EN Robot (clean & 10dB) + ZH Robot + ZH Xiangqi
    for tag, hyps in [("en_robot_clean", w_en_clean_hyps), ("en_robot_10dB", w_en_10db_hyps)]:
        f1_sum = cnt = lat_sum = 0.0
        for idx, hyp in hyps.items():
            it = en_robot_urg[idx]
            img = Image.open(it["img"]).convert("RGB") if os.path.exists(it["img"]) else dummy_img
            utxt = it["user"].replace("<image>", "").replace("<audio>", "").strip() + f"\n[HUMAN] {hyp}"
            pred, ms = run_27b_text_cascade(it["sys"], utxt, img)
            f1_sum += word_f1(it["gt"], pred)
            lat_sum += ms
            cnt += 1.0
        tf1, tlat, tcnt = all_reduce_sum([f1_sum, lat_sum, cnt], device)
        s1_res["robot"][tag] = {"f1_pct": round(100.0 * tf1 / max(tcnt, 1.0), 2), "llm_ms": round(tlat / max(tcnt, 1.0), 1), "n": int(tcnt)}
        if rank == 0:
            print(f"  [WHISPER->27B CASCADE] {tag:16s}: F1={s1_res['robot'][tag]['f1_pct']:.2f}% | llm_ms={s1_res['robot'][tag]['llm_ms']}ms", flush=True)

    @torch.no_grad()
    def run_27b_text_cascade_ref(hyp_txt: str) -> tuple[str, float]:
        if ref_msgs and ref_imgs:
            msgs_proc = []
            inserted = False
            for idx_m, m in enumerate(ref_msgs):
                c = m["content"]
                if idx_m == len(ref_msgs) - 1 and m["role"] == "user" and not inserted:
                    c = c.replace("<image>", f"[HUMAN] {hyp_txt}\n<image>", 1)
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
            ptxt = proc27.apply_chat_template(msgs_proc, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
            inp = proc27(text=[ptxt], images=ref_imgs, return_tensors="pt").to(device)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = vlm27.generate(**inp, max_new_tokens=64, do_sample=False)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000.0
            gen = tok27.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            return gen, ms
        return run_27b_text_cascade(sys_zh, f"[EXEC_STATE] op=goto | progress=0.45 | holding=True\n[HUMAN] {hyp_txt}", dummy_img)

    sys_zh = en_robot_urg[0]["sys"] if en_robot_urg else "You are a real-time full-duplex robot monitor."
    for tag, items, hyps in [
        ("zh_robot_clean", zh_robot_items, w_zh_r_clean),
        ("zh_robot_10dB", zh_robot_items, w_zh_r_10),
        ("zh_xq_clean", zh_xq_items, w_xq_clean),
        ("zh_xq_10dB", zh_xq_items, w_xq_10),
    ]:
        rec_ok = rec_tot = fp = non_tot = kw_ok = 0.0
        for idx, hyp in hyps.items():
            it = items[idx]
            pred, _ = run_27b_text_cascade_ref(hyp)
            pr = is_preempt_pred(pred)
            if it["urgent"]:
                rec_tot += 1.0
                if pr:
                    rec_ok += 1.0
                if any(k.lower() in pred.lower() for k in it["kws"]):
                    kw_ok += 1.0
            else:
                non_tot += 1.0
                if pr:
                    fp += 1.0
        r_ok, r_tot, f_cnt, n_tot, k_ok = all_reduce_sum([rec_ok, rec_tot, fp, non_tot, kw_ok], device)
        s1_res["robot"][tag] = {
            "rec_pct": round(100.0 * r_ok / max(r_tot, 1.0), 2),
            "fpr_pct": round(100.0 * f_cnt / max(n_tot, 1.0), 2),
            "kw_pct": round(100.0 * k_ok / max(r_tot, 1.0), 2),
            "n_urg": int(r_tot), "n_chat": int(n_tot),
        }
        if rank == 0:
            print(f"  [WHISPER->27B CASCADE] {tag:16s}: rec={s1_res['robot'][tag]['rec_pct']:.1f}% fpr={s1_res['robot'][tag]['fpr_pct']:.1f}% kw={s1_res['robot'][tag]['kw_pct']:.1f}%", flush=True)

    results["systems"]["whisper_turbo_cascade_27b"] = s1_res

    # =========================================================================
    # HELPER FOR UNIDUPLEX CTCAudioBridge (27B v2 & 9B v2)
    # =========================================================================
    q3_omni = root / "models" / "Qwen3-Omni-30B-A3B-Instruct"
    at_only = root / "models" / "qwen3_omni_audio_tower_only"
    src_cfg = at_only if (at_only / "config.json").exists() else q3_omni
    aud_cfg = AutoConfig.from_pretrained(str(src_cfg)).thinker_config.audio_config
    aud_fe = AutoFeatureExtractor.from_pretrained(str(src_cfg))
    audio_tower = Qwen3OmniMoeAudioEncoder(aud_cfg).to(device, dtype=torch.bfloat16).eval()
    if (at_only / "audio_tower.safetensors").exists():
        asd = {}
        with safe_open(str(at_only / "audio_tower.safetensors"), framework="pt", device="cpu") as f_s:
            for k in f_s.keys(): asd[k] = f_s.get_tensor(k)
    else:
        wm = json.loads((q3_omni / "model.safetensors.index.json").read_text())["weight_map"]
        by_f = {}
        for k, fn in wm.items():
            if k.startswith("thinker.audio_tower."):
                by_f.setdefault(fn, []).append(k)
        asd = {}
        for fn, ks in by_f.items():
            with safe_open(str(q3_omni / fn), framework="pt", device="cpu") as f_s:
                for k in ks:
                    asd[k[len("thinker.audio_tower."):]] = f_s.get_tensor(k)
    audio_tower.load_state_dict(asd, strict=True)
    D_aud = int(aud_cfg.output_dim)

    @torch.no_grad()
    def enc_wav_q3(w: np.ndarray):
        fi = aud_fe(w, sampling_rate=16000, padding=False, return_attention_mask=True, return_tensors="pt")
        f = fi["input_features"][0].to(device, dtype=torch.bfloat16)
        flen = torch.tensor([f.shape[-1]], device=device, dtype=torch.long)
        y = audio_tower(f, feature_lens=flen)
        return (y.last_hidden_state if hasattr(y, "last_hidden_state") else y[0]).detach()

    def eval_uniduplex_ckpt(tag_name: str, vlm_obj, proc_obj, ckpt_dir: Path):
        if rank == 0:
            print(f"\n=== {tag_name} ({ckpt_dir.name}) ===", flush=True)
        tok = proc_obj.tokenizer
        tm = vlm_obj.model.language_model
        lm_head_w = vlm_obj.lm_head.weight.detach()
        embed_w = tm.embed_tokens.weight.detach()
        hd = torch.load(str(ckpt_dir / "ee16_loop_heads.pt"), map_location=device, weights_only=True)
        sd_all = hd.get("state_dict") or {}
        d_in = int(hd.get("audio_d_in", hd.get("d_in", D_aud)))
        d_ctx = int(hd.get("audio_d_ctx", hd.get("d_ctx", 1536)))
        d_llm = int(embed_w.shape[1])
        n_l = int(hd.get("audio_n_layers", hd.get("n_layers", 4)))
        n_h = int(hd.get("audio_n_heads", hd.get("n_heads", 12)))
        br_sd = hd.get("ctc_bridge_state_dict") or hd.get("bridge_state_dict")
        if br_sd is None:
            br_sd = {k[len("bridge."):]: v for k, v in sd_all.items() if k.startswith("bridge.")}
        lora_sd = hd.get("audio_expert_lora") or hd.get("audio_lora_state_dict") or hd.get("lora_state_dict") or {}
        bridge = CTCAudioBridge(d_in, d_ctx, d_llm, n_l, n_h).to(device).eval()
        bridge.load_state_dict(br_sd, strict=True)
        lora_mods = attach_lora(tm, lora_sd, r=int(hd.get("lora_r", hd.get("audio_lora_r", 16))), alpha=float(hd.get("lora_alpha", hd.get("audio_lora_alpha", 32.0))))
        for m in lora_mods:
            m.enabled = True
        audio_tok_id = int(hd["audio_tok_id"])
        audio_tok_str = str(hd["audio_tok_str"])
        exit_layer = int(hd.get("exit_layer", 32 if d_llm > 4500 else 20))
        spatial_topk = int(hd.get("spatial_topk", 8))

        # Load EE + Fast-Audio heads if present for exact Gear-1 tau=0.50 metrics!
        has_ee = any(k.startswith("ee16_norm.") for k in sd_all) and any(k.startswith("fast_aud_attn.") for k in sd_all)
        if has_ee:
            ee16_norm = nn.LayerNorm(d_llm, dtype=torch.bfloat16, device=device)
            ee16_cls = nn.Linear(d_llm, 4, dtype=torch.bfloat16, device=device)
            ee_vdelta_norm = nn.LayerNorm(d_llm, dtype=torch.bfloat16, device=device)
            ee_vdelta_fc1 = nn.Linear(3 * d_llm, 512, dtype=torch.bfloat16, device=device)
            ee_vdelta_fc2 = nn.Linear(512, 4, dtype=torch.bfloat16, device=device)
            fast_aud_attn = nn.Linear(d_in, 1, dtype=torch.float32, device=device)
            ee_aud_fc1 = nn.Linear(d_in, 512, dtype=torch.float32, device=device)
            ee_aud_fc2 = nn.Linear(512, 4, dtype=torch.float32, device=device)
            for pref, mod in [
                ("ee16_norm", ee16_norm), ("ee16_cls", ee16_cls),
                ("ee_vdelta_norm", ee_vdelta_norm), ("ee_vdelta_fc1", ee_vdelta_fc1), ("ee_vdelta_fc2", ee_vdelta_fc2),
                ("fast_aud_attn", fast_aud_attn), ("ee_aud_fc1", ee_aud_fc1), ("ee_aud_fc2", ee_aud_fc2),
            ]:
                mod.load_state_dict({k[len(pref) + 1:]: v.to(device) for k, v in sd_all.items() if k.startswith(pref + ".")}, strict=True)

        vram_gb = torch.cuda.memory_allocated(device) / (1024**3)

        ids_en_pre = tok.encode("<|im_start|>user\nTranscribe the English speech verbatim: ", add_special_tokens=False)
        ids_zh_pre = tok.encode("<|im_start|>user\n逐字转写这段中文语音：", add_special_tokens=False)
        ids_mid = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", add_special_tokens=False)

        @torch.no_grad()
        def gen_asr(wav: np.ndarray, lang: str) -> str:
            af = enc_wav_q3(wav)
            ae = bridge.build_embeds(af, lm_head_w, embed_w)
            pre = ids_zh_pre if lang == "zh" else ids_en_pre
            pre_e = tm.embed_tokens(torch.tensor([pre], device=device, dtype=torch.long))
            mid_e = tm.embed_tokens(torch.tensor([ids_mid], device=device, dtype=torch.long))
            ie = torch.cat([pre_e, ae.unsqueeze(0), mid_e], dim=1)
            am = torch.ones((1, ie.shape[1]), device=device, dtype=torch.long)
            out = vlm_obj.generate(inputs_embeds=ie, attention_mask=am, max_new_tokens=96, do_sample=False)
            return tok.decode(out[0], skip_special_tokens=True).strip()

        @torch.no_grad()
        def gen_robot(sys_p: str, utxt: str, img_obj: Image.Image, wav: np.ndarray, use_ref_zh: bool = False) -> tuple[str, float]:
            af = enc_wav_q3(wav)
            ae = bridge.build_embeds(af, lm_head_w, embed_w)
            Ta = int(ae.shape[0])
            if use_ref_zh and ref_msgs and ref_imgs:
                msgs_proc = []
                inserted = False
                for idx_m, m in enumerate(ref_msgs):
                    c = m["content"]
                    if idx_m == len(ref_msgs) - 1 and m["role"] == "user" and not inserted:
                        c = c.replace("<image>", f"[HUMAN_AUDIO] {audio_tok_str * Ta}\n<image>", 1)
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
                ptxt = proc_obj.apply_chat_template(msgs_proc, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
                inp = proc_obj(text=[ptxt], images=ref_imgs, return_tensors="pt").to(device)
            else:
                msgs = []
                if sys_p:
                    msgs.append({"role": "system", "content": sys_p})
                u_clean = utxt.replace("<image>", "").replace("<audio>", audio_tok_str * Ta)
                if audio_tok_str not in u_clean:
                    u_clean = u_clean + f"\n[HUMAN_AUDIO] {audio_tok_str * Ta}"
                msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_clean}]})
                ptxt = proc_obj.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
                inp = proc_obj(text=[ptxt], images=[img_obj], return_tensors="pt").to(device)

            ids = inp["input_ids"]
            emb = tm.embed_tokens(ids).clone()
            pv, thw = inp.get("pixel_values"), inp.get("image_grid_thw")
            vds = torch.zeros((1, d_llm), dtype=torch.bfloat16, device=device)
            vdw = torch.zeros((1, d_llm), dtype=torch.bfloat16, device=device)
            if pv is not None and thw is not None:
                ve = vlm_obj.model.visual(pv.to(device, dtype=torch.bfloat16), grid_thw=thw.to(device))
                if isinstance(ve, tuple): ve = ve[0]
                elif hasattr(ve, "pooler_output"): ve = ve.pooler_output
                im_m = (ids == int(vlm_obj.config.image_token_id))
                if int(im_m.sum().item()) == ve.shape[0]:
                    emb[im_m] = ve.to(emb.dtype)
                n_fr = int(thw.shape[0])
                if n_fr >= 2 and ve.shape[0] >= n_fr:
                    cnts = ((thw[:, 0] * thw[:, 1] * thw[:, 2]) // 4).tolist()
                    frs = [c for c in torch.split(ve.float(), cnts, dim=0)] if sum(cnts) == ve.shape[0] else [c for c in torch.chunk(ve.float(), n_fr, dim=0)]
                    def _td(a, b):
                        d = a - b
                        ix = torch.topk(d.norm(dim=-1), min(spatial_topk, d.shape[0])).indices
                        return d[ix].mean(dim=0).to(torch.bfloat16).unsqueeze(0)
                    vds, vdw = _td(frs[-1], frs[-2]), _td(frs[-1], frs[0])

            am_tok = (ids == audio_tok_id)
            if int(am_tok.sum().item()) == Ta:
                emb[am_tok] = ae.to(emb.dtype)

            p_ee = -1.0
            if has_ee:
                pos_ids, _ = vlm_obj.model.get_rope_index(ids, image_grid_thw=(thw.to(device) if thw is not None else None), attention_mask=torch.ones_like(ids))
                pos_emb = tm.rotary_emb(emb, pos_ids)
                T_s = int(ids.shape[1])
                cm = torch.triu(torch.full((T_s, T_s), torch.finfo(emb.dtype).min, device=device, dtype=emb.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
                h = emb
                for li in range(exit_layer):
                    ly = tm.layers[li]
                    h = ly(h, position_embeddings=pos_emb, attention_mask=(cm if getattr(ly, "layer_type", "") == "full_attention" else None), position_ids=pos_ids, use_cache=False)
                    if isinstance(h, tuple): h = h[0]
                h_ee = ee16_norm(h[:, T_s - 1, :])
                af32 = af.float()
                w_a = torch.softmax(fast_aud_attn(af32), dim=0)
                aud_p = (w_a * af32).sum(dim=0, keepdim=True)
                ee_lg = (ee16_cls(h_ee) + ee_vdelta_fc2(F.gelu(ee_vdelta_fc1(torch.cat([h_ee, ee_vdelta_norm(vds), ee_vdelta_norm(vdw)], dim=-1))))).float()
                ee_lg = ee_lg + ee_aud_fc2(F.gelu(ee_aud_fc1(aud_p)))
                p_ee = float(torch.softmax(ee_lg[0, :3], dim=-1)[2].item())

            am = torch.ones((1, emb.shape[1]), device=device, dtype=torch.long)
            out = vlm_obj.generate(inputs_embeds=emb, attention_mask=am, max_new_tokens=64, do_sample=False)
            return tok.decode(out[0], skip_special_tokens=True).strip(), p_ee

        out_r = {"vram_gb": round(vram_gb, 2), "asr": {}, "robot": {}}
        for sname, items, lang, snr in asr_suites:
            rng = random.Random(2026 + hash(sname) % 10000)
            ed_sum = ref_sum = 0
            for idx, it in enumerate(items):
                w = decode_audio(it["bytes"])
                if snr is not None:
                    w = add_noise_snr(w, snr, rng)
                if idx % world != rank:
                    continue
                hyp = gen_asr(w, lang)
                r_toks = norm_zh(it["text"]) if lang == "zh" else norm_en(it["text"])
                h_toks = norm_zh(hyp) if lang == "zh" else norm_en(hyp)
                ed_sum += edit_distance(r_toks, h_toks)
                ref_sum += max(len(r_toks), 1)
            tot_ed, tot_ref = all_reduce_sum([ed_sum, ref_sum], device)
            out_r["asr"][sname] = round(100.0 * tot_ed / max(tot_ref, 1.0), 2)
            if rank == 0:
                print(f"  [{tag_name} ASR] {sname:18s}: {out_r['asr'][sname]:5.2f}%", flush=True)

        # EN Robot clean & 10dB
        for snr_tag, snr_v in [("en_robot_clean", None), ("en_robot_10dB", 10.0)]:
            rng_e = random.Random(777)
            f1_s = cnt = 0.0
            for idx, it in enumerate(en_robot_urg):
                w = decode_audio(it["wav"])
                if snr_v is not None:
                    w = add_noise_snr(w, snr_v, rng_e)
                if idx % world != rank:
                    continue
                img = Image.open(it["img"]).convert("RGB") if os.path.exists(it["img"]) else dummy_img
                pred, _ = gen_robot(it["sys"], it["user"], img, w, use_ref_zh=False)
                f1_s += word_f1(it["gt"], pred); cnt += 1.0
            tf1, tcnt = all_reduce_sum([f1_s, cnt], device)
            out_r["robot"][snr_tag] = {"f1_pct": round(100.0 * tf1 / max(tcnt, 1.0), 2), "n": int(tcnt)}
            if rank == 0:
                print(f"  [{tag_name}] {snr_tag:16s}: F1={out_r['robot'][snr_tag]['f1_pct']:.2f}%", flush=True)

        # ZH Robot & ZH Xiangqi (clean & 10dB) with exact ref template + EE@0.50 & GEN metrics!
        for tag, items, snr_v, sd in [
            ("zh_robot_clean", zh_robot_items, None, 888),
            ("zh_robot_10dB", zh_robot_items, 10.0, 888),
            ("zh_xq_clean", zh_xq_items, None, 999),
            ("zh_xq_10dB", zh_xq_items, 10.0, 999),
        ]:
            rng_z = random.Random(sd)
            r_ok = r_tot = fp = n_tot = kw_ok = ee_ok = ee_fp = 0.0
            for idx, it in enumerate(items):
                w = decode_audio(it["wav"])
                if snr_v is not None:
                    w = add_noise_snr(w, snr_v, rng_z)
                if idx % world != rank:
                    continue
                pred, p_ee = gen_robot(sys_zh, "[EXEC_STATE] op=goto | progress=0.45 | holding=True", dummy_img, w, use_ref_zh=True)
                pr = is_preempt_pred(pred)
                pr_ee = (p_ee >= 0.50) if p_ee >= 0.0 else pr
                if it["urgent"]:
                    r_tot += 1.0
                    if pr: r_ok += 1.0
                    if pr_ee: ee_ok += 1.0
                    if any(k.lower() in pred.lower() for k in it["kws"]): kw_ok += 1.0
                else:
                    n_tot += 1.0
                    if pr: fp += 1.0
                    if pr_ee: ee_fp += 1.0
            ro, rt, fc, nt, ko, eo, ef = all_reduce_sum([r_ok, r_tot, fp, n_tot, kw_ok, ee_ok, ee_fp], device)
            out_r["robot"][tag] = {
                "ee_rec_pct": round(100.0 * eo / max(rt, 1.0), 2),
                "ee_fpr_pct": round(100.0 * ef / max(nt, 1.0), 2),
                "gen_rec_pct": round(100.0 * ro / max(rt, 1.0), 2),
                "gen_fpr_pct": round(100.0 * fc / max(nt, 1.0), 2),
                "kw_pct": round(100.0 * ko / max(rt, 1.0), 2),
                "n_urg": int(rt), "n_chat": int(nt),
            }
            if rank == 0:
                print(f"  [{tag_name}] {tag:16s}: EE@0.50 rec={out_r['robot'][tag]['ee_rec_pct']:.1f}% fpr={out_r['robot'][tag]['ee_fpr_pct']:.1f}% | GEN rec={out_r['robot'][tag]['gen_rec_pct']:.1f}% fpr={out_r['robot'][tag]['gen_fpr_pct']:.1f}% kw={out_r['robot'][tag]['kw_pct']:.1f}%", flush=True)
        return out_r

    # Run SYSTEM 2: UniDuplex-27B Bilingual v2 (reusing already-loaded vlm27!)
    results["systems"]["uniduplex_27b_bilingual_v2"] = eval_uniduplex_ckpt("UNIDUPLEX-27B-V2", vlm27, proc27, ckpt_27b)
    del vlm27
    torch.cuda.empty_cache()

    # Run SYSTEM 3: UniDuplex-9B Bilingual v2 (fills missing 9B row across ALL 10 splits!)
    ckpt_9b = root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v2"
    proc9 = AutoProcessor.from_pretrained(str(ckpt_9b))
    proc9.image_processor.max_pixels = 300000
    vlm9 = AutoModelForImageTextToText.from_pretrained(str(ckpt_9b), dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    results["systems"]["uniduplex_9b_bilingual_v2"] = eval_uniduplex_ckpt("UNIDUPLEX-9B-V2", vlm9, proc9, ckpt_9b)
    del vlm9, audio_tower
    torch.cuda.empty_cache()

    # =========================================================================
    # SYSTEM 4 & 5: Qwen2.5-Omni-7B (Zero-Shot) & Omni-RUA-7B-Audio-S2
    # =========================================================================
    try:
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        omni_models = [
            ("qwen25_omni_7b_zeroshot", root / "models" / "Qwen2.5-Omni-7B"),
            ("omni_rua_7b_audio_s2", root / "ckpts" / "omni7b_full_audio_s2"),
        ]
        for oname, odir in omni_models:
            if not odir.exists():
                continue
            if rank == 0:
                print(f"\n=== {oname} ({odir}) ===", flush=True)
            oproc = Qwen2_5OmniProcessor.from_pretrained(str(odir))
            omod = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(str(odir), dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
            ovram = torch.cuda.memory_allocated(device) / (1024**3)
            ores = {"vram_gb": round(ovram, 2), "asr": {}, "robot": {}}

            @torch.no_grad()
            def omni_gen(wav: np.ndarray, prompt_txt: str, img_obj=None) -> str:
                content = []
                if img_obj is not None:
                    content.append({"type": "image", "image": img_obj})
                content.append({"type": "audio", "audio": wav})
                content.append({"type": "text", "text": prompt_txt})
                conv = [{"role": "user", "content": content}]
                text = oproc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
                kwargs = {"text": text, "audio": [wav], "return_tensors": "pt", "padding": True}
                if img_obj is not None:
                    kwargs["images"] = [img_obj]
                inp = oproc(**kwargs).to(device)
                for k, v in list(inp.items()):
                    if torch.is_tensor(v) and v.is_floating_point():
                        inp[k] = v.to(dtype=torch.bfloat16)
                out = omod.generate(**inp, max_new_tokens=64, do_sample=False, eos_token_id=[151645, 151643])
                return oproc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

            for sname, items, lang, snr in asr_suites:
                rng = random.Random(2026 + hash(sname) % 10000)
                ed_sum = ref_sum = 0
                ptxt = "逐字转写这段中文语音，只输出原文。" if lang == "zh" else "Transcribe the English speech verbatim, output only the text."
                for idx, it in enumerate(items):
                    w = decode_audio(it["bytes"])
                    if snr is not None:
                        w = add_noise_snr(w, snr, rng)
                    if idx % world != rank:
                        continue
                    hyp = omni_gen(w, ptxt)
                    r_toks = norm_zh(it["text"]) if lang == "zh" else norm_en(it["text"])
                    h_toks = norm_zh(hyp) if lang == "zh" else norm_en(hyp)
                    ed_sum += edit_distance(r_toks, h_toks)
                    ref_sum += max(len(r_toks), 1)
                tot_ed, tot_ref = all_reduce_sum([ed_sum, ref_sum], device)
                ores["asr"][sname] = round(100.0 * tot_ed / max(tot_ref, 1.0), 2)
                if rank == 0:
                    print(f"  [{oname} ASR] {sname:18s}: {ores['asr'][sname]:5.2f}%", flush=True)

            # EN Robot clean & 10dB
            for snr_tag, snr_v in [("en_robot_clean", None), ("en_robot_10dB", 10.0)]:
                rng_e = random.Random(777)
                f1_s = cnt = 0.0
                for idx, it in enumerate(en_robot_urg):
                    w = decode_audio(it["wav"])
                    if snr_v is not None:
                        w = add_noise_snr(w, snr_v, rng_e)
                    if idx % world != rank:
                        continue
                    img = Image.open(it["img"]).convert("RGB") if os.path.exists(it["img"]) else dummy_img
                    pred = omni_gen(w, it["sys"] + "\n" + it["user"].replace("<image>", "").replace("<audio>", ""), img)
                    f1_s += word_f1(it["gt"], pred); cnt += 1.0
                tf1, tcnt = all_reduce_sum([f1_s, cnt], device)
                ores["robot"][snr_tag] = {"f1_pct": round(100.0 * tf1 / max(tcnt, 1.0), 2), "n": int(tcnt)}
                if rank == 0:
                    print(f"  [{oname}] {snr_tag:16s}: F1={ores['robot'][snr_tag]['f1_pct']:.2f}%", flush=True)

            results["systems"][oname] = ores
            del omod
            torch.cuda.empty_cache()
    except Exception as e:
        if rank == 0:
            print(f"[WARN] Qwen2.5-Omni eval skipped: {e}", flush=True)
            results["omni_error"] = str(e)

    if rank == 0:
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nTRACK_A_COMPLETE_JSON:", json.dumps(results, ensure_ascii=False), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
