"""Pure inference & evaluation helpers shared by OmniRUA / UniDuplex audit scripts.

Contains only read-only evaluation constants, deterministic audio decoding / SNR noise
synthesis, text metrics, and the frozen inference-only ``BilingualV3Model`` loader.
No training loops, optimizers, or loss definitions are included.
"""

from __future__ import annotations

import io
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

MODE_SILENT = 0
MODE_SPEAK = 1
MODE_PREEMPT = 2
MODE_ACTION = 3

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
    "做得不错，继续保持。",
    "今天天气真好啊。",
    "机械臂动作看起来很平稳。",
    "没事，你继续干当前的活就行。",
    "这个抓取角度挺标准的。",
    "不用停，按原计划继续。",
    "桌面整理得挺干净的。",
    "我就在旁边看着，你接着操作。",
    "速度刚刚好，不用调整。",
    "很好，继续完成这个步骤。",
]


def decode_audio(src: Any, target_sr: int = 16000) -> np.ndarray:
    """Decode WAV file path or raw bytes into mono 16 kHz float32 samples (clamped to [0.1 s, 15 s])."""
    if sf is None:
        raise ImportError("soundfile is required for decode_audio (`pip install soundfile`).")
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


def add_noise_snr_eval(wav: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    """Deterministic Track-A SNR evaluation noise mixer (white / motor / hum_white)."""
    sig_p = float(np.mean(wav.astype(np.float64) ** 2)) + 1e-8
    noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    kind = rng.choice(["white", "motor", "hum_white"])
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = rng_np.standard_normal(len(wav)).astype(np.float32)
    if kind == "motor":
        noise = np.convolve(noise, np.ones(7, dtype=np.float32) / 7.0, mode="same")
    elif kind == "hum_white":
        t = np.arange(len(wav), dtype=np.float32) / 16000.0
        noise = noise + 0.6 * np.sin(2.0 * np.pi * rng.choice([50.0, 60.0, 120.0]) * t).astype(np.float32)
    noise = noise * math.sqrt(noise_p / (float(np.mean(noise.astype(np.float64) ** 2)) + 1e-8))
    return np.clip(wav + noise, -1.0, 1.0).astype(np.float32)


def synth_noise_wav(rng: random.Random, dur_s: float = 1.0) -> np.ndarray:
    """Synthesize non-speech evaluation clips (white / hum / motor / silent)."""
    n = max(3200, int(16000 * dur_s))
    amp = rng.uniform(0.0005, 0.035)
    kind = rng.choice(["white", "hum", "motor", "silent"])
    if kind == "silent":
        return np.zeros(n, dtype=np.float32)
    if kind == "hum":
        t = np.arange(n, dtype=np.float32) / 16000.0
        return (
            amp * np.sin(2.0 * np.pi * rng.choice([50.0, 60.0, 120.0]) * t)
            + 0.35 * amp * np.random.randn(n)
        ).astype(np.float32)
    if kind == "motor":
        raw = np.random.randn(n).astype(np.float32)
        kernel = np.ones(7, dtype=np.float32) / 7.0
        return (amp * np.convolve(raw, kernel, mode="same")).astype(np.float32)
    return (amp * np.random.randn(n)).astype(np.float32)


def word_f1(gt: str, pred: str) -> float:
    """Content-word F1 between reference and predicted preempt responses."""

    def _cw(text: str) -> set[str]:
        cleaned = re.sub(r"</?[a-z_]+>|\[[A-Z_:]+\]", " ", text.lower())
        return {w for w in re.findall(r"[a-z]+", cleaned) if len(w) >= 3 and w not in STOPWORDS}

    g, p = _cw(gt), _cw(pred)
    if not g:
        return 1.0
    if not p:
        return 0.0
    inter = len(g & p)
    return (2.0 * inter / (len(g) + len(p))) if inter > 0 else 0.0


def is_preempt_pred(txt: str) -> bool:
    """Detect whether a model response expresses preemption / halt."""
    upper = txt.upper()
    return (
        ("[PREEMPT" in upper)
        or ("</DELEGATION>" in upper)
        or ("STOPPING NOW" in upper)
        or ("立刻急停" in txt)
        or ("停止" in txt and "继续" not in txt)
    )


class _EvalCTCAudioBridge(nn.Module):
    """Inference-only CTCAudioBridge matching released v3b checkpoint state_dict."""

    def __init__(
        self,
        d_in: int = 2048,
        d_ctx: int = 1536,
        d_llm: int = 5120,
        n_layers: int = 4,
        n_heads: int = 12,
    ) -> None:
        super().__init__()
        self.d_in, self.d_ctx, self.d_llm = d_in, d_ctx, d_llm
        self.in_norm = nn.LayerNorm(d_in, dtype=torch.float32)
        self.in_proj = nn.Linear(d_in, d_ctx, dtype=torch.float32)
        self.up_conv = nn.ConvTranspose1d(d_ctx, d_ctx, kernel_size=4, stride=2, padding=1, dtype=torch.float32)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_ctx,
            nhead=n_heads,
            dim_feedforward=d_ctx * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            dtype=torch.float32,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_ctx, dtype=torch.float32)
        self.ctc_proj = nn.Linear(d_ctx, d_llm, dtype=torch.float32)
        self.blank_head = nn.Linear(d_ctx, 1, dtype=torch.float32)
        self.acoust_fc1 = nn.Linear(d_ctx, d_ctx, dtype=torch.float32)
        self.acoust_fc2 = nn.Linear(d_ctx, d_llm, dtype=torch.float32)
        self.lex_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32), requires_grad=False)

    @torch.no_grad()
    def build_llm_audio_embeds(
        self,
        af: torch.Tensor,
        lm_head_w: torch.Tensor,
        embed_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.gelu(self.in_proj(self.in_norm(af.float())))
        h = F.gelu(self.up_conv(h.transpose(0, 1).unsqueeze(0))).transpose(1, 2)
        h = self.out_norm(self.encoder(h)).squeeze(0)

        proj = self.ctc_proj(h).to(lm_head_w.dtype)
        ctc_logits = torch.cat([F.linear(proj, lm_head_w).float(), self.blank_head(h).float()], dim=-1)
        vocab_size = lm_head_w.shape[0]
        probs = F.softmax(ctc_logits, dim=-1)
        lex_emb = torch.matmul(probs[:, :vocab_size].to(embed_w.dtype), embed_w).float() * self.lex_scale
        frame_emb = lex_emb + self.acoust_fc2(F.gelu(self.acoust_fc1(h)))
        pred_ids = ctc_logits.argmax(dim=-1)
        keep: list[int] = []
        prev = -1
        for ti in range(pred_ids.shape[0]):
            pid = int(pred_ids[ti].item())
            if pid != vocab_size and pid != prev:
                keep.append(ti)
            prev = pid
        if len(keep) >= 2:
            out_emb = frame_emb[torch.tensor(keep, device=frame_emb.device, dtype=torch.long)]
        else:
            step = max(1, frame_emb.shape[0] // 4)
            out_emb = frame_emb[::step][:8]
        return out_emb.to(torch.bfloat16), ctc_logits, pred_ids


class _EvalAudioLoRALinear(nn.Module):
    """Frozen token-gated AudioExpertLoRA wrapper for inference-only evaluation."""

    def __init__(self, base: nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> None:
        super().__init__()
        self.base = base
        self.scaling = float(scaling)
        self.enabled = True
        self.register_buffer("lora_A", lora_a.to(device=base.weight.device, dtype=torch.float32))
        self.register_buffer("lora_B", lora_b.to(device=base.weight.device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling).to(x.dtype)


def _attach_eval_audio_lora(
    text_model: nn.Module,
    lora_sd: dict[str, torch.Tensor],
    lora_r: int,
    lora_alpha: float,
) -> list[_EvalAudioLoRALinear]:
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
    mods: list[_EvalAudioLoRALinear] = []
    scaling = float(lora_alpha) / float(max(lora_r, 1))
    for li, layer in enumerate(text_model.layers):
        for attr in ("self_attn", "linear_attn"):
            sub = getattr(layer, attr, None)
            if sub is None:
                continue
            for tgt in targets:
                mod = getattr(sub, tgt, None)
                k_a = f"layers.{li}.{attr}.{tgt}.lora_A"
                k_b = f"layers.{li}.{attr}.{tgt}.lora_B"
                if isinstance(mod, nn.Linear) and k_a in lora_sd and k_b in lora_sd:
                    wrapped = _EvalAudioLoRALinear(mod, lora_sd[k_a], lora_sd[k_b], scaling=scaling)
                    setattr(sub, tgt, wrapped)
                    mods.append(wrapped)
    return mods


class BilingualV3Model(nn.Module):
    """Inference-only loader for released OmniRUA / UniDuplex v3b checkpoints used by audit scripts."""

    def __init__(
        self,
        ckpt_dir: str,
        at_dir: str,
        device: torch.device,
        new_lora_r: int = 32,
        new_lora_alpha: float = 64.0,
    ) -> None:
        super().__init__()
        from safetensors import safe_open
        from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForImageTextToText, AutoProcessor
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        self.device = device
        self.proc = AutoProcessor.from_pretrained(ckpt_dir)
        self.proc.image_processor.max_pixels = 300000
        self.tok = self.proc.tokenizer

        self.vlm = AutoModelForImageTextToText.from_pretrained(
            ckpt_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device).eval()
        for p in self.vlm.parameters():
            p.requires_grad_(False)
        self.lm_head_w = self.vlm.lm_head.weight.detach()
        self.embed_w = self.vlm.model.language_model.embed_tokens.weight.detach()
        self.V = int(self.lm_head_w.shape[0])

        meta = torch.load(Path(ckpt_dir) / "ee16_loop_heads.pt", map_location=device, weights_only=True)
        sd = meta["state_dict"]
        self.exit_layer = int(meta["exit_layer"])
        self.spatial_topk = int(meta.get("spatial_topk", 8))
        self.audio_tok_str = str(meta["audio_tok_str"])
        self.audio_tok_id = int(meta["audio_tok_id"])

        ckpt_r = int(meta.get("lora_r", new_lora_r))
        ckpt_alpha = float(meta.get("lora_alpha", new_lora_alpha))
        self.audio_lora_mods = _attach_eval_audio_lora(
            self.vlm.model.language_model,
            meta["audio_expert_lora"],
            lora_r=ckpt_r,
            lora_alpha=ckpt_alpha,
        )

        # Load frozen 648M Qwen3-Omni audio encoder
        at_p = Path(at_dir)
        self.aud_cfg = AutoConfig.from_pretrained(str(at_p)).thinker_config.audio_config
        self.aud_fe = AutoFeatureExtractor.from_pretrained(str(at_p))
        self.audio_tower = Qwen3OmniMoeAudioEncoder(self.aud_cfg).to(device, dtype=torch.bfloat16).eval()
        asd: dict[str, torch.Tensor] = {}
        if (at_p / "audio_tower.safetensors").exists():
            with safe_open(str(at_p / "audio_tower.safetensors"), framework="pt", device="cpu") as sf_o:
                for k in sf_o.keys():
                    asd[k] = sf_o.get_tensor(k)
        else:
            wm = json.loads((at_p / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            by_f: dict[str, list[str]] = {}
            for k, fn in wm.items():
                if k.startswith("thinker.audio_tower."):
                    by_f.setdefault(fn, []).append(k)
            for fn, ks in by_f.items():
                with safe_open(str(at_p / fn), framework="pt", device="cpu") as sf_o:
                    for k in ks:
                        asd[k[len("thinker.audio_tower.") :]] = sf_o.get_tensor(k)
        self.audio_tower.load_state_dict(asd, strict=True)
        for p in self.audio_tower.parameters():
            p.requires_grad_(False)

        hidden_size = int(self.vlm.config.text_config.hidden_size)
        d_aud = int(self.aud_cfg.output_dim)

        self.ee16_norm = nn.LayerNorm(hidden_size, dtype=torch.bfloat16, device=device)
        self.ee16_cls = nn.Linear(hidden_size, 4, dtype=torch.bfloat16, device=device)
        self.ee_vdelta_norm = nn.LayerNorm(hidden_size, dtype=torch.bfloat16, device=device)
        self.ee_vdelta_fc1 = nn.Linear(3 * hidden_size, 512, dtype=torch.bfloat16, device=device)
        self.ee_vdelta_fc2 = nn.Linear(512, 4, dtype=torch.bfloat16, device=device)
        self.bridge = _EvalCTCAudioBridge(d_aud, 1536, hidden_size, 4, 12).to(device)
        self.fast_aud_attn = nn.Linear(d_aud, 1, dtype=torch.float32, device=device)
        self.fast_aud_mlp = nn.Sequential(
            nn.LayerNorm(d_aud, dtype=torch.float32, device=device),
            nn.Linear(d_aud, 512, dtype=torch.float32, device=device),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(512, 3, dtype=torch.float32, device=device),
        )
        self.ee_aud_fc1 = nn.Linear(d_aud, 512, dtype=torch.float32, device=device)
        self.ee_aud_fc2 = nn.Linear(512, 4, dtype=torch.float32, device=device)

        for pref, mod in [
            ("ee16_norm", self.ee16_norm),
            ("ee16_cls", self.ee16_cls),
            ("ee_vdelta_norm", self.ee_vdelta_norm),
            ("ee_vdelta_fc1", self.ee_vdelta_fc1),
            ("ee_vdelta_fc2", self.ee_vdelta_fc2),
            ("bridge", self.bridge),
            ("fast_aud_attn", self.fast_aud_attn),
            ("fast_aud_mlp", self.fast_aud_mlp),
            ("ee_aud_fc1", self.ee_aud_fc1),
            ("ee_aud_fc2", self.ee_aud_fc2),
        ]:
            mod.load_state_dict(
                {k[len(pref) + 1 :]: v.to(device) for k, v in sd.items() if k.startswith(pref + ".")},
                strict=True,
            )
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    def set_audio_lora_enabled(self, flag: bool) -> None:
        for mod in self.audio_lora_mods:
            mod.enabled = flag

    @torch.no_grad()
    def encode_audio_frozen(self, wav_np: np.ndarray) -> torch.Tensor:
        if len(wav_np) < 1600:
            wav_np = np.pad(wav_np, (0, 1600 - len(wav_np)))
        fi = self.aud_fe(wav_np, sampling_rate=16000, padding=False, return_attention_mask=True, return_tensors="pt")
        feat = fi["input_features"][0].to(self.device, dtype=torch.bfloat16)
        flen = torch.tensor([feat.shape[-1]], device=self.device, dtype=torch.long)
        out = self.audio_tower(feat, feature_lens=flen)
        return (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).detach()

    @torch.no_grad()
    def fast_audio_bargein_logits(self, aud_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        af32 = aud_feats.float()
        weights = torch.softmax(self.fast_aud_attn(af32), dim=0)
        pooled = (weights * af32).sum(dim=0, keepdim=True)
        return self.fast_aud_mlp(pooled), pooled
