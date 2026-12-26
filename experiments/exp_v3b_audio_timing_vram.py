#!/usr/bin/env python3
"""
Ultra-Fast (~2 min) Unified v3b Audio-Specific & r=32 Memory/Latency Verification
=================================================================================
Runs 9B v3b (rank 0 -> cuda:0) and 27B v3b (rank 1 -> cuda:1) in parallel via
`torchrun --nproc_per_node=2`:
  1. Exact v3b 0.5s Audio Wakeup Filter Latency (20 warmup + 100 timed trials):
     GPU-only ms (AudioTower + Fast-Audio Gate) & E2E ms (CPU mel + H2D + GPU) + Tower+CTCAudioBridge GPU ms.
  2. Exact v3b Peak VRAM (BF16 measured & W4-NF4 g64 analytical packed), explicitly accounting
     for r=32 AudioExpertLoRA + CTCAudioBridge + AudioTower + Fast-Exit heads, plus ZERO-REG-PROOF.
  3. Exact v3b Audio-Active (m=1, r=32 LoRA ON) vs. Audio-Inactive (m=0, base/OFF)
     Fast Exit latency (ms & Hz at L20 / L32) and Deep Pass latency (ms/tok),
     reported for both FP32-LoRA (checkpoint native) and BF16-LoRA (inference-cast)!
Saves directly to $ROOT/evals/v3b_audio_timing_vram.json.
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

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForImageTextToText, AutoProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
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


def attach_lora(tm, lora_sd, r: int = 32, alpha: float = 64.0):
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


def load_audio_tower(at_dir: Path, device: torch.device):
    aud_cfg = AutoConfig.from_pretrained(str(at_dir)).thinker_config.audio_config
    aud_fe = AutoFeatureExtractor.from_pretrained(str(at_dir))
    audio_tower = Qwen3OmniMoeAudioEncoder(aud_cfg).to(device, dtype=torch.bfloat16).eval()
    st_file = at_dir / "audio_tower.safetensors"
    if st_file.exists():
        asd = {}
        with safe_open(str(st_file), framework="pt", device="cpu") as f_s:
            for k in f_s.keys():
                asd[k] = f_s.get_tensor(k)
    else:
        wm = json.loads((at_dir / "model.safetensors.index.json").read_text())["weight_map"]
        by_f = {}
        for k, fn in wm.items():
            if k.startswith("thinker.audio_tower."):
                by_f.setdefault(fn, []).append(k)
        asd = {}
        for fn, ks in by_f.items():
            with safe_open(str(at_dir / fn), framework="pt", device="cpu") as f_s:
                for k in ks:
                    asd[k[len("thinker.audio_tower."):]] = f_s.get_tensor(k)
    audio_tower.load_state_dict(asd, strict=True)
    return audio_tower, aud_fe, int(aud_cfg.output_dim)


def detach_lora(tm) -> int:
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
    n = 0
    for layer in tm.layers:
        for attr in ("self_attn", "linear_attn"):
            sub = getattr(layer, attr, None)
            if sub is None:
                continue
            for t in targets:
                mod = getattr(sub, t, None)
                if isinstance(mod, AudioExpertLoRALinear):
                    setattr(sub, t, mod.base)
                    n += 1
    return n


class AudioExpertLoRALinearBF16(nn.Module):
    """Inference-deployed BF16 AudioExpertLoRA (no FP32 upcast overhead)."""
    def __init__(self, base: nn.Linear, lora_A: torch.Tensor, lora_B: torch.Tensor, scaling: float):
        super().__init__()
        self.base = base
        self.scaling = float(scaling)
        self.enabled = True
        self.register_buffer("lora_A", lora_A.detach().to(device=base.weight.device, dtype=torch.bfloat16))
        self.register_buffer("lora_B", (lora_B.detach() * self.scaling).to(device=base.weight.device, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + F.linear(F.linear(x, self.lora_A), self.lora_B)


def attach_lora_bf16(tm, lora_sd, r: int, alpha: float):
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
    scaling = float(alpha) / float(r)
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
                    w = AudioExpertLoRALinearBF16(mod, lora_sd[kA], lora_sd[kB], scaling)
                    setattr(sub, t, w)
                    mods.append(w)
    return mods


@torch.no_grad()
def bench_fast_exit_and_deep_pass(model, exit_layer: int, device: torch.device, n_warm: int = 10, n_trials: int = 50) -> dict:
    tm = model.model.language_model
    dummy_ids = torch.randint(100, 1000, (1, 128), device=device)

    # 1. Deep Pass single-token decode latency (ms/tok)
    for _ in range(n_warm):
        pkv_w = model(input_ids=dummy_ids, use_cache=True).past_key_values
        _ = model(input_ids=torch.tensor([[500]], device=device), past_key_values=pkv_w, use_cache=True)
        del pkv_w
    torch.cuda.synchronize()

    pkv = model(input_ids=dummy_ids, use_cache=True).past_key_values
    nxt = torch.tensor([[500]], device=device)
    ts_g2 = []
    for _ in range(n_trials):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        torch.cuda.synchronize(); ts_g2.append((time.perf_counter() - t0) * 1000.0)
        pkv = o.past_key_values
    del pkv

    # 2. Fast Exit (L_exit layers on 128-token frame)
    emb = tm.embed_tokens(dummy_ids)
    pos_ids = torch.arange(128, device=device).unsqueeze(0).expand(3, 1, -1)
    pos_emb = tm.rotary_emb(emb, pos_ids)
    cm = torch.triu(
        torch.full((128, 128), torch.finfo(emb.dtype).min, device=device, dtype=emb.dtype), diagonal=1
    ).unsqueeze(0).unsqueeze(0)

    def _g1_once():
        h = emb
        for li in range(exit_layer):
            ly = tm.layers[li]
            h = ly(
                h, position_embeddings=pos_emb,
                attention_mask=(cm if getattr(ly, "layer_type", "") == "full_attention" else None),
                position_ids=pos_ids, use_cache=False,
            )
            if isinstance(h, tuple):
                h = h[0]
        return h

    for _ in range(n_warm):
        _ = _g1_once()
    torch.cuda.synchronize()

    ts_g1 = []
    for _ in range(n_trials):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _ = _g1_once()
        torch.cuda.synchronize(); ts_g1.append((time.perf_counter() - t0) * 1000.0)

    ts_g1.sort(); ts_g2.sort()
    g1_med = ts_g1[len(ts_g1) // 2]
    g1_mean = sum(ts_g1) / len(ts_g1)
    g2_med = ts_g2[len(ts_g2) // 2]
    g2_mean = sum(ts_g2) / len(ts_g2)
    return {
        "fast_exit_ms_median": round(g1_med, 2),
        "fast_exit_ms_mean": round(g1_mean, 2),
        "fast_exit_hz_median": round(1000.0 / max(g1_med, 1e-6), 2),
        "deep_pass_ms_tok_median": round(g2_med, 2),
        "deep_pass_ms_tok_mean": round(g2_mean, 2),
    }


@torch.no_grad()
def run_one_model(size_tag: str, ckpt_dir: Path, at_dir: Path, device: torch.device) -> dict:
    exit_layer = 20 if size_tag == "9b" else 32
    label = f"uniduplex_{size_tag}_bilingual_v3b"
    print(f"[{label}] Loading on {device} from {ckpt_dir} ...", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForImageTextToText.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    torch.cuda.synchronize()
    vlm_bf16_bytes = torch.cuda.memory_allocated(device)

    # Analytical W4-NF4 group-64 packed VLM backbone VRAM (exact Pack 4 formula)
    tm = model.model.language_model
    quant_params = 0
    for _, mod in tm.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.numel() >= 4096 and (mod.weight.numel() % 64 == 0):
            quant_params += mod.weight.numel()
    vlm_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    vlm_other_bytes = vlm_param_bytes - quant_params * 2
    vlm_nf4_g64_bytes = int(quant_params * 0.515 + vlm_other_bytes)

    # Baseline m=0 timing (unwrapped base weights)
    timing_m0_base = bench_fast_exit_and_deep_pass(model, exit_layer, device, n_warm=10, n_trials=50)

    # Load AudioTower + CTCAudioBridge + Fast-Exit/Fast-Audio heads + AudioExpertLoRA(r=32)
    m_before_at = torch.cuda.memory_allocated(device)
    audio_tower, aud_fe, d_aud = load_audio_tower(at_dir, device)
    torch.cuda.synchronize()
    at_bytes = torch.cuda.memory_allocated(device) - m_before_at

    hd = torch.load(str(ckpt_dir / "ee16_loop_heads.pt"), map_location=device, weights_only=True)
    sd_all = hd.get("state_dict") or {}
    d_llm = int(tm.embed_tokens.weight.shape[1])
    d_in = int(hd.get("audio_d_in", hd.get("d_in", d_aud)))
    d_ctx = int(hd.get("audio_d_ctx", hd.get("d_ctx", 1536)))
    n_l = int(hd.get("audio_n_layers", hd.get("n_layers", 4)))
    n_h = int(hd.get("audio_n_heads", hd.get("n_heads", 12)))
    lora_r = int(hd.get("lora_r", hd.get("audio_lora_r", 32)))
    lora_alpha = float(hd.get("lora_alpha", hd.get("audio_lora_alpha", 64.0)))

    br_sd = hd.get("ctc_bridge_state_dict") or hd.get("bridge_state_dict")
    if br_sd is None:
        br_sd = {k[len("bridge."):]: v for k, v in sd_all.items() if k.startswith("bridge.")}
    bridge = CTCAudioBridge(d_in, d_ctx, d_llm, n_l, n_h).to(device).eval()
    bridge.load_state_dict(br_sd, strict=True)
    bridge_params = sum(p.numel() for p in bridge.parameters())
    bridge_fp32_bytes = bridge_params * 4
    bridge_bf16_bytes = bridge_params * 2

    ee_mods = {
        "ee16_norm": nn.LayerNorm(d_llm, dtype=torch.bfloat16, device=device),
        "ee16_cls": nn.Linear(d_llm, 4, dtype=torch.bfloat16, device=device),
        "ee_vdelta_norm": nn.LayerNorm(d_llm, dtype=torch.bfloat16, device=device),
        "ee_vdelta_fc1": nn.Linear(3 * d_llm, 512, dtype=torch.bfloat16, device=device),
        "ee_vdelta_fc2": nn.Linear(512, 4, dtype=torch.bfloat16, device=device),
        "fast_aud_attn": nn.Linear(d_in, 1, dtype=torch.float32, device=device),
        "ee_aud_fc1": nn.Linear(d_in, 512, dtype=torch.float32, device=device),
        "ee_aud_fc2": nn.Linear(512, 4, dtype=torch.float32, device=device),
    }
    for pref, mod in ee_mods.items():
        mod.load_state_dict({k[len(pref) + 1:]: v.to(device) for k, v in sd_all.items() if k.startswith(pref + ".")}, strict=True)
        mod.eval()
    ee_bytes = sum(p.numel() * p.element_size() for m in ee_mods.values() for p in m.parameters())

    # Exact ZERO-REG-PROOF on AudioExpertLoRA(r=32)
    test_ids = torch.tensor([[151644, 872, 198, 9707, 151645, 198]], device=device, dtype=torch.long)
    logits_base = model(input_ids=test_ids, use_cache=False).logits.float()

    lora_sd = hd.get("audio_expert_lora") or hd.get("audio_lora_state_dict") or hd.get("lora_state_dict") or {}
    lora_mods_fp32 = attach_lora(tm, lora_sd, r=lora_r, alpha=lora_alpha)
    lora_params = sum(m.lora_A.numel() + m.lora_B.numel() for m in lora_mods_fp32)
    lora_fp32_bytes = lora_params * 4
    lora_bf16_bytes = lora_params * 2

    for m in lora_mods_fp32:
        m.enabled = False
    logits_off = model(input_ids=test_ids, use_cache=False).logits.float()
    zero_reg_diff = float((logits_base - logits_off).abs().max().item())

    # Full unified BF16 VRAM (with all components resident simultaneously)
    torch.cuda.synchronize()
    full_unified_bf16_alloc_bytes = torch.cuda.memory_allocated(device)

    # 1. Exact 0.5s Audio Wakeup Filter Latency (20 warmup + 100 timed trials)
    t_arr = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    wav_05s = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr) + 0.10 * np.sin(2.0 * np.pi * 880.0 * t_arr)).astype(np.float32)
    fi_pre = aud_fe(wav_05s, sampling_rate=16000, padding=False, return_attention_mask=True, return_tensors="pt")
    f_gpu = fi_pre["input_features"][0].to(device, dtype=torch.bfloat16)
    flen_gpu = torch.tensor([f_gpu.shape[-1]], device=device, dtype=torch.long)
    fast_aud_attn = ee_mods["fast_aud_attn"]
    ee_aud_fc1 = ee_mods["ee_aud_fc1"]
    ee_aud_fc2 = ee_mods["ee_aud_fc2"]
    lm_head_w = model.lm_head.weight.detach()
    embed_w = tm.embed_tokens.weight.detach()

    def _gpu_gate(f_t, fl_t):
        y = audio_tower(f_t, feature_lens=fl_t)
        af = y.last_hidden_state if hasattr(y, "last_hidden_state") else y[0]
        af32 = af.float()
        w_a = F.softmax(fast_aud_attn(af32), dim=0)
        aud_p = (w_a * af32).sum(dim=0, keepdim=True)
        return ee_aud_fc2(F.gelu(ee_aud_fc1(aud_p)))

    def _e2e_gate():
        fi = aud_fe(wav_05s, sampling_rate=16000, padding=False, return_attention_mask=True, return_tensors="pt")
        f_t = fi["input_features"][0].to(device, dtype=torch.bfloat16)
        fl_t = torch.tensor([f_t.shape[-1]], device=device, dtype=torch.long)
        return _gpu_gate(f_t, fl_t)

    for _ in range(20):
        _ = _e2e_gate()
        _ = _gpu_gate(f_gpu, flen_gpu)
    torch.cuda.synchronize()

    ts_gpu, ts_e2e = [], []
    for _ in range(100):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _ = _gpu_gate(f_gpu, flen_gpu)
        torch.cuda.synchronize(); ts_gpu.append((time.perf_counter() - t0) * 1000.0)
    for _ in range(100):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _ = _e2e_gate()
        torch.cuda.synchronize(); ts_e2e.append((time.perf_counter() - t0) * 1000.0)

    # Also measure AudioTower + CTCAudioBridge GPU latency (for escalation path)
    for _ in range(10):
        y = audio_tower(f_gpu, feature_lens=flen_gpu)
        af = y.last_hidden_state if hasattr(y, "last_hidden_state") else y[0]
        _ = bridge.build_embeds(af, lm_head_w, embed_w)
    ts_br = []
    for _ in range(50):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        y = audio_tower(f_gpu, feature_lens=flen_gpu)
        af = y.last_hidden_state if hasattr(y, "last_hidden_state") else y[0]
        _ = bridge.build_embeds(af, lm_head_w, embed_w)
        torch.cuda.synchronize(); ts_br.append((time.perf_counter() - t0) * 1000.0)

    ts_gpu.sort(); ts_e2e.sort(); ts_br.sort()

    # 3. Audio-Active (m=1, r=32 LoRA ON) timing: (a) native FP32-LoRA, (b) deployed BF16-LoRA
    torch.cuda.reset_peak_memory_stats(device)
    for m in lora_mods_fp32:
        m.enabled = True
    timing_m1_fp32 = bench_fast_exit_and_deep_pass(model, exit_layer, device, n_warm=10, n_trials=50)
    peak_bf16_m1_bytes = torch.cuda.max_memory_allocated(device)

    # Swap to deployed BF16 LoRA (standard inference cast, no FP32 upcast)
    detach_lora(tm)
    del lora_mods_fp32
    torch.cuda.empty_cache()
    lora_mods_bf16 = attach_lora_bf16(tm, lora_sd, r=lora_r, alpha=lora_alpha)
    for m in lora_mods_bf16:
        m.enabled = True
    timing_m1_bf16 = bench_fast_exit_and_deep_pass(model, exit_layer, device, n_warm=10, n_trials=50)

    GB = 1024.0 ** 3
    MB = 1024.0 ** 2
    # Exact analytical unified VRAM totals (both FP32-adapter and BF16-inference-deployed)
    at_param_bytes = sum(p.numel() * p.element_size() for p in audio_tower.parameters())
    unified_bf16_analytical_fp32_aux = vlm_param_bytes + at_param_bytes + bridge_fp32_bytes + lora_fp32_bytes + ee_bytes
    unified_bf16_analytical_bf16_aux = vlm_param_bytes + at_param_bytes + bridge_bf16_bytes + lora_bf16_bytes + ee_bytes
    unified_nf4_g64_fp32_aux = vlm_nf4_g64_bytes + at_param_bytes + bridge_fp32_bytes + lora_fp32_bytes + ee_bytes
    unified_nf4_g64_bf16_aux = vlm_nf4_g64_bytes + at_param_bytes + bridge_bf16_bytes + lora_bf16_bytes + ee_bytes

    res = {
        "tag": label,
        "ckpt": ckpt_dir.name,
        "exit_layer": exit_layer,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_num_modules": len(lora_mods_bf16),
        "lora_params_m": round(lora_params / 1e6, 2),
        "bridge_params_m": round(bridge_params / 1e6, 2),
        "zero_reg_max_abs_diff": round(zero_reg_diff, 8),
        "audio_gate_0_5s_latency": {
            "warmup_trials": 20,
            "timed_trials": 100,
            "gpu_ms_median": round(ts_gpu[50], 2),
            "gpu_ms_mean": round(sum(ts_gpu) / len(ts_gpu), 2),
            "gpu_ms_p95": round(ts_gpu[95], 2),
            "e2e_ms_median": round(ts_e2e[50], 2),
            "e2e_ms_mean": round(sum(ts_e2e) / len(ts_e2e), 2),
            "e2e_ms_p95": round(ts_e2e[95], 2),
            "tower_plus_ctc_bridge_gpu_ms_median": round(ts_br[25], 2),
            "tower_plus_ctc_bridge_gpu_ms_mean": round(sum(ts_br) / len(ts_br), 2),
        },
        "vram_breakdown": {
            "vlm_bf16_measured_gb": round(vlm_bf16_bytes / GB, 2),
            "audio_tower_bf16_gb": round(at_param_bytes / GB, 2),
            "ctc_bridge_fp32_mb": round(bridge_fp32_bytes / MB, 1),
            "ctc_bridge_bf16_mb": round(bridge_bf16_bytes / MB, 1),
            "lora_r32_fp32_mb": round(lora_fp32_bytes / MB, 1),
            "lora_r32_bf16_mb": round(lora_bf16_bytes / MB, 1),
            "ee_and_fast_aud_heads_mb": round(ee_bytes / MB, 1),
            "full_unified_bf16_measured_alloc_gb": round(full_unified_bf16_alloc_bytes / GB, 2),
            "full_unified_bf16_measured_peak_gb": round(peak_bf16_m1_bytes / GB, 2),
            "full_unified_bf16_analytical_fp32_aux_gb": round(unified_bf16_analytical_fp32_aux / GB, 2),
            "full_unified_bf16_analytical_bf16_aux_gb": round(unified_bf16_analytical_bf16_aux / GB, 2),
            "vlm_w4_nf4_g64_packed_gb": round(vlm_nf4_g64_bytes / GB, 2),
            "full_unified_w4_nf4_g64_fp32_aux_gb": round(unified_nf4_g64_fp32_aux / GB, 2),
            "full_unified_w4_nf4_g64_bf16_aux_gb": round(unified_nf4_g64_bf16_aux / GB, 2),
        },
        "inference_latency_m0_vs_m1_r32": {
            "m0_base_audio_off": timing_m0_base,
            "m1_audio_on_r32_fp32_lora": timing_m1_fp32,
            "m1_audio_on_r32_bf16_lora": timing_m1_bf16,
            "delta_fast_exit_bf16_ms": round(timing_m1_bf16["fast_exit_ms_median"] - timing_m0_base["fast_exit_ms_median"], 2),
            "delta_deep_pass_bf16_ms_tok": round(timing_m1_bf16["deep_pass_ms_tok_median"] - timing_m0_base["deep_pass_ms_tok_median"], 2),
            "delta_fast_exit_fp32_ms": round(timing_m1_fp32["fast_exit_ms_median"] - timing_m0_base["fast_exit_ms_median"], 2),
            "delta_deep_pass_fp32_ms_tok": round(timing_m1_fp32["deep_pass_ms_tok_median"] - timing_m0_base["deep_pass_ms_tok_median"], 2),
        },
    }
    print(f"[{label}] DONE: {json.dumps(res)}", flush=True)
    return res


def main():
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=20))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    root = default_root()
    at_dir = Path(sys.argv[1])
    out_json = Path(sys.argv[2])

    specs = [
        ("9b", root / "ckpts" / "p3b_audio_9b_stage01_bilingual_v3b"),
        ("27b", root / "ckpts" / "p3b_audio_27b_stage01_bilingual_v3b"),
    ]

    local_res = None
    if rank < len(specs):
        sz, cdir = specs[rank]
        local_res = run_one_model(sz, cdir, at_dir, device)

    gathered = [None for _ in range(world)] if rank == 0 else None
    dist.gather_object(local_res, gathered, dst=0)

    if rank == 0:
        out = {
            "experiment": "v3b_audio_timing_vram",
            "gpu": torch.cuda.get_device_name(0),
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
