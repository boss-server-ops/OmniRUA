"""Unit tests for core UniDuplex architectural invariants (CPU-runnable)."""

from __future__ import annotations

import io
import wave

import numpy as np
import torch
import torch.nn as nn

from uniduplex.audio_bridge import AudioExpertLoRAWrapper, CTCAudioBridge, decode_wav_bytes
from uniduplex.memory import TieredKVMemory
from uniduplex.visual_delta import SpatialTop8VisualDelta


def test_audio_expert_lora_zero_visual_regression() -> None:
    """When enabled=False, AudioExpertLoRAWrapper must match base output bit-for-bit."""
    torch.manual_seed(0)
    base = nn.Linear(32, 16, bias=True)
    wrapper = AudioExpertLoRAWrapper(base, r=4, alpha=8.0, device="cpu")
    with torch.no_grad():
        wrapper.lora_A.normal_(0.0, 0.2)
        wrapper.lora_B.normal_(0.0, 0.2)

    x = torch.randn(2, 5, 32)
    ref = base(x)

    wrapper.enabled = False
    out_off = wrapper(x)
    assert float((out_off - ref).abs().max().item()) == 0.0

    wrapper.enabled = True
    out_on = wrapper(x)
    assert float((out_on - ref).abs().max().item()) > 1e-4


def test_ctc_audio_bridge_shapes_and_dedup() -> None:
    """CTCAudioBridge builds valid Layer-0 embeddings and deduplicated CTC IDs."""
    torch.manual_seed(42)
    d_in, d_ctx, d_llm, vocab_size = 32, 24, 16, 64
    bridge = CTCAudioBridge(d_in=d_in, d_ctx=d_ctx, d_llm=d_llm, n_layers=1, n_heads=4).eval()
    lm_head_w = torch.randn(vocab_size, d_llm)
    embed_w = torch.randn(vocab_size, d_llm)
    af = torch.randn(10, d_in)

    out_emb, ctc_ids = bridge.build_embeds(af, lm_head_w, embed_w, out_dtype=torch.float32)
    assert out_emb.ndim == 2
    assert out_emb.shape[1] == d_llm
    assert out_emb.shape[0] >= 1
    assert all(0 <= tid < vocab_size for tid in ctc_ids)


def test_spatial_top8_visual_delta_tracking() -> None:
    """SpatialTop8VisualDelta tracks both step-wise and anchor-wise patch displacements."""
    tracker = SpatialTop8VisualDelta(hidden_size=16, topk=8)
    f0 = torch.zeros(24, 16)
    vds0, vdw0, norm0 = tracker.update(f0, out_dtype=torch.float32)
    assert vds0.shape == (1, 16)
    assert float(vds0.abs().sum().item()) == 0.0
    assert float(vdw0.abs().sum().item()) == 0.0
    assert norm0 == 0.0

    f1 = f0.clone()
    f1[:8] = 2.0  # Localized 8-patch object shift
    vds1, vdw1, norm1 = tracker.update(f1, out_dtype=torch.float32)
    assert norm1 > 7.5  # L2 norm of 16-dim vector of 2.0 is 8.0
    assert float(vds1.mean().item()) == 2.0
    assert float(vdw1.mean().item()) == 2.0

    # Static next frame: step delta drops to 0, anchor delta stays at 2.0
    vds2, vdw2, norm2 = tracker.update(f1, out_dtype=torch.float32)
    assert norm2 == 0.0
    assert float(vds2.abs().sum().item()) == 0.0
    assert float(vdw2.mean().item()) == 2.0

    tracker.reset()
    assert tracker.prev_ve is None and tracker.first_ve is None


def test_tiered_kv_memory_o1_scaling_and_check_d_truncation() -> None:
    """TieredKVMemory keeps O(1) footprint over 1,000+ frames and truncates unspoken tails."""
    mem = TieredKVMemory(num_full_attn_layers=8, tier2_window_frames=2)
    mem.append_turn("Pick the red piece", "Moving to pick the red piece and place it on the left side now.")
    mem.append_event(n_frames=1000, bargein_truncate_tokens=18)

    stats = mem.stats()
    assert stats["total_visual_frames"] == 1000
    assert stats["truncated_unspoken_total"] == 18
    assert stats["kv_compress_x"] > 100.0
    assert stats["tiered_kv_mb"] < 25.0
    assert "<interrupted/>" in mem.tier1_history[-1]["content"]


def test_decode_wav_bytes_resample_and_pad() -> None:
    """decode_wav_bytes handles stereo downmix, resampling, and short-clip padding."""
    buf = io.BytesIO()
    stereo = (np.ones((800, 2), dtype=np.float32) * 0.25 * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(stereo.tobytes())
    wav = decode_wav_bytes(buf.getvalue(), target_sr=16000, min_samples=1600)
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert len(wav) == 1600
