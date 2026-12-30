"""Tied-CTC Native Audio Bridge and Modality-Routed AudioExpertLoRA.

Resolves the 48.9x multimodal RMS scale mismatch and hybrid Gated DeltaNet
monotonic alignment cold-start plateau by injecting differentiable soft lexical
embeddings (tied to the frozen ``lm_head`` and ``embed_tokens``) plus continuous
acoustic residuals directly into Layer 0, paired with strictly modality-routed
``AudioExpertLoRA`` adapters that guarantee mathematically zero (``0.000000``)
logit perturbation on non-audio visual frames.
"""

from __future__ import annotations

import io
import wave

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - stdlib PCM WAV fallback
    sf = None


def decode_wav_bytes(raw_bytes: bytes, target_sr: int = 16000, min_samples: int = 1600) -> np.ndarray:
    """Decode raw WAV bytes into mono 16 kHz float32 samples with short-clip padding."""
    if sf is not None:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    else:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width without soundfile: {sampwidth}")
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != target_sr and len(arr) > 0:
        n_out = max(1, int(round(len(arr) * float(target_sr) / sr)))
        arr = np.interp(
            np.linspace(0, len(arr) - 1, n_out),
            np.arange(len(arr)),
            arr,
        ).astype(np.float32)
    if len(arr) < min_samples:
        arr = np.pad(arr, (0, min_samples - len(arr)))
    return arr.astype(np.float32)


class CTCAudioBridge(nn.Module):
    """Four-layer contextual audio bridge with frozen-``lm_head`` tied CTC injection.

    Projects 12.5 Hz streaming audio features (from a frozen 648M Qwen3-Omni
    audio encoder) into a 25 Hz contextual representation, computes frame-level
    soft lexical distributions via the frozen language model head, and fuses
    ``p_nonblank @ E_vocab`` with a continuous acoustic residual vector.
    """

    def __init__(
        self,
        d_in: int = 2048,
        d_ctx: int = 1536,
        d_llm: int = 4096,
        n_layers: int = 4,
        n_heads: int = 12,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in, dtype=torch.float32)
        self.in_proj = nn.Linear(d_in, d_ctx, dtype=torch.float32)
        self.up_conv = nn.ConvTranspose1d(
            d_ctx, d_ctx, kernel_size=4, stride=2, padding=1, dtype=torch.float32
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_ctx,
            nhead=n_heads,
            dim_feedforward=d_ctx * 4,
            dropout=0.05,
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
        self.lex_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    @torch.no_grad()
    def build_embeds(
        self,
        audio_features: torch.Tensor,
        lm_head_weight: torch.Tensor,
        embed_weight: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        soft_keep_tau: float | None = None,
        dedup_conf: float = 0.70,
        max_tokens: int = 160,
    ) -> tuple[torch.Tensor, list[int]]:
        """Build Layer-0 audio token embeddings and greedy CTC token IDs.

        When ``soft_keep_tau`` is provided (e.g., ``0.15``), retains all frames
        whose non-blank probability ``1 - p_blank`` exceeds ``soft_keep_tau``
        (with high-confidence consecutive duplicate collapse), matching Section 3.2
        of the OmniRUA paper. When ``None``, falls back to argmax CTC deduplication.
        """
        h = F.gelu(self.in_proj(self.in_norm(audio_features.float())))
        h = F.gelu(self.up_conv(h.transpose(0, 1).unsqueeze(0))).transpose(1, 2)
        h = self.out_norm(self.encoder(h)).squeeze(0)

        vocab_logits = F.linear(self.ctc_proj(h).to(lm_head_weight.dtype), lm_head_weight).float()
        blank_logits = self.blank_head(h).float()
        ctc_logits = torch.cat([vocab_logits, blank_logits], dim=-1)

        vocab_size = lm_head_weight.shape[0]
        probs = F.softmax(ctc_logits, dim=-1)
        soft_lex = torch.matmul(probs[:, :vocab_size].to(embed_weight.dtype), embed_weight).float()
        acoust_res = self.acoust_fc2(F.gelu(self.acoust_fc1(h)))
        frame_emb = soft_lex * self.lex_scale + acoust_res

        if soft_keep_tau is not None:
            p_non_blank = (1.0 - probs[:, vocab_size]).cpu().tolist()
            top_p_t, top_id_t = probs[:, :vocab_size].max(dim=-1)
            top_p = top_p_t.cpu().tolist()
            top_id_list = top_id_t.cpu().tolist()
            keep_soft: list[int] = []
            ctc_ids: list[int] = []
            prev_conf_id = -1
            prev_ctc_id = -1
            for ti in range(len(p_non_blank)):
                pnb = p_non_blank[ti]
                pid = top_id_list[ti]
                conf = top_p[ti]
                if pnb > soft_keep_tau:
                    if not (conf > dedup_conf and pid == prev_conf_id):
                        keep_soft.append(ti)
                        prev_conf_id = pid if conf > dedup_conf else -1
                else:
                    prev_conf_id = -1
                if pnb > 0.45:
                    if pid != prev_ctc_id:
                        ctc_ids.append(pid)
                        prev_ctc_id = pid
                else:
                    prev_ctc_id = -1
            if len(keep_soft) >= 1:
                if len(keep_soft) > max_tokens:
                    idx_sub = np.linspace(0, len(keep_soft) - 1, max_tokens).round().astype(int).tolist()
                    keep_soft = [keep_soft[i] for i in idx_sub]
                idx = torch.tensor(keep_soft, device=frame_emb.device, dtype=torch.long)
                out_emb = frame_emb[idx]
                if not ctc_ids:
                    ctc_ids = [top_id_list[keep_soft[0]]]
            else:
                step = max(1, frame_emb.shape[0] // 4)
                out_emb = frame_emb[::step][:8]
                ctc_ids = []
            return out_emb.to(out_dtype), ctc_ids

        pred_ids = ctc_logits.argmax(dim=-1)
        keep: list[int] = []
        prev = -1
        for ti in range(pred_ids.shape[0]):
            pid = int(pred_ids[ti].item())
            if pid != vocab_size and pid != prev:
                keep.append(ti)
            prev = pid

        if len(keep) >= 2:
            idx = torch.tensor(keep, device=frame_emb.device, dtype=torch.long)
            out_emb = frame_emb[idx]
            ctc_ids = [int(pred_ids[ti].item()) for ti in keep]
        else:
            step = max(1, frame_emb.shape[0] // 4)
            out_emb = frame_emb[::step][:8]
            ctc_ids = []
        return out_emb.to(out_dtype), ctc_ids


class AudioExpertLoRAWrapper(nn.Module):
    """Modality-routed FP32 LoRA adapter over a frozen linear projection.

    When ``enabled=False`` (all visual-only monitoring and planning passes),
    forward execution returns ``self.base(x)`` directly, enforcing bit-exact
    zero visual regression (``max_abs_diff = 0.000000``).
    """

    def __init__(
        self,
        base: nn.Module,
        r: int = 16,
        alpha: float = 32.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.base_scaling = float(alpha) / float(r)
        self.scaling = self.base_scaling
        self.enabled = True
        in_features = int(base.in_features)
        out_features = int(base.out_features)
        dev = device if device is not None else next(base.parameters()).device
        self.lora_A = nn.Parameter(
            torch.empty((r, in_features), dtype=torch.float32, device=dev),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, r), dtype=torch.float32, device=dev),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return y + delta.to(y.dtype)
