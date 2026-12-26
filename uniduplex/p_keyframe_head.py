"""Standalone Parallel p_keyframe Head for UniDuplex-9B (L20) & UniDuplex-27B (L32).

Optional lightweight (< 5.5 MB BF16) keyframe-scoring head that reads frozen
early-exit hidden states ``h_exit`` and Spatial Top-8 visual deltas without
perturbing the main dual-gear backbone when disabled.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParallelKeyframeHead(nn.Module):
    """Parallel residual scalar head (< 5.5 MB BF16) reading frozen L_exit + Spatial Top-8 deltas."""

    def __init__(self, hidden_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_h = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.norm_a = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.norm_s = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.proj_h = nn.Linear(hidden_size, 256, dtype=torch.float32)
        self.proj_a = nn.Linear(hidden_size, 128, dtype=torch.float32)
        self.proj_s = nn.Linear(hidden_size, 128, dtype=torch.float32)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(515, 256, dtype=torch.float32)
        self.ln1 = nn.LayerNorm(256, dtype=torch.float32)
        self.fc2 = nn.Linear(256, 64, dtype=torch.float32)
        self.ln2 = nn.LayerNorm(64, dtype=torch.float32)
        self.out = nn.Linear(64, 1, dtype=torch.float32)

    def forward(
        self,
        h: torch.Tensor,
        vd_anchor: torch.Tensor,
        vd_step: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        zh = F.gelu(self.proj_h(self.drop(self.norm_h(h))))
        za = F.gelu(self.proj_a(self.drop(self.norm_a(vd_anchor))))
        zs = F.gelu(self.proj_s(self.drop(self.norm_s(vd_step))))
        x = torch.cat([zh, za, zs, scalars], dim=-1)
        x = self.drop(F.gelu(self.ln1(self.fc1(x))))
        x = self.drop(F.gelu(self.ln2(self.fc2(x))))
        return self.out(x).squeeze(-1)


class KeyframeGateWrapper:
    """Zero-regression drop-in wrapper: call ``score(h_exit, vd_anchor, vd_step, op_changed=0)``."""

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.device, self.dtype = torch.device(device), dtype
        self.head = (
            ParallelKeyframeHead(int(ck["hidden_size"]), dropout=0.0)
            .to(device=self.device, dtype=dtype)
            .eval()
        )
        self.head.load_state_dict(
            {k: v.to(device=self.device, dtype=dtype) for k, v in ck["state_dict"].items()},
            strict=True,
        )
        self.da_mu, self.da_sd = float(ck["da_mu"]), float(ck["da_sd"])
        self.ds_mu, self.ds_sd = float(ck["ds_mu"]), float(ck["ds_sd"])
        self.tau_kf = float(ck["tuned_tau"])

    @torch.no_grad()
    def score(
        self,
        h_exit: torch.Tensor,
        vd_anchor: torch.Tensor,
        vd_step: torch.Tensor,
        op_changed: int = 0,
    ) -> tuple[float, bool]:
        da = float(vd_anchor.float().norm().item())
        ds = float(vd_step.float().norm().item())
        sc = torch.tensor(
            [[(da - self.da_mu) / self.da_sd, (ds - self.ds_mu) / self.ds_sd, float(op_changed)]],
            device=self.device,
            dtype=self.dtype,
        )
        logit = self.head(
            h_exit.view(1, -1).to(self.device, self.dtype),
            vd_anchor.view(1, -1).to(self.device, self.dtype),
            vd_step.view(1, -1).to(self.device, self.dtype),
            sc,
        )
        p = float(torch.sigmoid(logit.float()).item())
        return p, (p >= self.tau_kf)
