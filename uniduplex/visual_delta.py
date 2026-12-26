"""Spatial Top-k Patch Visual Delta tracker for Gear-1 Early-Exit reflexes.

Computes localized patch-wise semantic displacements against both the previous
frame (``F_t - F_{t-1}``) and the episode anchor frame (``F_t - F_0``), retaining
the Top-k highest-norm patches (default ``k = 8``) to avoid small-object signal
dilution under global pooling and robot arm ego-motion.
"""

from __future__ import annotations

import torch


class SpatialTop8VisualDelta:
    """Streaming tracker for step-wise and anchor-wise Top-k ViT patch deltas."""

    def __init__(self, hidden_size: int, topk: int = 8) -> None:
        self.hidden_size = int(hidden_size)
        self.topk = max(1, int(topk))
        self.prev_ve: torch.Tensor | None = None
        self.first_ve: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear episode anchor and previous-frame patch states."""
        self.prev_ve = None
        self.first_ve = None

    @torch.no_grad()
    def update(
        self,
        visual_embeds: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Update with current frame patch embeddings ``[N_patches, H]``.

        Returns:
            ``(vdelta_step, vdelta_window, mean_top8_step_norm)`` where both delta
            tensors have shape ``[1, H]`` in ``out_dtype``.
        """
        ve_f = visual_embeds.float()
        device = ve_f.device
        vds = torch.zeros((1, self.hidden_size), dtype=out_dtype, device=device)
        vdw = torch.zeros((1, self.hidden_size), dtype=out_dtype, device=device)
        top_norm = 0.0

        if self.prev_ve is not None and self.prev_ve.shape == ve_f.shape:
            diff_step = ve_f - self.prev_ve
            norms = diff_step.norm(dim=-1)
            k = min(self.topk, diff_step.shape[0])
            idx = torch.topk(norms, k).indices
            vds = diff_step[idx].mean(dim=0).to(out_dtype).unsqueeze(0)
            top_norm = float(norms[idx].mean().item())

        if self.first_ve is not None and self.first_ve.shape == ve_f.shape:
            diff_win = ve_f - self.first_ve
            k_win = min(self.topk, diff_win.shape[0])
            idx_w = torch.topk(diff_win.norm(dim=-1), k_win).indices
            vdw = diff_win[idx_w].mean(dim=0).to(out_dtype).unsqueeze(0)

        if self.first_ve is None or self.first_ve.shape != ve_f.shape:
            self.first_ve = ve_f.detach()
        self.prev_ve = ve_f.detach()

        return vds, vdw, top_norm
