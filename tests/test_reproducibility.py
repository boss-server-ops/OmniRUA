"""CPU unit tests for C002 stateful_deltanet patch and paper reproducibility suite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from uniduplex.stateful_deltanet import (
    install_stateful_deltanet_patch,
    is_stateful_deltanet_patched,
    stateful_deltanet_context,
    uninstall_stateful_deltanet_patch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyDeltaCache:
    """Minimal Qwen3_5DynamicCache stand-in storing conv_states & recurrent_states."""

    def __init__(self, n_layers: int = 1) -> None:
        self.conv_states: list[torch.Tensor | None] = [None] * n_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * n_layers
        self.has_previous_state: bool = False


class _ToyGatedDeltaNet(nn.Module):
    """Exact CPU mirror of HF Qwen3_5GatedDeltaNet demonstrating the seq_len > 1 reset bug."""

    def __init__(self, hidden_size: int = 16, num_k_heads: int = 2, num_v_heads: int = 2, head_dim: int = 4, k_sz: int = 4) -> None:
        super().__init__()
        self.layer_idx = 0
        self.conv_kernel_size = k_sz
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_dim
        self.head_v_dim = head_dim
        self.key_dim = num_k_heads * head_dim
        self.value_dim = num_v_heads * head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim

        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=k_sz,
            groups=self.conv_dim,
            padding=0,
            bias=True,
        )
        self.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_v_heads))
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    @staticmethod
    def norm(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return x * F.silu(z)

    @staticmethod
    def chunk_gated_delta_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, n_heads, d_k = query.shape
        d_v = value.shape[-1]
        if use_qk_l2norm_in_kernel:
            query = F.normalize(query, p=2, dim=-1)
            key = F.normalize(key, p=2, dim=-1)
        state = (
            torch.zeros((bsz, n_heads, d_k, d_v), dtype=query.dtype, device=query.device)
            if initial_state is None
            else initial_state.clone()
        )
        outs = []
        for t in range(seq_len):
            q_t = query[:, t]
            k_t = key[:, t]
            v_t = value[:, t]
            decay = g[:, t].exp().unsqueeze(-1).unsqueeze(-1)
            b_t = beta[:, t].unsqueeze(-1)
            state = state * decay
            pred_v = torch.einsum("bhkv,bhk->bhv", state, k_t)
            delta = (v_t - pred_v) * b_t
            state = state + torch.einsum("bhk,bhv->bhkv", k_t, delta)
            out_t = torch.einsum("bhkv,bhk->bhv", state, q_t)
            outs.append(out_t)
        return torch.stack(outs, dim=1), state

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: _DummyDeltaCache | None = None,
        cache_position: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Unpatched HF behavior: ONLY uses precomputed states when seq_len == 1!
        bsz, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(bsz, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        use_precomputed = (
            cache_params is not None and cache_params.has_previous_state and seq_len == 1
        )
        k_sz = self.conv_kernel_size
        if use_precomputed:
            assert cache_params is not None
            prefix = cache_params.conv_states[self.layer_idx][:, :, -(k_sz - 1) :]
            cat_qkv = torch.cat([prefix, mixed_qkv], dim=-1)
            cache_params.conv_states[self.layer_idx] = cat_qkv[:, :, -k_sz:].contiguous()
            init_rec = cache_params.recurrent_states[self.layer_idx]
        else:
            # Buggy HF behavior on seq_len > 1 continuation: zero-pads conv & resets recurrent state!
            pad = torch.zeros((bsz, self.conv_dim, k_sz - 1), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
            cat_qkv = torch.cat([pad, mixed_qkv], dim=-1)
            if cache_params is not None:
                cache_params.conv_states[self.layer_idx] = cat_qkv[:, :, -k_sz:].contiguous()
            init_rec = None

        conv_out = F.silu(F.conv1d(cat_qkv, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim, padding=0))
        conv_out = conv_out.transpose(1, 2)
        query, key, value = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(bsz, seq_len, -1, self.head_k_dim)
        key = key.reshape(bsz, seq_len, -1, self.head_k_dim)
        value = value.reshape(bsz, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        core_out, final_rec = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=init_rec,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = final_rec
            cache_params.has_previous_state = True
        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core_out.reshape(bsz, seq_len, -1))


def test_stateful_deltanet_patch_restores_exact_multitoken_parity() -> None:
    """Stateful patch matches monolithic [ctx, q] forward to < 1e-5 while unpatched diverges."""
    torch.manual_seed(7)
    layer = _ToyGatedDeltaNet().eval()
    model = nn.Sequential(layer).eval()

    x_ctx = torch.randn(1, 12, 16)
    x_q = torch.randn(1, 5, 16)
    x_full = torch.cat([x_ctx, x_q], dim=1)

    with torch.no_grad():
        # Reference monolithic full sequence [ctx, q]
        y_mono = model(x_full)[:, -5:, :]

        # Unpatched multi-token continuation (demonstrates HF zero-reset divergence)
        cache_unpatched = _DummyDeltaCache()
        _ = layer(x_ctx, cache_params=cache_unpatched)
        y_unpatched = layer(x_q, cache_params=cache_unpatched)
        unpatched_diff = float((y_mono - y_unpatched).abs().max().item())
        assert unpatched_diff > 1e-2, f"Expected unpatched reset divergence, got {unpatched_diff}"

        # Patched multi-token continuation via context manager -> exact parity!
        cache_patched = _DummyDeltaCache()
        with stateful_deltanet_context(model, target_classes=(_ToyGatedDeltaNet,)) as info:
            assert info["n_deltanet_layers_patched"] == 1
            assert is_stateful_deltanet_patched(model) is True
            _ = layer(x_ctx, cache_params=cache_patched)
            y_patched = layer(x_q, cache_params=cache_patched)
            patched_diff = float((y_mono - y_patched).abs().max().item())
            assert patched_diff < 1e-5, f"Stateful patch mismatch: {patched_diff}"

        # Context manager cleanly uninstalled the patch
        assert is_stateful_deltanet_patched(model) is False

        # Idempotent double-install + uninstall check
        info1 = install_stateful_deltanet_patch(model, target_classes=(_ToyGatedDeltaNet,))
        info2 = install_stateful_deltanet_patch(model, target_classes=(_ToyGatedDeltaNet,))
        assert info1["n_deltanet_layers_patched"] == 1
        assert info2["n_deltanet_layers_patched"] == 1
        assert uninstall_stateful_deltanet_patch(model, target_classes=(_ToyGatedDeltaNet,)) == 1
        assert is_stateful_deltanet_patched(model) is False


def test_verify_paper_numbers_all_assertions_pass() -> None:
    """Zero-GPU verify_paper_numbers.py verifies all Tables 1-4 & C001-C006 JSONs."""
    mod_path = REPO_ROOT / "experiments" / "verify_paper_numbers.py"
    spec = importlib.util.spec_from_file_location("uniduplex_verify_paper", mod_path)
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules["uniduplex_verify_paper"] = mod
    spec.loader.exec_module(mod)

    summary = mod.verify_all(REPO_ROOT / "experiments" / "results", verbose=False)
    assert summary["c002_backfill"]["9b_8k_speedup_x"] == 3.81
    assert summary["c002_backfill"]["27b_8k_speedup_x"] == 5.75
    assert summary["table4_loop"]["verdict"] == "FAIL_KEEP_LOOP_OFF"
    assert summary["c005_mcnemar"]["K2_vs_K1_min_p"] == 0.5
