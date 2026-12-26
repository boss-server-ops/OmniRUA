import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "figures"

# Global publication-grade style (vector PDF, clean sans-serif, Okabe-Ito palette)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito color-blind-safe palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_PURPLE = "#CC79A7"
C_GREY = "#595959"


def draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec=C_GREY, lw=1.1,
             fontsize=8.0, fontweight="normal", text_color="#111111",
             linestyle="-", radius=0.09, ha="center", va="center", zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=linestyle, zorder=zorder
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha=ha, va=va,
            fontsize=fontsize, fontweight=fontweight, color=text_color,
            linespacing=1.22, zorder=zorder + 1)
    return box


def draw_arrow(ax, x1, y1, x2, y2, color=C_GREY, lw=1.3, ls="-", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(arr)


# ==============================================================================
# FIGURE 1: Turn-Based / Patched Stacks vs. Continuous-Time OmniRUA
# ==============================================================================
def make_fig1(out_dir: Path = DEFAULT_OUT_DIR):
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    # Background bands (strictly bounded x in [0.10, 9.45])
    ax.add_patch(FancyBboxPatch((0.10, 2.98), 9.35, 2.32, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#FFF8F6", edgecolor="#DFAEA5", linewidth=1.1, zorder=1))
    ax.add_patch(FancyBboxPatch((0.10, 0.52), 9.35, 2.28, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#F3FBF7", edgecolor="#95D3BA", linewidth=1.1, zorder=1))

    # Track titles (compact and strictly bounded inside x < 9.30!)
    ax.text(0.28, 5.06, "Stop-and-Wait Models & External Stacks  (Blocking Full-Depth / External ASR + Separate Observer)",
            fontsize=8.1, fontweight="bold", color="#9E2A1C", zorder=2)
    ax.text(0.28, 2.57, "OmniRUA: Single Hybrid Model in Continuous Time  (9B BF16 or 27B NF4, 1x RTX 5090)",
            fontsize=8.3, fontweight="bold", color="#0B6E4F", zorder=2)

    def tx(t):
        return 0.40 + (t / 6.0) * 8.75

    # Vertical barge-in marker line across both tracks
    ax.plot([tx(2.0), tx(2.0)], [0.60, 4.94], color=C_ORANGE, ls="--", lw=1.2, alpha=0.75, zorder=2)

    # --- TOP TRACK ---
    ax.plot([tx(0.0), tx(6.0)], [4.70, 4.70], color="#CCCCCC", lw=0.9, zorder=2)
    for t in np.arange(0.0, 6.01, 0.5):
        x = tx(t)
        ax.plot([x, x], [4.60, 4.80], color=C_GREY, lw=1.2, zorder=2)
    ax.text(tx(0.05), 4.85, "Stop-and-wait blocking / 2 Hz external polls (500 ms blind gaps)", fontsize=7.5, color=C_GREY, zorder=2)

    ax.plot(tx(1.15), 4.70, marker="x", markersize=8.5, color=C_ORANGE, markeredgewidth=2.2, zorder=4)
    draw_box(ax, tx(0.45), 3.74, tx(1.85) - tx(0.45), 0.64,
             "Missed Mid-Air Slip\n(Stop-and-wait blind gap)",
             fc="#FFF0E6", ec=C_ORANGE, lw=1.0, fontsize=7.5, fontweight="bold", text_color="#8C2D04", radius=0.07)

    draw_box(ax, tx(2.05), 3.74, tx(3.00) - tx(2.05), 0.64,
             "External ASR\n(noise/homophone)",
             fc="#FDE2D2", ec=C_ORANGE, lw=1.0, fontsize=7.2, fontweight="bold", text_color="#8C2D04", radius=0.07)
    draw_box(ax, tx(3.10), 3.74, tx(4.78) - tx(3.10), 0.64,
             "State Split & Cold-Prefill\nHandoff Stall (1.15-5.30 s)",
             fc="#F6C8BE", ec="#B33A2B", lw=1.1, fontsize=7.4, fontweight="bold", text_color="#7A1C12", radius=0.07)
    draw_box(ax, tx(4.88), 3.74, tx(6.00) - tx(4.88), 0.64,
             "Unspoken KV Drift\n(Dialogue hallucination)",
             fc="#EFEFEF", ec=C_GREY, lw=0.95, fontsize=7.1, text_color="#333333", radius=0.07)

    # Linear O(T) KV ramp bar (centered cleanly inside x in [0.40, 9.15])
    xs = np.linspace(tx(0.0), tx(6.0), 40)
    ys = 3.14 + 0.44 * (xs - tx(0.0)) / (tx(6.0) - tx(0.0))
    ax.fill_between(xs, 3.10, ys, color="#E8A298", alpha=0.55, zorder=2)
    ax.plot(xs, ys, color="#B33A2B", lw=1.4, zorder=3)
    ax.text(tx(3.10), 3.19, "Linear O(T) KV Growth  (2.56 - 5.3 GB; evicts early rules)",
            ha="center", fontsize=7.7, fontweight="bold", color="#7A1C12", zorder=4)

    # --- BOTTOM TRACK ---
    ax.plot([tx(0.0), tx(6.0)], [2.26, 2.26], color="#BDE5D5", lw=0.9, zorder=2)
    for t in np.arange(0.0, 6.01, 0.12):
        x = tx(t)
        ax.plot([x, x], [2.17, 2.35], color=C_TEAL, lw=1.0, alpha=0.85, zorder=2)
    ax.text(tx(0.05), 2.38, "Inv. 2: Fast Exit (20-32 Hz, 31-47 ms) + Lazy KV Backfill",
            fontsize=7.5, fontweight="bold", color="#0B6E4F", zorder=2)

    draw_box(ax, tx(0.45), 1.25, tx(1.85) - tx(0.45), 0.69,
             "Spatial Top-8 Delta\nZero-Shot Drop Recovery",
             fc="#D4F0E5", ec=C_TEAL, lw=1.05, fontsize=7.4, fontweight="bold", text_color="#074F38", radius=0.07)
    draw_box(ax, tx(2.05), 1.25, tx(3.05) - tx(2.05), 0.69,
             "Inv. 1: 16 kHz Gate\n(10.9 ms, 0-reg)",
             fc="#D6EAF8", ec=C_BLUE, lw=1.1, fontsize=7.3, fontweight="bold", text_color="#0A4570", radius=0.07)
    draw_box(ax, tx(3.15), 1.25, tx(4.72) - tx(3.15), 0.69,
             "Inv. 2+3: Rollback + Backfill\n-> 11 ms Mid-Air Retarget",
             fc="#CCE5FF", ec=C_BLUE, lw=1.1, fontsize=7.3, fontweight="bold", text_color="#0A4570", radius=0.07)
    draw_box(ax, tx(4.82), 1.25, tx(6.00) - tx(4.82), 0.69,
             "Pinned Episodic Recall\n(0.40 - 0.48 s)",
             fc="#D4F0E5", ec=C_TEAL, lw=1.05, fontsize=7.3, fontweight="bold", text_color="#074F38", radius=0.07)

    # Flat O(1) KV bar
    ax.fill_between([tx(0.0), tx(6.0)], 0.68, 1.00, color="#A8DEC9", alpha=0.75, zorder=2)
    ax.plot([tx(0.0), tx(6.0)], [1.00, 1.00], color="#0B6E4F", lw=1.5, zorder=3)
    ax.text(tx(3.00), 0.77, "Inv. 3: Flat O(1) Tiered-KV Memory  (19.9 - 22.1 MB @ 1,328 frames; up to 268x smaller)",
            ha="center", fontsize=7.7, fontweight="bold", color="#074F38", zorder=4)

    # Shared Time Axis
    ax.plot([tx(0.0), tx(6.0)], [0.30, 0.30], color="#222222", lw=1.1)
    for t in [0, 1, 2, 3, 4, 5, 6]:
        x = tx(t)
        ax.plot([x, x], [0.22, 0.36], color="#222222", lw=1.0)
        if t != 2:
            ax.text(x, 0.05, f"{t} s", ha="center", fontsize=8.4, color="#222222")
    ax.text(tx(2.0), 0.06, "2 s: Spoken Barge-In", ha="center", fontsize=8.0, fontweight="bold", color=C_ORANGE,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFF0E6", ec=C_ORANGE, lw=0.8))

    # --- RIGHT SCORECARD PANEL ---
    ax.add_patch(FancyBboxPatch((9.68, 0.52), 2.42, 4.78, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#F7F9FC", edgecolor="#B8C7DC", linewidth=1.1, zorder=1))
    ax.text(10.89, 5.06, "Continuous-Time Gains", ha="center", fontsize=8.6, fontweight="bold", color="#1A3A5C", zorder=2)

    cards = [
        (3.90, "Visual Vigilance", "20 - 32 Hz", "Exact Lazy Backfill", C_TEAL),
        (2.84, "Native 16 kHz Audio", "10.4 - 11.98 ms", "Zero external ASR", C_BLUE),
        (1.78, "Zero-Reg Invariance", "0.000000 diff", "0.00% zero-shot FPR", C_TEAL),
        (0.72, "O(1) KV Footprint", "46.7x - 268x", "Flat VRAM scaling", C_BLUE),
    ]
    for cy, title, val, sub, col in cards:
        draw_box(ax, 9.84, cy, 2.10, 0.86, f"{title}\n{val}\n{sub}",
                 fc="#FFFFFF", ec=col, lw=1.1, fontsize=7.7, fontweight="bold", text_color="#111111", radius=0.07)

    plt.tight_layout(pad=0.12)
    fig.savefig(out_dir / "fig1_motivated_timeline.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_motivated_timeline.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIGURE 2: OmniRUA Architecture Organized by Three State Invariants
# ==============================================================================
def make_fig2(out_dir: Path = DEFAULT_OUT_DIR):
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 6.25)
    ax.axis("off")

    ax.text(1.88, 5.96, "Invariant 1: Manifold-Anchored Audio", ha="center", fontsize=9.1, fontweight="bold", color="#0A4570")
    ax.text(6.35, 5.96, "Invariant 2: Dynamic Depth & Backfill", ha="center", fontsize=9.1, fontweight="bold", color="#1A3A5C")
    ax.text(10.65, 5.96, "Invariant 3: O(1) Memory & Rollback", ha="center", fontsize=9.1, fontweight="bold", color="#074F38")

    # --- LEFT BAND ---
    draw_box(ax, 0.15, 4.74, 1.55, 0.90, "RGB Stream\n(20-32 Hz)\n-> Frozen ViT",
             fc="#E8F4F8", ec=C_BLUE, lw=1.1, fontsize=7.9, fontweight="bold")
    draw_box(ax, 1.95, 4.74, 1.65, 0.90, "Spatial Top-8\nPatch Delta\n(<0.2 ms)",
             fc="#D4F0E5", ec=C_TEAL, lw=1.1, fontsize=7.9, fontweight="bold", text_color="#074F38")
    draw_arrow(ax, 1.72, 5.19, 1.93, 5.19, color=C_TEAL)

    draw_box(ax, 0.15, 3.64, 3.45, 0.78, "Execution Telemetry e_t\n(active op, progress, pose, hold)",
             fc="#F5F5F5", ec=C_GREY, lw=1.0, fontsize=7.9, fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.15, 0.25), 3.45, 3.09, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#F4F8FD", edgecolor=C_BLUE, linewidth=1.1, zorder=1))
    ax.text(1.875, 3.12, "Native 16 kHz Speech  (Zero ASR)", ha="center", fontsize=7.8, fontweight="bold", color="#0A4570", zorder=2)

    draw_box(ax, 0.30, 2.36, 3.15, 0.58, "Frozen 648M Streaming Audio\nEncoder (12.5 Hz, 0.5 s chunks)",
             fc="#FFFFFF", ec=C_BLUE, lw=0.95, fontsize=7.5)
    draw_box(ax, 0.30, 1.56, 3.15, 0.58, "CTCAudioBridge (Frozen-Head CTC)\nLayer-0: a*p*E + r_ac (50x RMS fix)",
             fc="#D6EAF8", ec=C_BLUE, lw=1.05, fontsize=7.2, fontweight="bold", text_color="#0A4570")
    draw_box(ax, 0.30, 0.76, 3.15, 0.56, "Acoustic Wakeup Filter (MLP)\n(10.4-11.98 ms, 0/100 noise FPR)",
             fc="#FCE8D5", ec=C_ORANGE, lw=1.05, fontsize=7.2, fontweight="bold", text_color="#8C2D04")
    draw_arrow(ax, 1.875, 2.34, 1.875, 2.16, color=C_BLUE)
    draw_arrow(ax, 0.28, 2.62, 0.28, 1.04, color=C_ORANGE, ls="--", rad=0.22)
    ax.text(1.875, 0.45, "Eliminates 17.7x Layer-0 gradient explosion",
            ha="center", fontsize=7.0, fontweight="bold", color="#0A4570", zorder=2)

    # --- CENTER BAND ---
    ax.add_patch(FancyBboxPatch((4.15, 0.25), 4.40, 5.41, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#FAFAFA", edgecolor="#888888", linewidth=1.1, zorder=1))

    ax.text(6.35, 5.40, "Prop. 1: m=0 => max |logit diff| = 0.000000  (Bit-Exact)",
            ha="center", fontsize=7.4, fontweight="bold", color="#074F38", zorder=4,
            bbox=dict(boxstyle="round,pad=0.18", fc="#E6F4EA", ec=C_TEAL, lw=0.8))

    draw_box(ax, 4.35, 3.67, 4.00, 1.46,
             "Lower Hybrid Backbone:  L0 .. L_exit\n(L20 / 32 on 9B   |   L32 / 64 on 27B)\n3x Gated DeltaNet + 1x Full-Attention\n+ Token-Gated AudioExpertLoRA (gate m)",
             fc="#EBF5FB", ec=C_BLUE, lw=1.15, fontsize=7.8, fontweight="bold", text_color="#0B3C5D")

    draw_box(ax, 4.35, 2.24, 4.00, 1.05,
             "Fast Exit Head  +  Semantic Verifier\nFuses h_exit + Spatial Top-8 Visual Delta\nDual Hysteresis: 0-frame Speech / 2-frame Vision",
             fc="#D4F0E5", ec=C_TEAL, lw=1.15, fontsize=7.7, fontweight="bold", text_color="#074F38")

    draw_box(ax, 4.35, 0.48, 4.00, 1.30,
             "Upper Backbone:  L_{exit+1} .. L_max\n(Deep Pass In-Place Full Depth, Single-Pass K=1)\nConcurrent Speech or Grounded Action Code\nProp. 2: Lazy KV Backfill (diff = 0.000000)",
             fc="#EDE7F6", ec="#6A1B9A", lw=1.15, fontsize=7.5, fontweight="bold", text_color="#38006B")

    draw_arrow(ax, 3.62, 5.12, 4.33, 2.88, color=C_TEAL, lw=1.25, rad=-0.16)
    draw_arrow(ax, 3.62, 4.04, 4.33, 4.30, color=C_GREY, lw=1.2)
    draw_arrow(ax, 3.47, 1.85, 4.33, 3.94, color=C_BLUE, lw=1.25, rad=-0.10)
    draw_arrow(ax, 3.47, 1.04, 4.33, 2.54, color=C_ORANGE, lw=1.25, ls="--", rad=0.08)

    draw_arrow(ax, 6.35, 3.65, 6.35, 3.31, color=C_BLUE, lw=1.35)
    draw_arrow(ax, 5.45, 2.22, 5.45, 1.80, color="#6A1B9A", lw=1.35)
    ax.text(5.32, 2.00, "Escalate (~5%)", ha="right", fontsize=7.3, color="#6A1B9A", fontweight="bold")
    draw_arrow(ax, 7.25, 2.22, 7.25, 1.80, color=C_BLUE, lw=1.25, ls="--")
    ax.text(7.38, 2.00, "Idle backfill", ha="left", fontsize=7.3, color=C_BLUE, fontweight="bold")

    # --- RIGHT BAND ---
    draw_box(ax, 9.05, 4.57, 3.20, 1.06,
             "Silent Eviction Drain (~95%)\nExits Silent at 20-32 Hz\nDrops transient frame KV",
             fc="#F2F2F2", ec=C_GREY, lw=1.05, fontsize=7.8, fontweight="bold")

    draw_box(ax, 9.05, 2.77, 3.20, 1.50,
             "O(1) Tiered-KV Memory\nPinned Episodic Memory\nRolling Visual Window (W=8)\nFlat VRAM (46.7x - 268x)",
             fc="#E6F4EA", ec=C_TEAL, lw=1.15, fontsize=7.8, fontweight="bold", text_color="#074F38")

    draw_box(ax, 9.05, 1.54, 3.20, 0.94,
             "Barge-In Semantic Rollback\nTruncates unspoken span +\n<interrupted/> (1 BF16 ULP)",
             fc="#FCE8D5", ec=C_ORANGE, lw=1.1, fontsize=7.6, fontweight="bold", text_color="#8C2D04")

    draw_box(ax, 9.05, 0.30, 3.20, 0.94,
             "Continuous Physical Control\n11 ms Mid-Air Retargeting\n0.40 - 0.48 s Episodic Recall",
             fc="#D6EAF8", ec=C_BLUE, lw=1.15, fontsize=7.7, fontweight="bold", text_color="#0A4570")

    draw_arrow(ax, 8.37, 2.97, 9.03, 5.04, color=C_GREY, lw=1.2)
    draw_arrow(ax, 8.37, 2.74, 9.03, 3.47, color=C_TEAL, lw=1.25)
    draw_arrow(ax, 8.37, 1.47, 9.03, 3.12, color=C_BLUE, lw=1.2, ls="--")
    draw_arrow(ax, 8.37, 0.97, 9.03, 0.77, color="#6A1B9A", lw=1.3)
    draw_arrow(ax, 10.65, 2.50, 10.65, 2.75, color=C_ORANGE, lw=1.25)

    plt.tight_layout(pad=0.12)
    fig.savefig(out_dir / "fig2_architecture.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Mechanistic RMS Diagnostics + 3-Seed Early-Exit Pareto + O(1) Memory
# ==============================================================================
def make_fig3(results_dir: Path = DEFAULT_RESULTS_DIR, out_dir: Path = DEFAULT_OUT_DIR):
    # Calm, publication-grade pastel-accent palette harmonizing with Figures 1 & 2
    P_SLATE  = "#2B6CB0"   # Ours / 27B primary (deep calm blue)
    P_TEAL   = "#1D8A6E"   # 9B / ViT (calm emerald teal)
    P_AMBER  = "#D96B27"   # Baseline / Naive / Star highlight (warm terracotta-amber)
    P_CHAR   = "#2D3748"   # Text Embed / dark charcoal
    P_GREY   = "#718096"   # Secondary annotations
    P_GRID   = "#E2E8F0"   # Hairline grid
    P_SPINE  = "#A0AEC0"   # Soft axes spines

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.edgecolor": P_SPINE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    with open(results_dir / "trackC_depth_sweep_and_rms.json", "r", encoding="utf-8") as f:
        tc = json.load(f)
    with open(results_dir / "remedy_pack3_depth_sweep_v2.json", "r", encoding="utf-8") as f:
        p3 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.15))
    fig.patch.set_facecolor("white")

    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, which="major", ls="--", lw=0.65, color=P_GRID, alpha=0.9, zorder=0)
        ax.tick_params(colors="#2D3748", length=3.2, width=0.8)

    # --------------------------------------------------------------------------
    # Panel (a): 64-Layer Activation RMS Trajectory + L0 Gap + L64 Callout + Inset
    # --------------------------------------------------------------------------
    ax = axes[0]
    traces = tc["rms_mechanistic_27b"]["layer_rms_traces_L0_to_L64"]
    layers = np.arange(len(traces["text_embed_tokens"]))
    ax.plot(layers, traces["text_embed_tokens"], "-", color="#4A5568", lw=1.65, label="Text Embed", zorder=3)
    ax.plot(layers, traces["frozen_vit_visual"], "--", color=P_TEAL, lw=1.6, label="Frozen ViT", zorder=3)
    ax.plot(layers, traces["audio_naive_text_rms"], ":", color=P_AMBER, lw=2.05, label="Naive Audio", zorder=3)
    ax.plot(layers, traces["audio_ctc_bridge"], "-", color=P_SLATE, lw=2.2, label="CTCAudioBridge", zorder=4)

    # Highlight L0 50.9x scale gap with start markers + clean left-side bracket (zero curve crossing)
    v0 = traces["frozen_vit_visual"][0]
    t0 = traces["text_embed_tokens"][0]
    ax.scatter([0, 0], [v0, t0], s=26, color=[P_TEAL, P_AMBER], edgecolor="white", lw=0.6, zorder=5)
    bx = -2.2
    ax.annotate("", xy=(bx, v0), xytext=(bx, t0),
                arrowprops=dict(arrowstyle="<->", color="#4A5568", lw=0.95))
    ax.plot([bx, -0.6], [v0, v0], color="#4A5568", lw=0.75)
    ax.plot([bx, -0.6], [t0, t0], color="#4A5568", lw=0.75)
    ax.annotate("50.9x\nL0 gap", xy=(bx + 0.3, t0 * 0.92), xytext=(5.5, 0.068),
                ha="left", va="center", fontsize=7.0, fontweight="bold", color="#2D3748",
                bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#CBD5E0", lw=0.65, alpha=0.94),
                arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=0.75, connectionstyle="arc3,rad=-0.24"))

    # Highlight L64 final convergence (CTC 7.57 vs Text 7.55) vs Naive collapse (4.23)
    c64 = traces["audio_ctc_bridge"][-1]
    n64 = traces["audio_naive_text_rms"][-1]
    ax.scatter([64, 64], [c64, n64], s=28, color=[P_SLATE, P_AMBER], edgecolor="white", lw=0.6, zorder=5)
    ax.annotate("7.6\ntracks text", xy=(64.6, c64), xytext=(67.0, 14.5),
                arrowprops=dict(arrowstyle="-|>", color=P_SLATE, lw=0.8),
                fontsize=6.8, fontweight="bold", color=P_SLATE, va="center", ha="left")
    ax.annotate("4.2\nnaive drop", xy=(64.6, n64), xytext=(67.0, 1.35),
                arrowprops=dict(arrowstyle="-|>", color=P_AMBER, lw=0.8),
                fontsize=6.8, fontweight="bold", color=P_AMBER, va="center", ha="left")

    ax.set_yscale("log")
    ax.set_xlim(-5.2, 81.5)
    ax.set_ylim(0.0068, 175.0)
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_xlabel("Hybrid Backbone Layer (L0 to L64)", labelpad=4)
    ax.set_ylabel("Activation RMS (log scale)", labelpad=4)
    ax.set_title("(a) 50.9x RMS Gap & L0 Gradient", fontweight="bold", color="#1A202C", pad=8)

    # Compact 2-column legend in clean lower-right empty zone
    ax.legend(
        loc="lower right", ncol=2, columnspacing=0.75, handlelength=1.6, handletextpad=0.4,
        frameon=True, facecolor="#FFFFFF", framealpha=0.95, edgecolor="#CBD5E0",
        fontsize=7.0, borderpad=0.38
    )

    # Inset: Layer-0 Input Gradient L2 Norm strictly in pure white sky above all curves
    gdiag = tc["rms_mechanistic_27b"]["layer0_gradient_diagnostics"]
    ins = ax.inset_axes([0.11, 0.65, 0.43, 0.27])
    ins.set_facecolor("#F8FAFC")
    for sp in ins.spines.values():
        sp.set_edgecolor("#CBD5E0")
        sp.set_linewidth(0.75)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    gvals = [
        gdiag["audio_naive_text_rms"]["input_grad_l2"],
        gdiag["audio_visual_rms"]["input_grad_l2"],
        gdiag["audio_ctc_bridge"]["input_grad_l2"],
    ]
    gcols = [P_AMBER, P_TEAL, P_SLATE]
    ins.bar([0, 1, 2], gvals, width=0.54, color=gcols, edgecolor="#2D3748", lw=0.55, zorder=3)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["Naive", "VisRMS", "CTC"], fontsize=6.8, color="#2D3748")
    ins.set_ylim(0, 1060)
    ins.set_yticks([0, 400, 800])
    ins.tick_params(axis="y", labelsize=6.5, length=2.2, colors="#4A5568")
    ins.tick_params(axis="x", length=0, pad=2.0)
    ins.grid(True, axis="y", ls=":", lw=0.5, color="#CBD5E0", zorder=0)
    ins.set_title("L0 Grad L2 (16.8x drop)", fontsize=6.8, fontweight="bold", color="#2D3748", pad=2.5)
    ins.text(0, gvals[0] + 30, "776", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=P_AMBER)
    ins.text(1, gvals[1] + 30, "44", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=P_TEAL)
    ins.text(2, gvals[2] + 30, "46", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=P_SLATE)

    # --------------------------------------------------------------------------
    # Panel (b): Downward Dynamic Depth Pareto (3-Seed Mean +/- Std Ribbon + Native Star)
    # --------------------------------------------------------------------------
    ax = axes[1]
    d9 = [8, 12, 16, 20, 24, 32]
    d27 = [16, 24, 32, 40, 48, 64]
    ms9 = np.array([p3["depth_sweep_9b"][f"L{d}"]["latency"]["llm_ms"] for d in d9])
    f19 = np.array([p3["depth_sweep_9b"][f"L{d}"]["metrics"]["tau_0.50"]["preempt_f1_pct"] for d in d9])
    sd9 = np.array([p3["depth_sweep_9b"][f"L{d}"]["metrics"]["tau_0.50"]["preempt_f1_std"] for d in d9])
    ms27 = np.array([p3["depth_sweep_27b"][f"L{d}"]["latency"]["llm_ms"] for d in d27])
    f127 = np.array([p3["depth_sweep_27b"][f"L{d}"]["metrics"]["tau_0.50"]["preempt_f1_pct"] for d in d27])
    sd27 = np.array([p3["depth_sweep_27b"][f"L{d}"]["metrics"]["tau_0.50"]["preempt_f1_std"] for d in d27])

    # Soft +/- 1 std confidence ribbons (clean, zero errorbar cap clutter)
    ax.fill_between(ms9, f19 - sd9, f19 + sd9, color=P_TEAL, alpha=0.16, zorder=2)
    ax.fill_between(ms27, f127 - sd27, f127 + sd27, color=P_SLATE, alpha=0.16, zorder=2)

    ax.plot(ms9, f19, "-o", color=P_TEAL, lw=2.0, ms=5.0, markeredgecolor="white", markeredgewidth=0.7,
            label="9B Probe (L8-L32)", zorder=4)
    ax.plot(ms27, f127, "--s", color=P_SLATE, lw=2.0, ms=4.8, markeredgecolor="white", markeredgewidth=0.7,
            label="27B Probe (L16-L64)", zorder=4)

    # Deployed end-to-end 27B L32 head star
    nat27 = p3["native_head_27b"]["metrics"]["tau_0.50"]["preempt_f1_pct"]
    ax.scatter([ms27[2]], [nat27], marker="*", s=115, color=P_AMBER, edgecolor="#1A202C", lw=0.65,
               label="Deployed 27B L32 (83.0%)", zorder=6)

    # Highlight chosen knees (9B L20 & 27B L32) with crisp open rings
    ax.scatter([ms9[3]], [f19[3]], s=95, facecolors="none", edgecolors=P_AMBER, lw=1.6, zorder=5)
    ax.scatter([ms27[2]], [f127[2]], s=95, facecolors="none", edgecolors=P_AMBER, lw=1.6, zorder=5)

    # Non-overlapping annotations placed strictly in open whitespace
    ax.annotate("9B L20 (36.5 Hz)\n80.6% F1", xy=(ms9[3] - 0.8, f19[3] + 0.9), xytext=(5.5, 86.2),
                arrowprops=dict(arrowstyle="-|>", color=P_TEAL, lw=1.0, connectionstyle="arc3,rad=-0.12"),
                fontsize=7.6, fontweight="bold", color="#136F58")
    ax.annotate("Deployed L32: 83.0%", xy=(ms27[2] + 1.2, nat27 + 0.6), xytext=(55.5, 87.2),
                arrowprops=dict(arrowstyle="-|>", color=P_AMBER, lw=1.0, connectionstyle="arc3,rad=0.12"),
                fontsize=7.5, fontweight="bold", color="#B85316")
    ax.annotate("27B L32 (22.5 Hz)\n+3.9 pp vs L64", xy=(ms27[2] + 0.8, f127[2] - 1.2), xytext=(41.5, 64.2),
                arrowprops=dict(arrowstyle="-|>", color=P_SLATE, lw=1.0, connectionstyle="arc3,rad=-0.08"),
                fontsize=7.5, fontweight="bold", color=P_SLATE)
    ax.annotate("L64\n74.6%", xy=(ms27[-1], f127[-1] - 1.2), xytext=(93.0, 65.2),
                arrowprops=dict(arrowstyle="-|>", color=P_GREY, lw=0.85),
                fontsize=7.4, color="#4A5568", ha="center")

    ax.set_xlabel("Fast Exit LLM Latency (ms, lower is faster)", labelpad=4)
    ax.set_ylabel("Preemption F1 (%, tau=0.50)", labelpad=4)
    ax.set_xlim(3, 103)
    ax.set_ylim(47, 93)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_title("(b) Downward Early-Exit Pareto", fontweight="bold", color="#1A202C", pad=8)
    ax.legend(
        loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.95,
        edgecolor="#CBD5E0", fontsize=7.3, borderpad=0.42, handlelength=1.8
    )

    # --------------------------------------------------------------------------
    # Panel (c): Log-Scale O(1) Tiered-KV Memory (Controlled 10-600f + Live 5090)
    # --------------------------------------------------------------------------
    ax = axes[2]
    frames = np.array([10, 50, 100, 200, 300, 600])
    unb_27b_mb = np.array([243.75, 563.75, 963.75, 1763.75, 2563.75, 4963.75])
    tier_27b_mb = np.array([227.75, 227.75, 227.75, 227.75, 227.75, 227.75])
    tier_9b_mb = np.full_like(frames, 89.5, dtype=float)

    # Live 1x RTX 5090 real-robot zone (800 - 1,328 frames)
    live_f = np.array([800, 1328])
    live_unb_mb = np.array([3174.4, 5427.2])   # 3.1 GB - 5.3 GB naive KV
    live_tier_mb = np.array([19.9, 22.1])      # 19.9 - 22.1 MB flat O(1)

    # Soft zone shading & symmetric regime headers (Controlled B200 vs Live 9B RTX 5090)
    ax.axvspan(700, 1440, color="#EEF9F5", alpha=0.55, zorder=0)
    ax.axvline(700, color="#94A3B8", ls=":", lw=1.0, zorder=1)
    ax.text(335, 11800, "Total State (KV+Rec.)", ha="center", va="top",
            fontsize=6.9, fontweight="bold", color="#4A5568")
    ax.text(1070, 11800, "Live 9B KV-Only (5090)", ha="center", va="top",
            fontsize=6.9, fontweight="bold", color="#136F58")

    # Controlled curves (10..600f)
    ax.fill_between(frames, tier_27b_mb, unb_27b_mb, color=P_AMBER, alpha=0.07, zorder=1)
    ax.plot(frames, unb_27b_mb, "-o", color=P_AMBER, lw=2.0, ms=4.3, markeredgecolor="white", markeredgewidth=0.6,
            label="Unbounded O(T)", zorder=4)
    ax.plot(frames, tier_27b_mb, "--s", color=P_SLATE, lw=2.0, ms=4.2, markeredgecolor="white", markeredgewidth=0.6,
            label="27B Tiered O(1)", zorder=4)
    ax.plot(frames, tier_9b_mb, "-.^", color=P_TEAL, lw=1.85, ms=4.1, markeredgecolor="white", markeredgewidth=0.55,
            label="9B Tiered O(1)", zorder=4)

    # Live RTX 5090 curves (800..1328f)
    ax.fill_between(live_f, live_tier_mb, live_unb_mb, color=P_TEAL, alpha=0.10, zorder=1)
    ax.plot(live_f, live_unb_mb, "-o", color=P_AMBER, lw=2.0, ms=4.3, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
    ax.plot(live_f, live_tier_mb, "-D", color="#136F58", lw=2.0, ms=4.3, markeredgecolor="white", markeredgewidth=0.6,
            label="Live 9B O(1)", zorder=5)

    # Disambiguate 27B vs 9B Unbounded O(T) curves cleanly inline
    ax.text(255, 3600, "27B O(T)", ha="center", va="bottom",
            fontsize=6.7, fontweight="bold", color="#B85316")
    ax.text(1040, 2650, "9B O(T)", ha="center", va="top",
            fontsize=6.7, fontweight="bold", color="#B85316")

    # Crisp vertical compression arrows at 600f (21.8x total / 60.2x KV) and 1328f (246x KV-only)
    ax.annotate("", xy=(600, 265), xytext=(600, 4250),
                arrowprops=dict(arrowstyle="<->", color=P_SLATE, lw=1.15))
    ax.text(565, 1020, "21.8x total\n(228 MB)", ha="right", va="center",
            fontsize=6.8, fontweight="bold", color=P_SLATE,
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#90CDF4", lw=0.75, alpha=0.95))

    ax.annotate("", xy=(1328, 28), xytext=(1328, 4550),
                arrowprops=dict(arrowstyle="<->", color="#136F58", lw=1.25))
    ax.text(1290, 340, "246x KV\n(22 MB)", ha="right", va="center",
            fontsize=6.9, fontweight="bold", color="#136F58",
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#81C7B2", lw=0.8, alpha=0.95))

    ax.set_yscale("log")
    ax.set_xlim(-35, 1440)
    ax.set_ylim(4.6, 16500)
    ax.set_xticks([0, 300, 600, 900, 1200])
    ax.set_yticks([20, 100, 500, 2048, 6144])
    ax.set_yticklabels(["20 MB", "100 MB", "500 MB", "2 GB", "6 GB"])
    ax.minorticks_off()
    ax.set_xlabel("Visual Stream Length (Frames)", labelpad=4)
    ax.set_ylabel("Active State VRAM (log)", labelpad=4)
    ax.set_title("(c) O(1) Tiered-KV Memory", fontweight="bold", color="#1A202C", pad=8)

    # Legend cleanly in dedicated bottom band (5..14 MB — 100% below Live 9B O(1) at 20 MB!)
    ax.legend(
        loc="lower center", ncol=2, columnspacing=0.85, handlelength=1.45, handletextpad=0.35,
        frameon=True, facecolor="#FFFFFF", framealpha=0.96, edgecolor="#CBD5E0",
        fontsize=6.6, borderpad=0.35
    )

    plt.tight_layout(pad=0.55, w_pad=1.6)
    fig.savefig(out_dir / "fig3_results_panel.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_results_panel.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication Figures 1-3 from verified JSON results.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory of verified JSON artifacts.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for generated PDF/PNG figures.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(args.out_dir)
    make_fig2(args.out_dir)
    make_fig3(args.results_dir, args.out_dir)
    print(f"ALL_FIGURES_GENERATED_OK -> {args.out_dir}")


if __name__ == "__main__":
    main()
