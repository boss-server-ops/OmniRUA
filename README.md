<div align="center">

# OmniRUA

### A Unified Model for Real-Time and Full-Duplex Robot-Use Agents

**Yixiang Zhu**<sup>1,2</sup>, **Chenxi Xu**<sup>1</sup>, **Jiangtao Xu**<sup>2</sup>, **Yonghan Jiang**<sup>2</sup>, **Ruilong Wu**<sup>1</sup>, **Yusong Hu**<sup>2</sup>, **Xinyu Chen**<sup>1</sup>

<sup>1</sup>The Hong Kong University of Science and Technology (Guangzhou) &nbsp;&middot;&nbsp; <sup>2</sup>OneRobotics

[![arXiv:2612.45239](https://img.shields.io/badge/arXiv-2612.45239-b31b1b.svg)](https://arxiv.org/abs/2612.45239)
[![Project Page](https://img.shields.io/badge/Project%20Page-OmniRUA--Page-1f514c.svg)](https://boss-server-ops.github.io/OmniRUA-Page/)
[![Hugging Face 9B](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-OmniRUA--9B-b07c06.svg)](https://huggingface.co/heart666888/OmniRUA-9B)
[![Hugging Face 27B](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-OmniRUA--27B-b07c06.svg)](https://huggingface.co/heart666888/OmniRUA-27B)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-1f514c.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2c5b78.svg)](pyproject.toml)


[**Paper (arXiv)**](https://arxiv.org/abs/2612.45239) &middot; [**Project Page**](https://boss-server-ops.github.io/OmniRUA-Page/) &middot; [**Real-Robot Demos**](#real-robot-full-duplex-demos-10-uncut-1-rtx-5090) &middot; [**Models (HF)**](https://huggingface.co/heart666888/OmniRUA-9B) &middot; [**Architecture**](#architecture--three-state-invariants) &middot; [**Results**](#key-verified-results)

</div>

---

## Overview

**OmniRUA** unifies **21–36 Hz continuous visual monitoring**, **native 16 kHz bilingual (English + Mandarin) full-duplex speech with 9–10 ms wakeup gating and zero external ASR**, and **full-depth executable manipulation planning** inside a **single hybrid Gated DeltaNet + Full-Attention Vision-Language Model** (9B & 27B) running on **one consumer GPU (1× RTX 5090)**.

Conventional multimodal and omni-modal foundation models operate in a stop-and-wait, half-duplex cycle—or cascade separate ASR, low-rate monitor, and planner models across multiple GPUs. Multi-model pipelines split internal state, suffer 500 ms blind gaps and 1.15–1.69 s replanning stalls, propagate discrete ASR transcription errors under motor noise, and incur unbounded $O(T)$ KV cache growth. **OmniRUA** lifts one hybrid backbone directly into continuous physical time via three verifiable **state invariants**:

<p align="center">
  <img src="assets/fig1_motivated_timeline.png" alt="Stop-and-Wait and Multi-Model Pipeline vs. OmniRUA Continuous-Time Single Backbone" width="98%"/><br/>
  <sub><em>Figure 1: Stop-and-Wait &amp; Multi-Model Pipelines vs. OmniRUA continuous-time single backbone — eliminating 500 ms blind gaps, replanning handoff stalls, external ASR errors, and linear O(T) KV growth.</em></sub>
</p>

---

## Real-Robot Full-Duplex Demos (1.0× Uncut, 1× RTX 5090)

All six physical-robot demonstrations run live on a **single RTX 5090** with **zero external ASR** and **1.0× uncut wall-clock playback**. Click any thumbnail below to open the full 1.0× MP4, or watch all six side-by-side with inline players on the **[OmniRUA Project Page](https://boss-server-ops.github.io/OmniRUA-Page/#demos)**.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo1_barista_1x.mp4">
        <img src="assets/demos/demo1_poster.jpg" alt="Demo 1: Barista Mid-Change &amp; Full-Session Memory" width="100%"/>
      </a><br/>
      <strong>Demo 1 &middot; Barista Mid-Change &amp; Full-Session Memory</strong> (<code>1.0&times;</code> &middot; <code>81.4 s</code>)<br/>
      <sub>Mid-task order redirection and full-session visual memory recall inside one unified single-GPU backbone &middot; <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo1_barista_1x.mp4"><strong>&blacktriangleright; Watch 1.0&times; MP4</strong></a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo2_scoop_1x.mp4">
        <img src="assets/demos/demo2_poster.jpg" alt="Demo 2: Triple Full-Duplex Coffee Scooping" width="100%"/>
      </a><br/>
      <strong>Demo 2 &middot; Triple Full-Duplex Coffee Scooping</strong> (<code>1.0&times;</code> &middot; <code>27.5 s</code>)<br/>
      <sub>Three consecutive mid-air interruptions and reversals with 57&ndash;73 ms stops, zero spills, and 0/376 false stops &middot; <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo2_scoop_1x.mp4"><strong>&blacktriangleright; Watch 1.0&times; MP4</strong></a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo3_sort_1x.mp4">
        <img src="assets/demos/demo3_poster.jpg" alt="Demo 3: 5-Block Live Rule-Switch Sorting" width="100%"/>
      </a><br/>
      <strong>Demo 3 &middot; 5-Block Live Rule-Switch Sorting</strong> (<code>1.0&times;</code> &middot; <code>35.5 s</code>)<br/>
      <sub>Mid-execution sorting rule change across five blocks with 72 ms voice preemption, 0.44 s replanning, and 0/195 FP &middot; <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo3_sort_1x.mp4"><strong>&blacktriangleright; Watch 1.0&times; MP4</strong></a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo4_dishwasher_1x.mp4">
        <img src="assets/demos/demo4_poster.jpg" alt="Demo 4: 6-Stage Dishwasher Full-Duplex Loading" width="100%"/>
      </a><br/>
      <strong>Demo 4 &middot; 6-Stage Dishwasher Full-Duplex Loading</strong> (<code>1.0&times;</code> &middot; <code>84.5 s</code>)<br/>
      <sub>Rack pull, mid-air voice override, bowl &amp; plate placement, and push-in with smooth 100 Hz S-curve control &middot; <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo4_dishwasher_1x.mp4"><strong>&blacktriangleright; Watch 1.0&times; MP4</strong></a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo5_chess_1x.mp4">
        <img src="assets/demos/demo5_poster.jpg" alt="Demo 5: Live-Mic Chinese Chess Full-Duplex" width="100%"/>
      </a><br/>
      <strong>Demo 5 &middot; Live-Mic Chinese Chess Full-Duplex</strong> (<code>1.0&times;</code> &middot; <code>43.4 s</code> &middot; &#128266; <strong>Live Audio</strong>)<br/>
      <sub>Authentic wireless-mic speech with zero Whisper ASR, 72.9 ms E-stop, and zero-name cross-turn piece recall &middot; <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo5_chess_1x.mp4"><strong>&blacktriangleright; Watch 1.0&times; MP4</strong></a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo6_drawer_1x.mp4">
        <img src="assets/demos/demo6_poster.jpg" alt="Demo 6: Dual-Drawer Memory &amp; Mid-Air Swap" width="100%"/>
      </a><br/>
      <strong>Demo 6 &middot; Dual-Drawer Memory &amp; Mid-Air Swap</strong> (<code>1.0&times;</code> &middot; <code>100.2 s</code> &middot; &#128266; <strong>Live Audio</strong>)<br/>
      <sub>Four-item dual-drawer stowing, blind cross-turn visual memory retrieval, and live voice-triggered mid-air swap &middot; <a href="https://boss-server-ops.github.io/OmniRUA-Page/assets/videos/demo6_drawer_1x.mp4"><strong>&blacktriangleright; Watch 1.0&times; MP4</strong></a></sub>
    </td>
  </tr>
</table>

---

## Architecture & Three State Invariants

<p align="center">
  <img src="assets/fig2_architecture.png" alt="OmniRUA Continuous-Time Full-Duplex Architecture" width="98%"/><br/>
  <sub><em>Figure 2: OmniRUA unified architecture organized by three state invariants — Manifold Invariance (CTCAudioBridge + token-gated AudioExpertLoRA), Depth-Cache Exactness (Fast Exit + async Lazy KV Backfill), and Bounded Interruptibility (O(1) Tiered-KV Memory + Interrupt KV Rollback).</em></sub>
</p>

### Core Subsystems

1. **Invariant 1 — Manifold Invariance (`CTCAudioBridge` + Token-Gated `AudioExpertLoRA`)** (`uniduplex/audio_bridge.py`)
   - Diagnoses and resolves the **50.9×** visual-to-text Layer-0 RMS mismatch (`0.6982` vs. `0.0137`) that otherwise causes a **17.7×** Layer-0 gradient explosion (`775.90` vs. `43.81`) and collapses Layer-64 activations (`4.23` vs. `7.55`).
   - Projects 16 kHz speech onto the frozen vocabulary manifold (`E_vocab`) plus RMS-matched acoustic residuals (`r_ac(t)`), cutting Layer-0 gradient norm **16.8×** (`46.29`) and tracking native text activations to within **0.3%** at L64 (`7.57` vs. `7.55`).
   - Token-gated `AudioExpertLoRA` ($m=0$ on non-audio tokens) guarantees bit-exact **`0.000000`** visual drift (**`0/1,050`** RoboDojo-42 regression) while probing 0.5 s audio chunks in **8.66–8.85 ms** (**4.4×** faster than `Whisper-large-v3-turbo`, **`0/100`** noise FPR).

2. **Invariant 2 — Depth-Cache Exactness (Fast Exit + Async Lazy KV Backfill)** (`uniduplex/visual_delta.py`, `uniduplex/engine.py`, `uniduplex/stateful_deltanet.py`)
   - Exits routine frames early at intermediate layer `L20/32` (9B, **36.5 Hz**) or `L32/64` (27B, **22.5 Hz**), fused with patch-wise **Spatial Top-8** visual deltas ($\|F_t - F_{t-1}\|_2$, $\|F_t - F_0\|_2$) and `[EXEC_STATE]` telemetry.
   - Eliminates upper-layer **KV holes** (which otherwise drop multi-turn recall to `0.0%`) by running asynchronous **Lazy KV Backfill** over layers `(L_exit+1)..L` during ~20 ms inter-frame idle slack on a secondary CUDA stream synchronized by `cuda.Event` (`0.01–0.05 ms`), delivering **100.0%** exact recall and **3.81×** (9B: `50.2` vs. `191.1 ms`) / **5.75×** (27B: `96.8` vs. `556.2 ms`) foreground escalation speedup at 8,192 tokens.

3. **Invariant 3 — Bounded Interruptibility ($O(1)$ Tiered-KV Memory + Interrupt KV Rollback)** (`uniduplex/memory.py`)
   - Partitions Full-Attention KV slots into **Pinned Episodic Memory** ($M_{\text{ep}}$, Frame-0 & rules) plus an 8-frame rolling sensory window ($W=8$), evicting calm `Silent` frames while Gated DeltaNet (75% of layers) retains $O(1)$ recurrent state.
   - Holds 27B total active state strictly flat at **227.75 MB** (`80.0 MB` KV + `147.75 MB` DeltaNet) vs. `4,963.75 MB` unbounded over 600 frames (**21.8×** total / **60.2×** KV compression), and **19.9–22.1 MB** (**139×–268×** KV compression) across 800–1,328 live RTX 5090 frames.
   - Upon mid-sentence interruption, **Interrupt KV Rollback** truncates unspoken generated tokens back to `t_spoken` and appends `<interrupted/>`, cutting post-interruption hallucination from **87.5%** (9B) / **100.0%** (27B) to **0.0%**.

---

## Key Verified Results

<p align="center">
  <img src="assets/fig3_results_panel.png" alt="OmniRUA Quantitative Ablations and Memory Scaling" width="98%"/><br/>
  <sub><em>Figure 3: (a) 5-way native 16 kHz audio bridge ablation; (b) flat O(1) Tiered-KV VRAM scaling vs. linear unbounded KV; (c) controlled upward latent looping ablation on N=96 unseen tasks.</em></sub>
</p>

### 1. Bilingual Streaming Audio Suite (Table 1, $\tau=0.50$)

| System | Gate / ASR ↓ | VRAM (GB) ↓ | EN Clean WER ↓ | EN Clean F1 ↑ | EN 10 dB F1 ↑ | ZH 10 dB KW/FPR | XQ Clean KW/FPR | XQ 10 dB KW/FPR | Noise FPR ↓ | Visual Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Whisper-large-v3-turbo → 27B | 38.21 ms | 52.47 | **4.07%** | 89.52% | 72.60% | 90.0% / 0.0% | 81.25% / 0.0% | 81.25% / 0.0% | — | 0 (external) |
| Qwen2.5-Omni-7B (Zero-Shot) | — | **16.65** | 8.84% | 0.00% | 0.00% | — | — | — | — | N/A |
| OmniRUA-9B Bilingual (BF16) | 8.85 ms | 20.02 | 11.25% | 84.95% | 84.58% | 85.0% / 0.0% | 75.00% / 0.0% | 62.50% / 0.0% | **0/100** | **0.000000** |
| OmniRUA-27B Bilingual (BF16) | **8.66 ms** | 53.76 | 8.26% | **93.18%** | **94.16%** | **95.0% / 0.0%** | **100.0% / 6.25%** | **84.38% / 0.0%** | **0/100** | **0.000000** |

### 2. Controlled 5-Way Native Audio Bridge Dissection (Identical 27B + 648M Encoder)

| Audio Architecture | EN Clean WER ↓ | ZH Clean CER ↓ | EN 5 dB WER ↓ | ZH 5 dB CER ↓ | Robot F1 ($N=26$) ↑ | Gain vs. Cascade |
|---|---:|---:|---:|---:|---:|---:|
| 1. Naive Continuous Projector (No CTC) | ~100% | ~100% | — | — | 28.20% | Collapsed |
| 2. Pure CTC Greedy Decode (0 LLM) | 20.68% | 20.84% | 30.03% | 31.81% | — | No LLM reasoning |
| 3. Discrete CTC-Text Cascade (`argmax -> 27B`) | 17.79% | 19.76% | 26.54% | 32.97% | 67.57% | Baseline cascade |
| 4. `CTCAudioBridge` Soft-Lexical Only ($r_{\text{ac}}=0$) | 14.53% | **15.87%** | 24.19% | 27.87% | 84.31% | +16.74 pp |
| 5. Full `CTCAudioBridge` (SoftLex + Acoustic Res.) | **14.41%** | 16.54% | **22.22%** | **26.97%** | **97.53%** | **+29.96 pp** |

### 3. Systems Invariants, Dynamic Depth & Single-GPU Precision Audit

- **Lazy KV Backfill (Table 2, $T_{\text{ctx}}=8,192$, H20F):** Eliminates KV holes (`0.0%` → **`100.0%`** multi-turn recall) with **`3.81×`** speedup on 9B (`50.2` vs. `191.1 ms`) and **`5.75×`** on 27B (`96.8` vs. `556.2 ms`).
- **Tiered-KV & Interrupt KV Rollback (Table 2):** Flat **`227.75 MB`** total active state on 27B at 600 frames (**`21.8×`** total / **`60.2×`** KV vs. `4,963.75 MB` unbounded); **`100.0%`** 300-frame rule recall vs. `0.0%` sliding window only (`3.03×` faster on 9B, `2.00×` on 27B); post-interruption hallucination drops from **`87.5%` / `100.0%`** to **`0.0%`**.
- **Asymmetric Dynamic Depth (Table 4 & 3-Seed Sweep):** Downward Fast Exit wins (`9B L20` captures `98.5%` of full F1 at `1.61×` speed / `36.5 Hz`; `27B L32/L40` beat full `L64` by `+3.90` to `+5.69 pp` F1 at `1.67–2.12×` speed), whereas clean-teacher upward looping peaks modestly at $K=2$ (`84.38%` AST, `+2.09 pp`) before reversing at $K=3$ (`80.21%`) — justifying Fast Exit downward + single-pass $K=1$ Deep Pass.
- **Single-GPU Precision Audit (Table 3, $T=0.6$, $N=96$):** W4-NF4 lifts AST closure (`82.3–90.6%` → `96.9–99.0%`) by breaking coordinate loops, but coarsens motion programs (`10.72 → 7.03` calls on 9B; `9.00 → 6.21` on 27B) with only `35.5%–41.9%` SoM ID agreement vs. BF16. We therefore deploy native **9B BF16** (`20.8–20.9 GB`) on 1× RTX 5090 for precision manipulation and reserve **27B W4-NF4** (`19.95 GB`) for speech-heavy closed-loop tasks.
- **Closed-Loop Sim & Real 1.0× Robotics (1× RTX 5090, Zero External ASR):**
  - **Real 6-DoF Piper Arm (3 Uncut 1.0× Tasks + Xiangqi Pilot, 9B BF16):** **5-Block Sort** (`53.9 s`, `5/5` pure, `72.0 ms` stop, `0.44 s` S2, `0/195` FP), **Coffee Scoop + Reversal** (`49.2 s`, `57–73 ms` stops, `0` spill, `0/376` FP), **Dishwasher Load** (`49.4 s`, `2/2` Attempt-1, `84.8 ms` stop, `0.77 s` S2), and **Xiangqi** (`30–32 Hz` FE, `0.40–0.48 s` Frame-0 recall, `19.9–22.1 MB` flat KV over `800–1,328` frames).
  - **LIBERO-Live Unseen (4 Tasks, 22 Episodes):** Single-GPU 9B records **`0/1,922 (0.00%)`** false stops, beats a 2-GPU 2 Hz dual-system 9B stack by **`+25.0 pp`**, and matches a 35B 2-GPU stack on static, barge-in, and chat (`100%`).
  - **RoboDojo-42 Zero-Shot Transfer (`1,050` calls):** **`0/1,050 (0.00%)`** 2-frame static FPR and **`100.0%`** barge-in & chat accuracy on both 9B and 27B (`0.000000` visual drift).

---

## Quickstart

### Installation

```bash
pip install -e .
# Recommended: 5-6x faster Qwen3.5 Gated DeltaNet kernels on RTX 5090 / Hopper / Blackwell
pip install -e ".[fast]"
# Optional: 4-bit NF4 support for single-GPU 27B serving
pip install -e ".[quant]"
# Optional: dev & unit tests
pip install -e ".[dev]"
```

> For single-GPU real-robot deployment (VRAM table, `flash-linear-attention` setup, homophone guard flags, and closed-loop examples), see **[`docs/REAL_ROBOT_GUIDE.md`](docs/REAL_ROBOT_GUIDE.md)**.

### Download Pretrained Weights & Launch the Single-Model Full-Duplex Server

Both Hugging Face checkpoints bundle the `648M` streaming audio encoder inside `audio_tower/` alongside the hybrid VLM backbone and `ee16_loop_heads.pt`:

- **OmniRUA-9B** (Native BF16, ~20.8 GB VRAM on 1× RTX 5090): [`heart666888/OmniRUA-9B`](https://huggingface.co/heart666888/OmniRUA-9B)
- **OmniRUA-27B** (4-bit NF4, ~19.95 GB VRAM on 1× RTX 5090): [`heart666888/OmniRUA-27B`](https://huggingface.co/heart666888/OmniRUA-27B)

> Note: The Python package namespace remains `uniduplex` (`python -m uniduplex.server` / `uniduplex-serve`) for backward compatibility with existing checkpoints and scripts.

```bash
# 1. Download checkpoint (includes bundled audio_tower/)
huggingface-cli download heart666888/OmniRUA-9B --local-dir ./OmniRUA-9B

# 2. Launch OmniRUA-9B (Native BF16, ~20.8 GB VRAM on 1x RTX 5090)
python -m uniduplex.server \
  --ckpt-dir ./OmniRUA-9B \
  --audio-tower-dir ./OmniRUA-9B/audio_tower \
  --quant bf16 \
  --host 127.0.0.1 \
  --port 7065

# Or launch OmniRUA-27B (4-bit NF4, ~19.95 GB VRAM on 1x RTX 5090)
huggingface-cli download heart666888/OmniRUA-27B --local-dir ./OmniRUA-27B
python -m uniduplex.server \
  --ckpt-dir ./OmniRUA-27B \
  --audio-tower-dir ./OmniRUA-27B/audio_tower \
  --quant nf4 \
  --host 127.0.0.1 \
  --port 7065
```

Or configure via environment variables:

```bash
export UNIDUPLEX_CKPT_DIR=/path/to/OmniRUA-9B
export UNIDUPLEX_AUDIO_TOWER_DIR=/path/to/qwen3_omni_audio_tower
export UNIDUPLEX_QUANT=bf16
export UNIDUPLEX_S2_MAX_VISUAL_FRAMES=8  # Bounded O(1) S2 multi-turn visual history cap
uniduplex-serve --host 127.0.0.1 --port 7065
```

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Model precision, exit layer, active modules, and GPU VRAM telemetry |
| `/visual_shadow` | `POST` | Fast Exit + Spatial Top-8 visual monitoring tick (30–36 Hz on 9B) |
| `/visual_zeroshot_check` | `POST` | Fused Fast Exit + Lazy Backfill upper-half zero-shot visual gripper/drop verification |
| `/visual_ground` | `POST` | Zero-shot normalized `[0..1000]` 2D object localization |
| `/session/turn` | `POST` | Full-duplex audio (`wav_b64`) or text (`text`) turn (wakeup/early-exit gate + visual-grounded Deep Pass + Tier-1 memory) |
| `/session/turn_stream` | `POST` | Single-RTT SSE audio (`wav_b64`) or text (`text`) turn: emits leading `event: fast_gate` (~11 ms, audio only) -> `event: gate` (~60 ms) -> `event: reply` -> `event: done` |
| `/audio/fast_gate` | `POST` | ~8–15 ms Stage-1 acoustic `fast_gate` + raw CTC probe (zero LLM forward) for 200 ms sliding-window mid-utterance barge-in |
| `/audio/native_plan` | `POST` | Single-pass continuous-audio planning: splices `CTCAudioBridge` embeddings (`ae`) directly into custom system/user prompts (`native_nolora`, `native_prefill_lora`, or `native_full`) with optional regex constraint |
| `/v1/constrained_plan` | `POST` | Low-latency non-thinking greedy multimodal planning & foreground visual-condition verification (`AudioExpertLoRA=False`, optional `xgrammar` regex) |
| `/session/event` | `POST` | Record silent frames, closed-loop events, or Interrupt KV Rollback truncation |
| `/session/reset` | `POST` | Reset Tiered-KV session state and Spatial Top-8 visual anchors |
| `/v1/chat/completions` | `POST` | OpenAI-compatible S2 multi-turn multimodal planner with $O(1)$ visual-frame eviction (`max_visual_frames=8`) and non-greedy sampling (`temperature=0.6, top_p=0.95` default on 9B BF16) |
| `/v1/models` | `GET` | OpenAI-compatible served model metadata |

### 1-Minute Smoke Test & Closed-Loop Examples

```bash
# Verify a running server with zero hardware
python examples/quickstart_client.py --base-url http://127.0.0.1:7065

# Run the hardware-free dual-thread full-duplex template offline
python examples/realtime_duplex_loop.py --mock

# Run the subsecond voice-triggered fast-path offline
python examples/subsecond_voice_loop.py --dry-run

# Run the hardware-agnostic streaming mic + 200 ms barge-in + visual-watcher client offline
python examples/live_mic_duplex_client.py --mock
```

### Reproducing Evaluation & Zero-GPU Paper Audit Verification

This repository is the **inference, real-robot deployment, and evaluation release** of OmniRUA. All evaluation & audit scripts, verified JSON artifacts (`experiments/results/`), and figure scripts are documented in **[`experiments/README.md`](experiments/README.md)**. Verify every major table & audit claim on CPU in `< 1 s`:

```bash
python experiments/verify_paper_numbers.py
```

### Run Unit Tests

```bash
pytest
```

---

## Repository Structure

```text
OmniRUA/
├── assets/                     # Publication architecture & ablation figures
├── docs/
│   └── REAL_ROBOT_GUIDE.md     # Single-GPU real-robot deployment & tuning guide
├── examples/
│   ├── quickstart_client.py       # 1-minute zero-hardware 5-endpoint smoke test
│   ├── mic_vad_feeder.py          # Zero-dep ALSA 48k->16k anti-aliased & sounddevice RMS-VAD feeders
│   ├── live_mic_duplex_client.py  # Hardware-agnostic 200 ms barge-in, /audio/native_plan & visual-condition watcher
│   ├── realtime_duplex_loop.py    # Dual-thread RobotAdapter + SSE + visual_rejected recovery + --mic
│   └── subsecond_voice_loop.py    # Subsecond voice loop + Top8VDeltaSceneCache
├── experiments/
│   ├── README.md               # Paper-to-code evaluation & verification matrix (Tables 1-4, Figs. 1-3)
│   ├── verify_paper_numbers.py # Zero-GPU verifier asserting all paper & audit JSON numbers
│   ├── make_figures.py         # Publication vector PDF/PNG generator
│   ├── exp_*.py                # Inference, latency, memory-ledger & baseline evaluation scripts
│   └── results/                # Verified paper & audit JSON artifacts
├── uniduplex/
│   ├── audio_bridge.py         # CTCAudioBridge, AudioExpertLoRAWrapper, WAV decoder
│   ├── visual_delta.py         # SpatialTop8VisualDelta tracker
│   ├── memory.py               # O(1) TieredKVMemory, Interrupt KV Rollback & S2 compaction
│   ├── p_keyframe_head.py      # Optional parallel p_keyframe residual gate head
│   ├── stateful_deltanet.py    # Stateful multi-token Qwen3_5GatedDeltaNet continuation patch
│   ├── engine.py               # Unified Fast Exit, Lazy Backfill, SSE streaming & S2 chat
│   └── server.py               # FastAPI server CLI + SSE + OpenAI /v1/chat/completions
├── tests/
│   ├── test_core_modules.py    # CPU unit tests for core architectural invariants
│   ├── test_p0_fixes.py        # CPU unit tests for grounding, GUI guardrail & S2 compaction
│   ├── test_plug_and_play.py   # CPU unit tests for SSE streaming, homophone guard & examples
│   ├── test_fast_gate_sse.py   # CPU unit tests for leading ~11 ms fast_gate SSE & zero duplicate forward
│   ├── test_reproducibility.py    # CPU unit tests for stateful_deltanet & verify_paper_numbers
│   ├── test_duplex_and_vad.py     # CPU unit tests for dual-thread halt, visual_rejected recovery, VAD & heads_sha256
│   └── test_native_streaming_api.py # CPU unit tests for /audio/fast_gate, /audio/native_plan, /v1/constrained_plan & live_mic_duplex_client
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Citation

```bibtex
@misc{zhu2026omnirua,
  title         = {OmniRUA: A Unified Model for Real-Time and Full-Duplex Robot-Use Agents},
  author        = {Zhu, Yixiang and Xu, Chenxi and Xu, Jiangtao and Jiang, Yonghan and Wu, Ruilong and Hu, Yusong and Chen, Xinyu},
  year          = {2026},
  eprint        = {2612.45239},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45239}
}
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
