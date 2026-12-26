# OmniRUA Evaluation & Paper Audit Verification Suite

This repository is the **inference, real-robot deployment, and evaluation release** of **OmniRUA**. This directory provides:

- **Zero-GPU Paper Verifier (`experiments/verify_paper_numbers.py`)**: asserts every reported metric in **Tables 1–4** and **Appendix Audits C001–C006** directly from the shipped verified JSON artifacts in `experiments/results/` in `< 1 s` on CPU.
- **Publication Figure Generator (`experiments/make_figures.py`)**: regenerates vector PDF and high-DPI PNG figures from `experiments/results/`.
- **11 Inference & Evaluation Audit Scripts (`experiments/exp_*.py`)**: self-contained evaluation, latency, memory-ledger, quantization, and baseline comparison scripts (no training pipelines).

---

## 1. Zero-GPU Instant Verification (< 1 s on CPU)

Verify every paper table & audit invariant directly from the shipped verified JSON artifacts without a GPU:

```bash
# Verify all Tables 1-4 & Appendix C001-C006 assertions on CPU
python experiments/verify_paper_numbers.py

# Regenerate publication Figures 1-3 (PDF + PNG) from verified JSONs
python experiments/make_figures.py --results-dir experiments/results --out-dir experiments/figures
```

---

## 2. Shared Configuration (CLI Flags & Environment Variables)

Every evaluation script avoids hardcoded paths and reads locations from CLI flags or environment variables (run `python experiments/<script>.py --help` on CPU to inspect options):

| Env Var | CLI Flag | Purpose |
|---|---|---|
| `OMNIRUA_ROOT` | `--root` | Workspace root containing `ckpts/`, `data/`, and `evals/` |
| `OMNIRUA_CKPT_9B` | `--ckpt-9b` | OmniRUA-9B checkpoint directory |
| `OMNIRUA_CKPT_27B` | `--ckpt-27b` | OmniRUA-27B checkpoint directory |
| `OMNIRUA_AUDIO_TOWER` | `--audio-tower` | Bundled 648M streaming audio encoder directory (`./OmniRUA-9B/audio_tower`) |
| `OMNIRUA_DATA_DIR` | `--data-dir` | Evaluation datasets directory |
| `OMNIRUA_OUT_DIR` | `--output-dir` | Output directory for JSON results |

---

## 3. Paper-to-Code Evaluation & Verification Matrix

### Main Paper Tables & Figures

| Paper Ref | Description | Evaluation / Verification Path | Typical GPU / Time | Verified Artifact (`experiments/results/`) |
|---|---|---|---|---|
| **Table 1 / App. Table 5** | Native 16 kHz bilingual 10-split audio benchmarks, Whisper-turbo & Qwen2.5-Omni baselines | `exp_trackA_audio_baselines_b200.py`, `verify_paper_numbers.py` | 8× GPU (~15 min) / CPU `< 1 s` | `remedy_pack2_audio_v3b.json`, `trackA_audio_baselines_and_9b_27b.json` |
| **Table 1 (Timing/VRAM)** | Unified timing & VRAM breakdown (`FAST_AUD_GATE`, `AUDIO_EE`, Fast Exit) | `exp_v3b_audio_timing_vram.py` | 1–8× GPU (~2 min) | `v3b_audio_timing_vram.json` |
| **Table 2** | Bounded $O(1)$ Tiered-KV 300-frame episodic recall, Check-A scaling & Check-D barge-in hallucination rollback (`87.5%/100% -> 0%`) | `exp_trackB_functional_ablations_b200.py`, `exp_trackB_b3b4_fix_b200.py`, `exp_remedy_pack1_checkA_scaling.py` | 8× GPU (~12 min) | `trackB_functional_and_pareto.json`, `trackB_b3b4_fix.json` |
| **Table 3 / App. Table 14** | Fair 3-regime BF16 vs. W4-NF4 semantic-completeness, repetition-penalty Pareto & paired sample audit (`N=96`) | `exp_pack4_fair_audit_v3b.py`, `exp_remedy_pack4_pareto_reppen.py` | 8× GPU (~15 min) | `remedy_pack4_fair_audit.json`, `remedy_pack4_paired_samples.json` |
| **Table 4** | Clean-teacher 100%-AST upward test-time looping (`K=1,2,3`) + promotion gate verdict | Verified via `verify_paper_numbers.py` + artifact JSON | CPU `< 1 s` | `trackD_clean_teacher_loop_27b.json` |
| **Fig. 3a & Fig. 3b** | 64-layer activation RMS gap (`50.9×`), gradient flow & 3-seed 6-depth exit sweep | Verified via `verify_paper_numbers.py` + `make_figures.py` | CPU `< 5 s` | `trackC_depth_sweep_and_rms.json`, `remedy_pack3_depth_sweep_v2.json` |
| **Figs. 1–3 (Plotting)** | Vector PDF & high-DPI PNG publication figures | `make_figures.py` | CPU `< 5 s` | `trackC_depth_sweep_and_rms.json`, `remedy_pack3_depth_sweep_v2.json` |

### Rigorous Audits & Additional Ablations (Appendix C001–C006)

| Audit / Ablation | Description | Evaluation / Verification Path | Typical GPU / Time | Verified Artifact (`experiments/results/`) |
|---|---|---|---|---|
| **C001** | Concurrent interrupt-to-first-token timeline (`t0 -> t4` p50/p95: `111.8/118.8 ms` 9B, `196.1/250.1 ms` 27B) | `exp_audit_c126_v3b.py` | 8× GPU (~12 min) | `c001_concurrent_timeline_v3b.json` |
| **C002** | Stateful multi-token `Qwen3_5GatedDeltaNet` continuation fix (`uniduplex/stateful_deltanet.py`) restoring 100% Top-1/acc parity & `3.81×` (9B) / `5.75×` (27B) 8K speedup + 2-stream CUDA slack sweep | `exp_audit_c2_exact_parity_fix.py`, `exp_audit_c126_v3b.py` | 8× GPU (~5 min) | `c002_backfill_parity_and_slack.json` |
| **C003** | Pure-visual F1 & matched-FPR ablation (`Spatial Top-8` vs. `Global Mean` vs. `No-VDelta`) | Verified via `verify_paper_numbers.py` + artifact JSON | CPU `< 1 s` | `c003_vdelta_pure_visual_and_matched_fpr.json` |
| **C004** | Oracle human-transcript upper-bound control into 27B | `exp_audit_c4_oracle_v3b.py` | 8× GPU (~4 min) | `c004_oracle_transcript_control.json` |
| **C005** | Same-task 27B monitoring bidirectional depth (3-seed) & exact two-sided McNemar test on `N=96` | Verified via `verify_paper_numbers.py` + artifact JSON | CPU `< 1 s` | `c005_same_task_bidir_depth.json` |
| **C006** | Exact PyTorch-measured monotonic byte ledger across 10–1,328 frames (KV + DeltaNet recurrent + conv1d + rollback + backfill buffers) | `exp_audit_c126_v3b.py` | 1× GPU (~2 min) | `c006_exact_memory_ledger.json` |
| **Hysteresis & Wakeup** | Modality-split hysteresis & 2-layer acoustic wakeup filter ablation | `exp_v3b_hysteresis_and_wakeup_ablation.py` | 2× GPU (~4 min) | `v3b_hysteresis_and_wakeup_ablation.json` |
| **Keyframe Memory** | Learned `ParallelKeyframeHead` (`uniduplex/p_keyframe_head.py`) long-horizon 300-frame evaluation | Verified via `verify_paper_numbers.py` + artifact JSON | CPU `< 1 s` | `exp_keyframe_memory_eval.json` |

### Reusable Core Modules Extracted from Audits

- **`uniduplex/stateful_deltanet.py`**: Drop-in `install_stateful_deltanet_patch(model)` / `stateful_deltanet_context(model)` patching HuggingFace `Qwen3_5GatedDeltaNet` so multi-token continuations (`T_q > 1`) preserve both `conv_state` and `recurrent_state` across Check-A KV backfill.
- **`uniduplex/p_keyframe_head.py`**: Lightweight (`< 5.5 MB` BF16) parallel residual `p_keyframe` gate head.

---

## 4. Example Evaluation Launch Commands

```bash
export OMNIRUA_ROOT=/path/to/omnirua_workspace
export OMNIRUA_AUDIO_TOWER=./OmniRUA-9B/audio_tower

# Zero-GPU verification of all Tables 1-4 & Appendix C001-C006
python experiments/verify_paper_numbers.py

# C001 + C002 slack + C006 exact byte ledger
torchrun --nproc_per_node=8 experiments/exp_audit_c126_v3b.py "$OMNIRUA_AUDIO_TOWER"

# C002 stateful DeltaNet exact parity sweep (128..8192)
torchrun --nproc_per_node=8 experiments/exp_audit_c2_exact_parity_fix.py

# Modality-split hysteresis & 2-layer acoustic wakeup ablation
torchrun --nproc_per_node=2 experiments/exp_v3b_hysteresis_and_wakeup_ablation.py \
  "$OMNIRUA_AUDIO_TOWER" "$OMNIRUA_DATA_DIR/aud" "$OMNIRUA_DATA_DIR/zhv1" \
  "$OMNIRUA_DATA_DIR/zhxq" "$OMNIRUA_DATA_DIR/rd42"
```
