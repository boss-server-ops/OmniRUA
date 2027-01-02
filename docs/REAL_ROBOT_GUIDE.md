# OmniRUA Real-Robot Deployment Guide

This guide covers deploying **OmniRUA** as a single-GPU (`1× RTX 5090`) unified full-duplex server (Fast Exit visual monitoring + native 16 kHz bilingual speech preemption + grounded reply + S2 OpenAI-compatible planning) and connecting it to a physical robot arm.

---

## 1. Hardware & VRAM Requirements

| Model | Precision | Single-GPU VRAM (RTX 5090 32 GB) | Fast Exit Visual Rate | Audio Wakeup Gate | Recommended Use |
|---|---|---|---|---|---|
| **OmniRUA-9B** | Native `bf16` | **~20.8 GB** (zero quant loss) | **30–39 Hz** | **~10–60 ms** | **Default for real-robot closed-loop** (fastest S1+S2 on 1 GPU) |
| **OmniRUA-27B** | 4-bit `nf4` | **~19.95 GB** | **13–23 Hz** | **~11–70 ms** | Higher semantic reasoning / complex spoken instructions |

---

## 2. Environment Setup (`flash-linear-attention` for 5–6× Speedup)

Install the core package plus the recommended **`fast`** extra (`flash-linear-attention` + `causal-conv1d`), which accelerates Qwen3.5's Gated DeltaNet recurrent layers by **5–6×** on RTX 5090 / Hopper / Blackwell GPUs (reducing 9B S2 turns from ~10–15 s down to ~2.5 s/turn, or **~0.5 s/turn** in $O(1)$ short-context mode):

```bash
pip install -e ".[fast]"
# Add 4-bit NF4 support if serving OmniRUA-27B on a single 32 GB GPU:
pip install -e ".[fast,quant]"
```

### Blackwell / RTX 5090 (CUDA 12.8 + PyTorch 2.7+/cu128) Notes

On RTX 5090 (`sm_120`, CUDA 12.8 with `torch>=2.7+cu128`), build `flash-linear-attention==0.6.2` and `causal-conv1d` against the active PyTorch CUDA toolchain using `--no-build-isolation` so Ninja picks up the installed `torch` + `nvcc 12.8`:

```bash
pip install --no-build-isolation flash-linear-attention==0.6.2 causal-conv1d
python -c "import fla; print('fla:', fla.__version__)"
```

> **Startup Check:** On startup, `UniDuplexEngine` automatically checks `importlib.util.find_spec("fla")` and logs a warning if `flash-linear-attention` is missing. Always verify this warning is absent before real-robot runs.

---

## 3. Pretrained Weights (Hugging Face)

Both official checkpoints bundle the full hybrid VLM backbone, the Fast Exit & native audio heads (`ee16_loop_heads.pt`), and the `648M` streaming audio encoder inside the **`audio_tower/`** subdirectory — no separate audio encoder download is required:

| Model | Hugging Face Repository | Bundled Audio Tower Path | `ee16_loop_heads.pt` Size | Expected `heads_sha256` (`sha256[:8]`) |
|---|---|---|---|---|
| **OmniRUA-9B** | [`heart666888/OmniRUA-9B`](https://huggingface.co/heart666888/OmniRUA-9B) | `./OmniRUA-9B/audio_tower` | `679,028,153 B` (`647.57 MB`) | **`096ef566`** |
| **OmniRUA-27B** | [`heart666888/OmniRUA-27B`](https://huggingface.co/heart666888/OmniRUA-27B) | `./OmniRUA-27B/audio_tower` | `847,966,917 B` (`808.68 MB`) | **`c4d94fdd`** |

Download locally with `huggingface-cli`:

```bash
# OmniRUA-9B (recommended default for 1x RTX 5090 BF16)
huggingface-cli download heart666888/OmniRUA-9B --local-dir ./OmniRUA-9B

# OmniRUA-27B (for 1x RTX 5090 4-bit NF4 or multi-GPU BF16)
huggingface-cli download heart666888/OmniRUA-27B --local-dir ./OmniRUA-27B
```

`UniDuplexEngine` automatically computes `sha256[:8]` of `ee16_loop_heads.pt` on startup and exposes it in `GET /health` as `"heads_sha256"` so you can verify checkpoint integrity immediately:

```bash
curl -s http://127.0.0.1:7065/health | python -m json.tool | grep heads_sha256
# Expected on OmniRUA-9B:  "heads_sha256": "096ef566"
# Expected on OmniRUA-27B: "heads_sha256": "c4d94fdd"
```

---

## 4. Launch Server (Paper Defaults vs. Recommended Real-Robot Flags)

### Paper-Reproducible Default Launch (`audio_fast_thresh=0.50`, `audio_ee_thresh=0.50`)

```bash
python -m uniduplex.server \
  --ckpt-dir ./OmniRUA-9B \
  --audio-tower-dir ./OmniRUA-9B/audio_tower \
  --quant bf16 \
  --host 0.0.0.0 --port 7065
```

### Recommended Real-Robot Launch (with Mandarin Homophone Guard)

Passing `--real-robot-preset` (equivalent to `--audio-low-fast-ee-thresh 0.75`) keeps Stage-1 `FAST_AUD_GATE` at `0.50` while requiring higher `AUDIO_EE` confidence (`>= 0.75`) whenever `p_fast < 0.05`. This prevents Mandarin casual praise homophones (e.g., *"手挺稳"* mis-transcribed as *"停停平稳"*) from falsely triggering an E-stop, while preserving instant preemption on true commands:

```bash
python -m uniduplex.server \
  --ckpt-dir ./OmniRUA-9B \
  --audio-tower-dir ./OmniRUA-9B/audio_tower \
  --quant bf16 \
  --real-robot-preset \
  --s2-max-visual-frames 8 \
  --s2-repetition-penalty 1.05 \
  --host 0.0.0.0 --port 7065
```

All threshold flags can also be configured individually via CLI or `UNIDUPLEX_*` environment variables:
- `--audio-fast-thresh` / `UNIDUPLEX_AUDIO_FAST_THRESH` (default `0.50`)
- `--audio-ee-thresh` / `UNIDUPLEX_AUDIO_EE_THRESH` (default `0.50`)
- `--audio-low-fast-cutoff` / `UNIDUPLEX_AUDIO_LOW_FAST_CUTOFF` (default `0.05`)
- `--audio-low-fast-ee-thresh` / `UNIDUPLEX_AUDIO_LOW_FAST_EE_THRESH` (default disabled / `None`; recommended real-robot value `0.75`)

---

## 5. Audio, Camera & Closed-Loop Integration Specs

1. **Audio Input (`/session/turn` and `/session/turn_stream`)**:
   - Format: **16 kHz mono 16-bit PCM WAV** (base64-encoded in `wav_b64`). Other sample rates or stereo WAVs are automatically downmixed and resampled via `decode_wav_bytes`.
   - **Prefer `POST /session/turn_stream` (SSE)** for real robots:
     - Single HTTP call, zero duplicate `audio_tower` or image preprocessing.
     - **`event: fast_gate`** (16 kHz audio turns only, **~11 ms**): emitted immediately after Stage-1 `FAST_AUD_GATE` with `p_fast`, `fast_preempt`, `preempt`, `t_fast_ms` so latency-critical arms can trigger early mid-air E-stop before Stage-2 finishes (100% backward-compatible: existing clients ignoring `fast_gate` continue working unchanged).
     - **`event: gate`** (~60 ms): semantic Stage-2 `AUDIO_EE` confirmation + `ctc_txt` + `preempt` / `homophone_guarded` (reusing Stage-1 `audio_tower` features with zero duplicate forward).
     - **`event: reply`** is optional (empty silence/background noise skips Gear-2). **`event: done`** ends the turn even when there is no reply.
     - If `/session/reset` runs between events, the old stream ends with `event: done` and `{"cancelled": true, "reason": "session_reset"}` instead of a turn result. Check `cancelled` before interpreting `preempt` or `visual_rejected`. The duplex example ends the episode and leaves the stop latched.
2. **Camera Input**:
   - Gear-1 `/visual_shadow` and Gear-2 audio turns resize frames to `336×252` RGB JPEG (`quality=85`) for ~30–39 Hz monitoring.
   - S2 `/v1/chat/completions` automatically boosts `image_processor.max_pixels` to `307,200` (`640×480`) during S2 planning and restores it in `finally:` so Gear-1 speed is unaffected.
3. **Visual Debouncing**:
   - Use **`tau_vis = 0.70` with `2-frame` consecutive debounce** (`VisualDebounceMonitor` in `examples/realtime_duplex_loop.py`) to eliminate single-frame transient spikes.
4. **$O(1)$ Short-Context S2 Ledger**:
   - For the smoothest real-time execution (~0.5 s/decision on 9B BF16), pass only the latest RGB frame + compact `[SCENE]` JSON + last 6 `[TIER1_MEMORY]` events (`ShortContextS2Ledger` in `examples/realtime_duplex_loop.py`).
   - If integrating with a multi-turn REPL harness (such as `rua_harness`), built-in `O(1)` visual eviction (`max_visual_frames=8`), `collapse_repeated_look_turns`, `collapse_repeated_action_cycles`, and `s2_repetition_penalty=1.05` are enabled by default on `/v1/chat/completions`.

---

## 6. 1-Minute Smoke Test, Dual-Thread Loop & USB Mic VAD

Verify a running server in under a minute without any robot hardware:

```bash
python examples/quickstart_client.py --base-url http://127.0.0.1:7065
```

Test the **dual-thread full-duplex closed-loop template** (`examples/realtime_duplex_loop.py`) offline (`--dry-run` / `--mock`), live against your server, or with a live 16 kHz USB / DJI wireless microphone (`--mic`, supporting zero-dependency Linux ALSA via `--mic-backend alsa` or cross-platform `--mic-backend sounddevice`):

```bash
# Inspect available ALSA (arecord -l) and sounddevice microphones
python examples/mic_vad_feeder.py --list-mics

# Offline zero-server dual-thread interruption & recovery simulation
python examples/realtime_duplex_loop.py --mock

# Live against running server (zero-dep ALSA backend, 0.45 s Mandarin pause tail)
python examples/realtime_duplex_loop.py --server-url http://127.0.0.1:7065 \
  --mic --mic-backend alsa --mic-silence-tail 0.45
```

### Subsecond Voice-Triggered Fast-Path (`examples/subsecond_voice_loop.py`)

Verified on **1× RTX 5090 (OmniRUA-9B BF16) + PiPER + DJI Wireless Mic**:

| Path | Breakdown | Measured End-to-End Latency |
|---|---|---|
| **Cache Hit (Pure Planning)** | Gate-only audio `generate=False` (~55–65 ms) + S2 `448×252` minified JSON (~274 ms) + transport/overhead | **~0.50–0.55 s** |
| **Cold Cache Miss / Grounding** | Gate-only audio `generate=False` (~55–65 ms) + S2 `588×336` canonical `"bbox_2d"` fused grounding (~950 ms) | **~1.0–1.2 s** |

```bash
# Offline zero-GPU simulation verifying 588x336 cold grounding -> 448x252 cache hit + S2 lock pause
python examples/subsecond_voice_loop.py --dry-run

# Live subsecond voice loop with zero-dep ALSA USB / DJI wireless mic
python examples/subsecond_voice_loop.py --server-url http://127.0.0.1:7065 \
  --mic --mic-backend alsa --mic-silence-tail 0.45 --scene-poll-hz 2.5
```

Key verified real-robot recipes built into `examples/mic_vad_feeder.py` and `examples/subsecond_voice_loop.py`:

1. **Zero-Dep ALSA 48 kHz Stereo → 16 kHz Mono Anti-Aliasing (`AlsaMicVADFeeder`)**:
   - Solves ROS Jazzy isolated Python (`python3 -I`, missing `sounddevice`/PortAudio) and headless SSH PipeWire `SUSPENDED` 0-byte capture by invoking `arecord -D plughw:X,Y -f S16_LE -r 48000 -c 2 -t raw` and downsampling in pure NumPy via stereo-to-mono mix + 3× box-average anti-aliasing (avoiding ALSA `plughw` 16 kHz linear resampling artifacts that degrade Mandarin CTC).
   - Runs **0.6 s startup ambient noise-floor calibration** (`rms_threshold = max(0.030, min(0.09, median_ambient * 3.5 + 0.010))`).
   - Uses **`--mic-silence-tail 0.45`** by default so natural 10+ char Mandarin sentences do not split on mid-sentence breathing pauses (lower to `0.25–0.30` s for crisp short commands).
2. **Canonical `"bbox_2d"` (`0..1000`) & Dual-Resolution Anti-Drift**:
   - Always use **`588×336`** when asking Qwen3.5 to output `"bbox_2d"` coordinates (`< 1%` localization error vs. `~15%` `0.6×` drift at `448×252`), and drop to **`448×252`** only on valid cache hits (pure planning, no bbox output).
   - Instruct `"Output ONE single minified JSON line with NO markdown, NO newlines, NO spaces"` with `temperature=0.0`, `repetition_penalty=1.0`, `max_visual_frames=1`, `max_tokens=48`.
   - Never blindly trust a cache reporting `0` reachable targets — `Top8VDeltaSceneCache.has_usable_cache()` automatically falls back to live `588×336` fused grounding.
3. **`Top8VDeltaSceneCache` 3-State Hysteresis + RealSense Fixed Exposure**:
   - Polls `/visual_shadow` at `2.5 Hz` (`IDLE -> CHANGING` on 2 consecutive `top8_vdelta > t_high`; `CHANGING -> REFRESH_ONCE -> IDLE` after 2 quiet frames `< t_low`, `not vad_speaking`, and `3.0 s` cooldown), pausing `/visual_shadow` via `s2_busy_event` while S2 is in-flight to eliminate single-GPU `_infer_lock` contention.
   - Default thresholds are **`t_high=21.0` / `t_low=15.0`** (calibrated for RealSense D435i static baseline `~10.2–12.8` on OmniRUA-9B). Pass `--auto-calibrate-vdelta` for a 1.0 s startup static-scene baseline calibration (`B = median(samples)`, `t_high = max(1.65 * B, B + 6.5)`, `t_low = max(1.25 * B, B + 2.5)`).
   - After a successful `pick_and_place`, only the moved target object is invalidated from the cache (keeping untouched tabletop objects warm); an `empty_grasp` invalidates the full cache to force fresh `588×336` re-grounding.
   - **RealSense Tip**: Disable auto-exposure (`enable_auto_exposure=0`, fixed exposure & white balance) on overhead RealSense cameras so lighting flicker never causes spurious `top8_vdelta` spikes.

To connect a physical robot arm, subclass `RobotAdapter` (alias `RobotInterface`) in `examples/realtime_duplex_loop.py` and implement:
- `get_rgb()`, `get_telemetry()`
- `estop(reason)` and `clear_estop()` (used to resume cleanly when `visual_rejected=True`)
- `clear_camera_view()` (lifts/side-parks the arm out of top-down camera occlusion before replanning)
- Interruptible `execute_action(action, cancel_event) -> {"interrupted": bool, "status": str}`

### Real-Robot Closed-Loop Engineering Lessons

1. **Optimistic E-Stop + `visual_rejected=True` Recovery**:
   - On SSE `event: gate` (`preempt=True`), trigger `cancel_event.set()` and `robot.estop()` immediately (~10–60 ms) for safety, then await `event: reply` / `event: done` from the same stream.
   - If `visual_rejected=True` (`grounded_preempt=False`, e.g., user asked to grab an object not on the table), log `[VISUAL_REJECT]` into the $O(1)$ episodic ledger, call `robot.clear_estop()`, clear `cancel_event`, and **resume the interrupted prior goal** rather than leaving the arm frozen mid-air.
2. **Clear Top-Down Camera Occlusion Before Replanning (`clear_camera_view()`)**:
   - After a grounded mid-air E-stop, the halted end-effector often hovers directly over tabletop objects in the overhead (`agentview`) camera. Slightly lift or side-park the arm via `clear_camera_view()` before capturing the fresh replanning frame so S2 sees an unobstructed workspace.
3. **Always Re-Ground Coordinates After Empty Grasp / Slip Recovery**:
   - Never reuse stale pre-slip `(x, y, z)` coordinates after an empty grasp (`closed fully (empty)`) or mid-air drop. Lift clear and force fresh visual coordinate localization (`find()` / `measure()` / `to_world()`) on a newly captured frame before re-attempting the grasp.

---

## 7. FAQ

- **Q: Why is each S2 turn taking 10–15 seconds instead of ~0.5–2.5 seconds?**
  - Check server startup logs for the `flash-linear-attention (fla)` warning. Without `fla`, Qwen3.5 Gated DeltaNet falls back to naive PyTorch recurrence (~5–6× slower). Install `pip install flash-linear-attention==0.6.2 causal-conv1d`.
- **Q: Mandarin casual praise (e.g., *"手挺稳"*) occasionally triggers an unwanted stop.**
  - Launch the server with `--real-robot-preset` (or `--audio-low-fast-ee-thresh 0.75`). This blocks low-`p_fast` (`< 0.05`) CTC homophone triggers while keeping true preemption recall intact.
- **Q: Is it safe to call `/visual_shadow` at 20–30 Hz while `/v1/chat/completions` is running on the same GPU?**
  - Yes. `UniDuplexEngine` serializes GPU forward passes and `AudioExpertLoRA` toggles with an internal `threading.RLock()` (`self._infer_lock`).
- **Q: What should I check before dropping the gripper on a new arm / station?**
  - Run a zero-motion dual-view calibration check comparing top-camera (`agentview`) and wrist-camera (`wrist`) 3D coordinates on the same object; verify error is within a few millimeters before enabling closed-loop grasping.
