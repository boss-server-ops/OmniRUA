"""CPU unit tests for dual-thread full-duplex loop, visual_rejected recovery, MicVADFeeder, and heads_sha256."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import queue
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from uniduplex.engine import compute_file_sha256_short, resolve_device_map

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_example(filename: str, mod_name: str) -> Any:
    path = REPO_ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Dual-Thread Interruption (< 50 ms halt on a 5 s blocking execute_action)
# ---------------------------------------------------------------------------


def test_dual_thread_audio_gate_interrupts_5s_action_under_50ms() -> None:
    """Background SSE event: gate halts a 5 s foreground execute_action in < 50 ms & triggers replan."""
    rdl = _load_example("realtime_duplex_loop.py", "uniduplex_ex_rt_dual")

    gate_fire_ts: list[float] = []
    halt_ts: list[float] = []

    class _TimedInterruptRobot(rdl.MockRobotAdapter):
        def execute_action(
            self,
            action: dict[str, Any],
            cancel_event: threading.Event | None = None,
        ) -> dict[str, Any]:
            res = super().execute_action(action, cancel_event=cancel_event)
            if res["interrupted"]:
                halt_ts.append(time.perf_counter())
            return res

    class _TimedGateClient(rdl._MockDryRunClient):
        def stream_audio_turn(self, **kwargs: Any) -> dict[str, Any]:
            orig_cb = kwargs.get("on_gate_preempt")

            def _wrapped_cb(g: dict[str, Any]) -> None:
                gate_fire_ts.append(time.perf_counter())
                if orig_cb is not None:
                    orig_cb(g)

            kwargs["on_gate_preempt"] = _wrapped_cb
            return super().stream_audio_turn(**kwargs)

    # First action would take 5.0 s if not interrupted; after replan, speed up remaining actions
    robot = _TimedInterruptRobot(objects=["red_block"], step_duration_s=5.0, poll_interval_s=0.002)
    client = _TimedGateClient(
        audio_script=[
            {
                "gate": {"preempt": True, "p_fast": 0.96, "p_ee": 0.92, "ctc_txt": "switch to left_basket"},
                "reply_delay_s": 0.02,
                "done": {
                    "preempt": True,
                    "acoustic_preempt": True,
                    "grounded_preempt": True,
                    "visual_rejected": False,
                    "ctc_transcript": "switch to left_basket",
                    "text": "Switching red_block to left_basket.",
                },
            }
        ]
    )
    audio_q: queue.Queue[str] = queue.Queue(maxsize=4)
    coord = rdl.FullDuplexCoordinator(robot, client, monitor_hz=50.0, audio_queue=audio_q)

    def _on_step(step: int, _action: dict[str, Any]) -> None:
        if step == 0:
            # Inject spoken barge-in 30 ms into the 5 s motion from a timer thread
            def _fire() -> None:
                time.sleep(0.03)
                audio_q.put_nowait(rdl.make_silent_wav_b64())

            threading.Thread(target=_fire, daemon=True).start()
        elif step >= 1:
            # Speed up post-replan execution so test finishes fast
            robot.step_duration_s = 0.02

    t0 = time.perf_counter()
    summary = coord.run_episode(max_steps=4, on_step_start=_on_step)
    total_s = time.perf_counter() - t0

    assert len(gate_fire_ts) == 1
    assert len(halt_ts) == 1
    halt_latency_ms = (halt_ts[0] - gate_fire_ts[0]) * 1000.0
    assert halt_latency_ms < 50.0, f"Expected < 50 ms halt after event: gate, got {halt_latency_ms:.1f} ms"
    assert total_s < 1.5, f"5 s motion was not interrupted promptly (total={total_s:.2f}s)"
    assert robot.clear_camera_view_calls == 1
    assert summary["grounded_preempt_count"] == 1
    assert summary["telemetry"]["already_placed"] == {"red_block": "left_basket"}
    assert summary["monitor_ticks"] >= 2


# ---------------------------------------------------------------------------
# 2. visual_rejected=True Recovery (estop -> clear_estop -> log -> resume prior goal)
# ---------------------------------------------------------------------------


def test_visual_rejected_clears_estop_and_resumes_prior_goal() -> None:
    """When SSE event: gate fires estop then done returns visual_rejected=True, resume prior goal."""
    rdl = _load_example("realtime_duplex_loop.py", "uniduplex_ex_rt_vr")

    robot = rdl.MockRobotAdapter(objects=["red_block"], step_duration_s=0.30, poll_interval_s=0.002)
    client = rdl._MockDryRunClient(
        audio_script=[
            {
                "gate": {"preempt": True, "p_fast": 0.91, "p_ee": 0.88, "ctc_txt": "grab the red apple"},
                "reply_delay_s": 0.03,
                "done": {
                    "preempt": False,
                    "acoustic_preempt": True,
                    "grounded_preempt": False,
                    "visual_rejected": True,
                    "ctc_transcript": "grab the red apple",
                    "text": "I do not see a red apple on the table, continuing current task.",
                },
            }
        ]
    )
    audio_q: queue.Queue[str] = queue.Queue(maxsize=4)
    coord = rdl.FullDuplexCoordinator(robot, client, monitor_hz=50.0, audio_queue=audio_q)

    def _on_step(step: int, _action: dict[str, Any]) -> None:
        if step == 0:
            def _fire() -> None:
                time.sleep(0.03)
                audio_q.put_nowait(rdl.make_silent_wav_b64())

            threading.Thread(target=_fire, daemon=True).start()
        elif step >= 1:
            robot.step_duration_s = 0.02

    summary = coord.run_episode(max_steps=4, on_step_start=_on_step)

    # Optimistic E-stop fired on gate, then cleared upon visual_rejected=True
    assert len(robot.estop_events) == 1
    assert robot.clear_estop_events >= 1
    assert coord.cancel_event.is_set() is False
    assert summary["visual_reject_recoveries"] == 1
    assert summary["grounded_preempt_count"] == 0
    # Prior goal (red_block -> right_basket) resumed and finished cleanly!
    assert summary["telemetry"]["already_placed"] == {"red_block": "right_basket"}
    assert any("[VISUAL_REJECT]" in entry for entry in summary["ledger_entries"])


@pytest.mark.parametrize("gate_fired", [True, False])
@pytest.mark.parametrize("during_action", [True, False])
def test_session_reset_does_not_resume_or_replan(gate_fired: bool, during_action: bool) -> None:
    rdl = _load_example("realtime_duplex_loop.py", "uniduplex_ex_reset")

    class Robot(rdl.MockRobotAdapter):
        def execute_action(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            assert during_action, "Dispatched an action after cancellation"
            coord._handle_audio_clip("mock", "picking")
            return super().execute_action(*args, **kwargs)

    robot = Robot(objects=["red_block"], step_duration_s=0)
    client = rdl._MockDryRunClient(
        audio_script=[
            {
                "gate": {"preempt": gate_fired},
                "reply_delay_s": 0,
                "done": {"cancelled": True, "reason": "session_reset"},
            }
        ]
    )
    coord = rdl.FullDuplexCoordinator(robot, client)

    def _on_step(step: int, _action: dict[str, Any]) -> None:
        if step == 0 and not during_action:
            coord._handle_audio_clip("mock", "picking")

    summary = coord.run_episode(max_steps=3, on_step_start=_on_step)
    assert summary["steps"] == 1
    assert summary["telemetry"]["already_placed"] == {}
    assert coord.cancel_event.is_set() and robot.estopped
    assert robot.clear_estop_events == robot.clear_camera_view_calls == 0


# ---------------------------------------------------------------------------
# 3. MicVADFeeder Deterministic CPU Tests
# ---------------------------------------------------------------------------


def test_mic_vad_feeder_preroll_hangover_bounds_and_wav() -> None:
    """MicVADFeeder preserves pre-roll, ends on hangover tail, respects min/max bounds, emits valid 16k WAV."""
    vad_mod = _load_example("mic_vad_feeder.py", "uniduplex_ex_mic_vad")

    q: queue.Queue[str] = queue.Queue(maxsize=4)
    feeder = vad_mod.MicVADFeeder(
        q,
        sample_rate=16000,
        block_ms=100,
        rms_threshold=0.015,
        pre_roll_s=0.20,
        silence_tail_s=0.30,
        min_clip_s=0.40,
        max_clip_s=1.00,
    )
    n_blk = 1600  # 100 ms @ 16 kHz
    silence = np.zeros(n_blk, dtype=np.float32)
    t = np.arange(n_blk, dtype=np.float32) / 16000.0
    speech = (0.20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # 1. Pre-roll (2 blocks) + speech (3 blocks) + hangover silence (3 blocks = 0.30 s)
    assert feeder.feed_chunk(silence) is None
    assert feeder.feed_chunk(silence) is None
    for _ in range(3):
        assert feeder.feed_chunk(speech) is None
    assert feeder.feed_chunk(silence) is None
    assert feeder.feed_chunk(silence) is None
    emitted = feeder.feed_chunk(silence)
    assert emitted is not None
    assert q.get_nowait() == emitted

    # Verify emitted base64 WAV header & duration (0.2s pre-roll + 0.3s speech + 0.3s tail = 0.8s)
    wav_bytes = base64.b64decode(emitted)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8 * n_blk

    # 2. Brief click (< min_clip_s=0.40 s) with zero pre-roll -> discarded cleanly
    feeder_short = vad_mod.MicVADFeeder(
        q,
        sample_rate=16000,
        block_ms=100,
        rms_threshold=0.015,
        pre_roll_s=0.0,
        silence_tail_s=0.10,
        min_clip_s=0.40,
        max_clip_s=1.00,
    )
    assert feeder_short.feed_chunk(speech) is None
    assert feeder_short.feed_chunk(silence) is None
    assert q.empty()

    # 3. Continuous speech hitting max_clip_s=1.00 s -> force-emits capped at 16000 samples
    emitted_max = None
    for _ in range(12):
        out = feeder.feed_chunk(speech)
        if out is not None:
            emitted_max = out
            break
    assert emitted_max is not None
    with wave.open(io.BytesIO(base64.b64decode(emitted_max)), "rb") as wf:
        assert wf.getnframes() == 16000


def test_mic_vad_feeder_missing_sounddevice_gives_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    vad_mod = _load_example("mic_vad_feeder.py", "uniduplex_ex_mic_vad_err")
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    feeder = vad_mod.MicVADFeeder(queue.Queue())
    with pytest.raises(ImportError, match="pip install sounddevice"):
        feeder.start()


# ---------------------------------------------------------------------------
# 4. heads_sha256 Computation & /health Exposure
# ---------------------------------------------------------------------------


def test_compute_file_sha256_short_and_health_exposure(tmp_path: Path) -> None:
    """compute_file_sha256_short matches hashlib.sha256[:8] and server.py exposes heads_sha256."""
    payload = b"UniDuplex-v3b-ee16-loop-heads-checksum-fixture" * 1024
    heads_file = tmp_path / "ee16_loop_heads.pt"
    heads_file.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()[:8]
    got = compute_file_sha256_short(heads_file)
    assert got == expected
    assert len(got) == 8

    # Verify server.py /health exposes heads_sha256 cleanly
    server_src = (REPO_ROOT / "uniduplex" / "server.py").read_text(encoding="utf-8")
    assert '"heads_sha256": getattr(eng, "heads_sha256", None) if eng else None' in server_src


# ---------------------------------------------------------------------------
# 5. ALSA 48k->16k Anti-Aliasing, arecord -l Parser, & 0.6 s RMS Calibration
# ---------------------------------------------------------------------------


def test_alsa_downsample_48k_stereo_to_16k_mono_box_average() -> None:
    """48 kHz stereo S16_LE downsamples 3x via stereo mix + box-average anti-aliasing."""
    vad_mod = _load_example("mic_vad_feeder.py", "uniduplex_ex_mic_alsa_ds")

    # 300 stereo frames @ 48 kHz -> exactly 100 mono samples @ 16 kHz
    # Constant left=+0.6, right=+0.2 -> stereo mean = +0.4, 3x box average = +0.4
    n_frames = 300
    left = np.full(n_frames, int(round(0.6 * 32768)), dtype="<i2")
    right = np.full(n_frames, int(round(0.2 * 32768)), dtype="<i2")
    interleaved = np.empty(n_frames * 2, dtype="<i2")
    interleaved[0::2] = left
    interleaved[1::2] = right

    mono_16k = vad_mod.downsample_48k_stereo_to_16k_mono(interleaved.tobytes())
    assert mono_16k.dtype == np.float32
    assert mono_16k.shape == (100,)
    assert np.allclose(mono_16k, 0.4, atol=1e-3)

    # High-frequency 16 kHz tone (3-sample period [0, +1, -1] at 48 kHz) is annihilated by 3x box average
    hf = np.tile(np.array([0, 16384, -16384], dtype="<i2"), 100)
    hf_stereo = np.repeat(hf, 2)
    anti_aliased = vad_mod.downsample_48k_stereo_to_16k_mono(hf_stereo.tobytes())
    assert anti_aliased.shape == (100,)
    assert float(np.abs(anti_aliased).max()) < 1e-6


def test_arecord_l_parser_and_usb_dji_mic_autodetect() -> None:
    """list_alsa_capture_devices & detect_alsa_usb_mic pick DJI/USB wireless mic over HDA/HDMI."""
    vad_mod = _load_example("mic_vad_feeder.py", "uniduplex_ex_mic_arecord")

    sample_arecord = """\
**** List of CAPTURE Hardware Devices ****
card 0: PCH [HDA Intel PCH], device 0: ALC897 Analog [ALC897 Analog]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
card 1: NVidia [HDA NVidia], device 3: HDMI 0 [HDMI 0]
  Subdevices: 1/1
card 3: Mic2 [DJI Wireless Mic 2], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
"""
    devs = vad_mod.list_alsa_capture_devices(arecord_output=sample_arecord)
    assert len(devs) == 3
    assert [d["plughw"] for d in devs] == ["plughw:0,0", "plughw:1,3", "plughw:3,0"]
    assert vad_mod.detect_alsa_usb_mic(arecord_output=sample_arecord) == "plughw:3,0"
    assert vad_mod.detect_alsa_usb_mic(arecord_output="no capture devices") is None


def test_ambient_rms_calibration_low_mid_high_clamps() -> None:
    """calibrate_rms_threshold follows max(0.030, min(0.09, median*3.5 + 0.010)) & AlsaMicVADFeeder calibrates."""
    vad_mod = _load_example("mic_vad_feeder.py", "uniduplex_ex_mic_cal")

    # Quiet room (median 0.002 -> 0.017 -> clamped to floor 0.030)
    assert vad_mod.calibrate_rms_threshold([0.001, 0.002, 0.003, 0.002, 0.002, 0.002]) == pytest.approx(0.030)
    # Moderate robot motor hum (median 0.012 -> 0.012*3.5 + 0.010 = 0.052)
    assert vad_mod.calibrate_rms_threshold([0.011, 0.012, 0.012, 0.013, 0.012, 0.012]) == pytest.approx(0.052)
    # Loud background noise (median 0.040 -> 0.150 -> clamped to ceiling 0.090)
    assert vad_mod.calibrate_rms_threshold([0.038, 0.040, 0.042, 0.040, 0.040, 0.040]) == pytest.approx(0.090)

    # End-to-end 0.6 s auto-calibration inside AlsaMicVADFeeder.feed_raw_chunk
    q: queue.Queue[str] = queue.Queue()
    alsa = vad_mod.AlsaMicVADFeeder(q, calibrate_s=0.60, rms_threshold=None, block_ms=100)
    assert alsa.calibrated is False
    # 100 ms @ 48 kHz stereo = 4800 frames * 2 ch; constant amplitude 0.012 -> median RMS 0.012 -> 0.052
    blk_i16 = np.full(4800 * 2, int(round(0.012 * 32768)), dtype="<i2")
    for _ in range(5):
        assert alsa.feed_raw_chunk(blk_i16) is None
        assert alsa.calibrated is False
    assert alsa.feed_raw_chunk(blk_i16) is None
    assert alsa.calibrated is True
    assert alsa.rms_threshold == pytest.approx(0.052, abs=1e-3)


# ---------------------------------------------------------------------------
# 6. Top8VDeltaSceneCache 3-State Hysteresis, Dual-Resolution, BBox Parser, & 0-Target Fallback
# ---------------------------------------------------------------------------


def test_top8_vdelta_scene_cache_hysteresis_vad_priority_and_cooldown() -> None:
    """IDLE -> CHANGING (2 high) -> blocked by vad_speaking -> REFRESH_ONCE -> 3.0s cooldown -> IDLE."""
    svl = _load_example("subsecond_voice_loop.py", "uniduplex_ex_svl_fsm")

    t_now = [10.0]
    cache = svl.Top8VDeltaSceneCache(
        t_high=12.0,
        t_low=6.0,
        enter_frames=2,
        settle_frames=2,
        cooldown_s=3.0,
        clock=lambda: t_now[0],
    )
    cache.set_object("red_block", [100, 200, 300, 400])
    assert cache.has_usable_cache() is True

    # Single spike does not enter CHANGING
    assert cache.update_vdelta(15.0) == ("IDLE", False)
    assert cache.update_vdelta(3.0) == ("IDLE", False)

    # 2 consecutive high frames -> CHANGING
    assert cache.update_vdelta(14.0) == ("IDLE", False)
    assert cache.update_vdelta(16.0) == ("CHANGING", False)

    # 2 settled low frames while vad_speaking=True -> blocked by voice priority!
    assert cache.update_vdelta(3.0, vad_speaking=True) == ("CHANGING", False)
    assert cache.update_vdelta(2.5, vad_speaking=True) == ("CHANGING", False)
    assert cache.has_usable_cache() is True

    # Once vad_speaking=False -> fires REFRESH_ONCE, invalidates cache, immediately resets to IDLE!
    assert cache.update_vdelta(2.0, vad_speaking=False) == ("REFRESH_ONCE", True)
    assert cache.state == "IDLE"
    assert cache.has_usable_cache() is False

    # Rapid re-trigger within 3.0 s cooldown is blocked
    t_now[0] = 11.0
    assert cache.update_vdelta(15.0) == ("IDLE", False)
    assert cache.update_vdelta(15.0) == ("CHANGING", False)
    assert cache.update_vdelta(2.0) == ("CHANGING", False)
    assert cache.update_vdelta(2.0) == ("CHANGING", False)  # blocked by 3.0 s cooldown

    # Once cooldown >= 3.0 s elapses -> triggers REFRESH_ONCE and returns to IDLE
    t_now[0] = 13.1
    assert cache.update_vdelta(2.0) == ("REFRESH_ONCE", True)
    assert cache.state == "IDLE"


def test_dual_resolution_selection_and_zero_target_cache_fallback() -> None:
    """Cache hit routes to 448x252; cache miss or 0-target cache falls back to 588x336."""
    svl = _load_example("subsecond_voice_loop.py", "uniduplex_ex_svl_res")

    assert svl.select_s2_resolution(cache_hit=True) == (448, 252)
    assert svl.select_s2_resolution(cache_hit=False) == (588, 336)

    # 0-target cache NEVER claims usable even if manually un-dirtied
    cache = svl.Top8VDeltaSceneCache()
    cache._dirty = False  # simulate empty table refresh returning 0 targets
    assert cache.has_usable_cache() is False
    assert svl.select_s2_resolution(cache.has_usable_cache()) == (588, 336)


def test_parse_fused_bbox_response_parentheses_nested_lists_and_clamping() -> None:
    """parse_fused_bbox_response handles (x1,y1,x2,y2) tuples, [[...]] lists, fences & 0..1000 clamping."""
    svl = _load_example("subsecond_voice_loop.py", "uniduplex_ex_svl_bbox")

    # Parentheses syntax + markdown fence + out-of-range coord clamping
    raw_tuple = '```json\n{"action":"pick_place","target":"mug","bbox_2d":(-5, 220, 1040, 410),"dest":"tray","dest_bbox_2d":(700,600,500,400)}\n```'
    parsed = svl.parse_fused_bbox_response(raw_tuple)
    assert parsed["bbox_2d"] == [0, 220, 1000, 410]
    assert parsed["dest_bbox_2d"] == [500, 400, 700, 600]  # swapped & sorted

    # Nested list syntax [[x1, y1, x2, y2]]
    raw_nested = '{"action":"pick_place","target":"block","bbox_2d":[[120,240,360,480]],"dest":"left"}'
    parsed_nested = svl.parse_fused_bbox_response(raw_nested)
    assert parsed_nested["bbox_2d"] == [120, 240, 360, 480]


def test_subsecond_voice_loop_dry_run_pauses_visual_shadow_during_s2() -> None:
    """subsecond_voice_loop dry-run runs 588x336 cold -> 448x252 cache hit, hydrates bboxes, & invalidates moved target."""
    svl = _load_example("subsecond_voice_loop.py", "uniduplex_ex_svl_dry")

    summary = svl.run_dry_run_demo()
    assert summary["commands_processed"] == 2
    assert summary["s2_resolutions"] == [(588, 336), (448, 252)]
    assert summary["results"][0]["cache_hit"] is False
    assert summary["results"][1]["cache_hit"] is True
    assert summary["shadow_calls_during_s2"] == 0

    # Both cold grounding (cmd 0) and hydrated cache hit (cmd 1) forward bbox_2d & dest_bbox_2d to exec_action
    exec0 = summary["results"][0]["exec_action"]
    exec1 = summary["results"][1]["exec_action"]
    assert exec0["object"] == "red_block"
    assert exec0["bbox_2d"] == [180, 390, 330, 595]
    assert exec0["dest_bbox_2d"] == [680, 350, 890, 620]
    assert exec1["object"] == "green_block"
    assert exec1["bbox_2d"] == [420, 405, 560, 590]
    assert exec1["dest_bbox_2d"] == [40, 340, 230, 610]

    # Moved objects (red_block, green_block) were invalidated after placement while baskets remain warm
    assert "red_block" not in summary["cache_snapshot"]
    assert "green_block" not in summary["cache_snapshot"]
    assert "right_basket" in summary["cache_snapshot"]
    assert "left_basket" in summary["cache_snapshot"]


def test_subsecond_exec_action_hydration_and_selective_invalidation() -> None:
    """RobotAdapter receives hydrated bbox_2d/dest_bbox_2d and successful pick_and_place invalidates ONLY target."""
    svl = _load_example("subsecond_voice_loop.py", "uniduplex_ex_svl_hyd")
    rdl = _load_example("realtime_duplex_loop.py", "uniduplex_ex_rt_hyd")

    received_actions: list[dict[str, Any]] = []

    class _SpyRobot(rdl.MockRobotAdapter):
        def execute_action(
            self,
            action: dict[str, Any],
            cancel_event: threading.Event | None = None,
        ) -> dict[str, Any]:
            received_actions.append(dict(action))
            return super().execute_action(action, cancel_event=cancel_event)

    robot = _SpyRobot(objects=["red_block", "green_block"], step_duration_s=0.01)
    client = svl._MockSubsecondClient(
        commands=["put the red_block into the right_basket"],
        s2_delay_s=0.0,
    )
    cache = svl.Top8VDeltaSceneCache()
    cache.set_object("Red_Block", [111, 222, 333, 444])
    cache.set_object("green_block", [420, 405, 560, 590])
    cache.set_object("Right_Basket", [700, 350, 900, 600])

    audio_q: queue.Queue[str] = queue.Queue(maxsize=4)
    coord = svl.SubsecondVoiceCoordinator(
        robot, client, scene_cache=cache, scene_poll_hz=20.0, audio_queue=audio_q
    )
    audio_q.put_nowait(rdl.make_silent_wav_b64())
    summary = coord.run_voice_session(max_commands=1, wait_timeout_s=1.0)

    assert summary["commands_processed"] == 1
    assert summary["results"][0]["cache_hit"] is True
    assert len(received_actions) == 1
    assert received_actions[0]["bbox_2d"] == [111, 222, 333, 444]
    assert received_actions[0]["dest_bbox_2d"] == [700, 350, 900, 600]
    # Moved target invalidated; untouched green_block & right_basket remain warm
    snap = cache.snapshot()
    assert "red_block" not in snap
    assert snap["green_block"] == [420, 405, 560, 590]
    assert snap["right_basket"] == [700, 350, 900, 600]


def test_vdelta_defaults_and_d435i_baseline_calibration() -> None:
    """Default top8_vdelta thresholds are 21.0/15.0 and calibrate_vdelta_thresholds adapts safely to D435i."""
    svl = _load_example("subsecond_voice_loop.py", "uniduplex_ex_svl_vcal")

    cache = svl.Top8VDeltaSceneCache()
    assert cache.t_high == pytest.approx(21.0)
    assert cache.t_low == pytest.approx(15.0)

    # RealSense D435i static baseline ~10.5-12.5 -> median=11.6 -> t_high=19.14 (>=18.5), t_low=14.50 (>=14.5)
    t_hi, t_lo = svl.calibrate_vdelta_thresholds([10.5, 11.2, 12.0, 12.5])
    assert t_hi >= 18.5
    assert t_lo >= 14.5
    assert t_hi == pytest.approx(max(1.65 * 11.6, 11.6 + 6.5))
    assert t_lo == pytest.approx(max(1.25 * 11.6, 11.6 + 2.5))

    # calibrate_from_samples updates FSM thresholds cleanly
    hi2, lo2 = cache.calibrate_from_samples([10.5, 11.2, 12.0, 12.5])
    assert (cache.t_high, cache.t_low) == (hi2, lo2)
    assert svl.calibrate_vdelta_thresholds([]) == (21.0, 15.0)


# ---------------------------------------------------------------------------
# 7. Engine `resolve_device_map` CPU & CUDA Safety
# ---------------------------------------------------------------------------


def test_resolve_device_map_cpu_and_cuda() -> None:
    """resolve_device_map handles cpu, cuda, cuda:0, and cuda:1 cleanly without index=None crash."""
    assert resolve_device_map(torch.device("cpu")) == {"": "cpu"}
    assert resolve_device_map("cpu") == {"": "cpu"}
    assert resolve_device_map(torch.device("cuda")) == {"": 0}
    assert resolve_device_map(torch.device("cuda:0")) == {"": 0}
    assert resolve_device_map(torch.device("cuda:1")) == {"": 1}


# ---------------------------------------------------------------------------
# 7. Dual Audio + Text Input Support on /session/turn & /session/turn_stream
# ---------------------------------------------------------------------------


def test_session_turn_text_input_and_validation() -> None:
    """SessionTurnReq accepts text-only, audio-only, and rejects empty inputs with HTTP 400."""
    from uniduplex.engine import UniDuplexEngine
    from uniduplex.memory import TieredKVMemory

    try:
        from fastapi import HTTPException

        from uniduplex.server import SessionTurnReq, _validate_turn_req
    except ImportError:
        HTTPException = None  # type: ignore[assignment,misc]
        SessionTurnReq = None  # type: ignore[assignment,misc]
        _validate_turn_req = None  # type: ignore[assignment]

    # Schema allows text-only or wav-only (verified when fastapi+uvicorn are installed)
    if HTTPException is not None and SessionTurnReq is not None and _validate_turn_req is not None:
        req_txt = SessionTurnReq(text="Stop and place the blue bowl on the right.")
        _validate_turn_req(req_txt)
        assert req_txt.wav_b64 == ""
        assert req_txt.text.startswith("Stop")

        req_wav = SessionTurnReq(wav_b64="AAAA")
        _validate_turn_req(req_wav)

        with pytest.raises(HTTPException) as exc_info:
            _validate_turn_req(SessionTurnReq())
        assert exc_info.value.status_code == 400

    # Mock engine verifying text routing bypasses audio gate and streams gate -> reply -> done
    eng = object.__new__(UniDuplexEngine)
    eng.memory = TieredKVMemory()
    called = {"audio": 0, "text": 0, "gear2": 0}

    def fake_text_gate(**kwargs):
        called["text"] += 1
        return {
            "input_mode": "text",
            "p_fast": 0.0,
            "p_ee": 0.91,
            "t_fast_ms": 0.0,
            "t_ee_ms": 18.5,
            "gate_ms": 18.5,
            "ctc_txt": kwargs["text"].strip(),
            "pils": [],
            "acoustic_preempt": True,
            "homophone_guarded": False,
        }

    def fake_audio_gate(**kwargs):
        called["audio"] += 1
        raise AssertionError("Audio gate must not be invoked for text-only turns")

    def fake_gear2(*, ctc_txt, exec_state, is_preempt, images, max_new_tokens):
        called["gear2"] += 1
        return (f"Got it: {ctc_txt}", False, False, 12.0, False)

    eng._run_text_gate_unlocked = fake_text_gate  # type: ignore[method-assign]
    eng._run_audio_gate_unlocked = fake_audio_gate  # type: ignore[method-assign]
    eng._run_gear2_detailed = fake_gear2  # type: ignore[method-assign]

    res = eng.session_turn(text="Wait, put the blue bowl on the right!", exec_state="phase=moving")
    assert res["input_mode"] == "text"
    assert res["preempt"] is True
    assert res["ctc_transcript"] == "Wait, put the blue bowl on the right!"
    assert res["text"] == "Got it: Wait, put the blue bowl on the right!"
    assert called == {"audio": 0, "text": 1, "gear2": 1}
    assert len(eng.memory.tier1_history) == 2

    events = list(eng.session_turn_stream(text="How many bowls left?", exec_state="phase=moving"))
    assert [e[0] for e in events] == ["gate", "reply", "done"]
    assert events[0][1]["input_mode"] == "text"
    assert events[2][1]["input_mode"] == "text"
