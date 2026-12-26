"""Unit tests for colleague-ready plug-and-play UniDuplex upgrades (CPU-runnable).

Covers:
  - #1 Empty-audio / silence Gear-2 skip (0 ms Gear-2 overhead when ctc_txt=="" & not preempt)
  - #2 Configurable audio thresholds & low-p_fast homophone guard (paper default 0.50 vs 0.75)
  - #3 flash-linear-attention (`fla`) availability warning check
  - #4 Color / visual-attribute verification in GEAR2_SYSTEM_PROMPT
  - #6 SSE streaming `session_turn_stream` event ordering (`gate` before `reply`/`done`,
       single audio-tower forward, empty-audio fast exit)
  - Plug-and-play examples (`quickstart_client.py` SSE parser + `realtime_duplex_loop.py` dry-run)
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.test_p0_fixes import (
    _attach_stage1_stage2_mocks,
    _make_b64_png,
    _make_b64_wav,
    _make_stub_engine,
)
from uniduplex.engine import (
    GEAR2_SYSTEM_PROMPT,
    check_fla_availability,
    evaluate_audio_preempt_gate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_example_module(filename: str, mod_name: str) -> Any:
    path = REPO_ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# #1 Empty-Audio / Silence Gear-2 Skip
# ---------------------------------------------------------------------------


def test_empty_audio_silence_skips_gear2_generation() -> None:
    """When ctc_txt is empty and not acoustic_preempt, Gear-2 is skipped with 0 ms overhead."""
    eng, _proc, vlm, _toggles = _make_stub_engine(
        ["Should never be generated"],
        ctc_text="",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=False)

    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=idle phase=executing",
        generate=True,
        record_to_tier1=True,
    )

    assert res["acoustic_preempt"] is False
    assert res["preempt"] is False
    assert res["gear2_skipped"] is True
    assert res["text"] == ""
    assert res["t_gen_ms"] == 0.0
    assert len(vlm.generate_calls) == 0
    assert len(eng.memory.tier1_history) == 0


# ---------------------------------------------------------------------------
# #2 Configurable Audio Thresholds & Low-p_fast Homophone Guard
# ---------------------------------------------------------------------------


def test_evaluate_audio_preempt_gate_default_vs_homophone_guard() -> None:
    """Paper default (low_fast_ee_thresh=None) matches 0.50; 0.75 blocks low-p_fast homophones."""
    # Mandarin homophone case: "手挺稳" -> CTC "停停平稳" gives low p_fast=0.01, moderate p_ee=0.64
    preempt_default, guarded_default = evaluate_audio_preempt_gate(
        p_fast=0.01,
        p_ee=0.64,
        fast_thresh=0.50,
        ee_thresh=0.50,
        low_fast_cutoff=0.05,
        low_fast_ee_thresh=None,
    )
    assert preempt_default is True
    assert guarded_default is False

    # With real-robot homophone guard enabled (0.75): blocked cleanly!
    preempt_guarded, guarded_flag = evaluate_audio_preempt_gate(
        p_fast=0.01,
        p_ee=0.64,
        fast_thresh=0.50,
        ee_thresh=0.50,
        low_fast_cutoff=0.05,
        low_fast_ee_thresh=0.75,
    )
    assert preempt_guarded is False
    assert guarded_flag is True

    # High-confidence semantic preempt (p_ee=0.82 >= 0.75) still fires even with low p_fast
    preempt_high_ee, guarded_high_ee = evaluate_audio_preempt_gate(
        p_fast=0.01,
        p_ee=0.82,
        low_fast_cutoff=0.05,
        low_fast_ee_thresh=0.75,
    )
    assert preempt_high_ee is True
    assert guarded_high_ee is False

    # Acoustic fast gate (p_fast=0.65 >= 0.50) always fires immediately
    preempt_fast, guarded_fast = evaluate_audio_preempt_gate(
        p_fast=0.65,
        p_ee=0.10,
        low_fast_cutoff=0.05,
        low_fast_ee_thresh=0.75,
    )
    assert preempt_fast is True
    assert guarded_fast is False


def test_session_turn_respects_config_homophone_guard() -> None:
    """End-to-end session_turn applies config.audio_low_fast_ee_thresh cleanly."""
    eng, _proc, _vlm, _toggles = _make_stub_engine(["好的，继续操作。"], ctc_text="手挺稳")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=False)
    # Bias fast_aud_mlp strongly non-preempt (p_fast ~ 0.0003 < 0.05) and ee_aud_fc2 moderate (p_ee ~ 0.65)
    eng.fast_aud_mlp.bias.data.copy_(eng.fast_aud_mlp.bias.new_tensor([8.0, 0.0, 0.0]))
    eng.ee_aud_fc2.bias.data.copy_(eng.ee_aud_fc2.bias.new_tensor([0.0, 0.0, 1.3, 0.0]))

    # Paper default (None) -> triggers preempt because p_ee > 0.50
    eng.config.audio_low_fast_ee_thresh = None
    res_paper = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        generate=False,
    )
    assert res_paper["p_fast"] < 0.05
    assert 0.50 <= res_paper["p_audio_ee"] < 0.75
    assert res_paper["acoustic_preempt"] is True
    assert res_paper["homophone_guarded"] is False

    # Real-robot homophone guard (0.75) -> cleanly suppresses homophone false alarm
    eng.config.audio_low_fast_ee_thresh = 0.75
    res_guarded = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        generate=False,
    )
    assert res_guarded["acoustic_preempt"] is False
    assert res_guarded["preempt"] is False
    assert res_guarded["homophone_guarded"] is True


# ---------------------------------------------------------------------------
# #3 flash-linear-attention Startup Check & #4 Color/Attribute Prompt
# ---------------------------------------------------------------------------


def test_check_fla_availability_warns_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """check_fla_availability logs an actionable warning without raising when `fla` is absent."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with caplog.at_level(logging.WARNING, logger="uniduplex.engine"):
        has_fla = check_fla_availability()
    assert has_fla is False
    assert any("flash-linear-attention" in rec.message for rec in caplog.records)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert check_fla_availability() is True


def test_gear2_system_prompt_verifies_color_and_visual_attributes() -> None:
    """GEAR2_SYSTEM_PROMPT explicitly instructs verifying target object color & visual attributes."""
    lower = GEAR2_SYSTEM_PROMPT.lower()
    assert "color" in lower
    assert "visual attributes" in lower
    assert "[visual_reject]" in lower


# ---------------------------------------------------------------------------
# #6 SSE Streaming `session_turn_stream`
# ---------------------------------------------------------------------------


def test_session_turn_stream_event_order_and_single_audio_pass() -> None:
    """session_turn_stream emits gate -> reply -> done in order with zero duplicate audio pass."""
    eng, _proc, vlm, _toggles = _make_stub_engine(
        ["好的，我立刻停止并改为抓取蓝色积木。"],
        ctc_text="停一下抓蓝色积木",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    audio_calls = 0
    orig_tower = eng.audio_tower

    def _counting_tower(*args: Any, **kwargs: Any) -> Any:
        nonlocal audio_calls
        audio_calls += 1
        return orig_tower(*args, **kwargs)

    eng.audio_tower = _counting_tower  # type: ignore[assignment]

    events = list(
        eng.session_turn_stream(
            wav_b64=_make_b64_wav(),
            images_b64=[_make_b64_png()],
            exec_state="task=blocks phase=executing",
            generate=True,
            record_to_tier1=True,
        )
    )
    names = [ev[0] for ev in events]
    assert names == ["fast_gate", "gate", "reply", "done"]
    assert audio_calls == 1
    assert len(vlm.generate_calls) == 1

    fast_gate_data = events[0][1]
    gate_data = events[1][1]
    reply_data = events[2][1]
    done_data = events[3][1]
    assert fast_gate_data["fast_preempt"] is True
    assert fast_gate_data["preempt"] is True
    assert "t_fast_ms" in fast_gate_data
    assert gate_data["preempt"] is True
    assert gate_data["will_generate"] is True
    assert gate_data["ctc_txt"] == "停一下抓蓝色积木"
    assert "gate_ms" in gate_data
    assert reply_data["text"] == "好的，我立刻停止并改为抓取蓝色积木。"
    assert done_data["text"] == reply_data["text"]
    assert done_data["preempt"] is True


def test_session_turn_stream_empty_audio_fast_exits_without_reply() -> None:
    """On empty silence/noise, session_turn_stream yields gate -> done and skips Gear-2."""
    eng, _proc, vlm, _toggles = _make_stub_engine(["unused"], ctc_text="")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=False)

    events = list(
        eng.session_turn_stream(
            wav_b64=_make_b64_wav(),
            images_b64=[_make_b64_png()],
            exec_state="task=blocks phase=executing",
            generate=True,
        )
    )
    names = [ev[0] for ev in events]
    assert names == ["fast_gate", "gate", "done"]
    assert events[0][1]["fast_preempt"] is False
    assert events[1][1]["preempt"] is False
    assert events[1][1]["will_generate"] is False
    assert events[2][1]["gear2_skipped"] is True
    assert events[2][1]["text"] == ""
    assert len(vlm.generate_calls) == 0


# ---------------------------------------------------------------------------
# Plug-and-Play Examples Verification
# ---------------------------------------------------------------------------


def test_quickstart_client_sse_parser_and_synthetic_generators() -> None:
    """examples/quickstart_client.py parses SSE streams and generates valid JPEG/WAV payloads."""
    qc = _load_example_module("quickstart_client.py", "uniduplex_ex_quickstart")

    img_b64 = qc.make_synthetic_jpeg_b64()
    wav_b64 = qc.make_synthetic_wav_b64()
    assert len(img_b64) > 100
    assert len(wav_b64) > 100

    raw_sse = [
        "event: gate\n",
        f"data: {json.dumps({'preempt': True, 'p_fast': 0.92, 'gate_ms': 14.2})}\n",
        "\n",
        "event: reply\n",
        f"data: {json.dumps({'text': 'Stopping now.'})}\n",
        "\n",
        "event: done\n",
        f"data: {json.dumps({'preempt': True, 'text': 'Stopping now.'})}\n",
        "\n",
    ]
    parsed = qc.parse_sse_lines(raw_sse)
    assert [name for name, _ in parsed] == ["gate", "reply", "done"]
    assert parsed[0][1]["preempt"] is True
    assert parsed[2][1]["text"] == "Stopping now."


def test_realtime_duplex_loop_offline_dry_run_and_debouncer() -> None:
    """examples/realtime_duplex_loop.py completes offline dry-run and respects 2-frame debounce."""
    rdl = _load_example_module("realtime_duplex_loop.py", "uniduplex_ex_duplex")

    # Verify tau_vis=0.70 + 2-frame debounce ignores single-frame spike
    mon = rdl.VisualDebounceMonitor(tau_vis=0.70, debounce_k=2)
    assert mon.update(0.85) is False
    assert mon.update(0.20) is False
    assert mon.update(0.75) is False
    assert mon.update(0.78) is True

    # Verify full offline dry-run episode places all 3 blocks & obeys mid-flight redirect
    robot = rdl.MockRobotAdapter()
    summary = rdl.run_duplex_episode(robot, dry_run=True, max_steps=6)
    placed = summary["telemetry"]["already_placed"]
    assert placed["red_block"] == "right_basket"
    assert placed["green_block"] == "left_basket"
    assert placed["blue_block"] == "left_basket"
    assert len(robot.estop_events) == 1
