"""CPU unit tests for the leading ~11 ms `event: fast_gate` SSE event on `/session/turn_stream`."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tests.test_plug_and_play import (
    _attach_stage1_stage2_mocks,
    _make_b64_png,
    _make_b64_wav,
    _make_stub_engine,
)
from uniduplex.visual_delta import SpatialTop8VisualDelta

REPO_ROOT = Path(__file__).resolve().parent.parent


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Format an SSE frame identically to uniduplex.server.format_sse_event without requiring uvicorn."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _load_example(filename: str, mod_name: str) -> Any:
    path = REPO_ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _wrap_counting_audio_tower(eng: Any) -> dict[str, int]:
    counter = {"calls": 0}
    orig_tower = eng.audio_tower

    def _counting(*args: Any, **kwargs: Any) -> Any:
        counter["calls"] += 1
        return orig_tower(*args, **kwargs)

    eng.audio_tower = _counting
    return counter


def test_fast_gate_sse_sequence_generate_true_and_false_single_audio_tower_call() -> None:
    """Verify fast_gate -> gate -> reply -> done (generate=True) and fast_gate -> gate -> done (generate=False), with 1 audio_tower call each."""
    eng, _proc, vlm, _toggles = _make_stub_engine(
        ["好的，立刻改为冰美式。"],
        ctc_text="等等，换成冰美式",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)
    counts = _wrap_counting_audio_tower(eng)

    # 1. generate=True + preempt -> fast_gate -> gate -> reply -> done
    events_gen = list(
        eng.session_turn_stream(
            wav_b64=_make_b64_wav(),
            images_b64=[_make_b64_png()],
            exec_state="task=barista phase=pouring",
            generate=True,
        )
    )
    assert [ev[0] for ev in events_gen] == ["fast_gate", "gate", "reply", "done"]
    assert counts["calls"] == 1
    assert len(vlm.generate_calls) == 1

    fg_payload = events_gen[0][1]
    gate_payload = events_gen[1][1]
    assert fg_payload["fast_preempt"] is True
    assert fg_payload["preempt"] is True
    assert fg_payload["p_fast"] == gate_payload["p_fast"]
    assert fg_payload["t_fast_ms"] == gate_payload["t_fast_ms"]
    assert gate_payload["preempt"] is True
    assert gate_payload["ctc_transcript"] == "等等，换成冰美式"

    # Verify wire SSE format starts cleanly with event: fast_gate and server.py forwards all events
    wire = "".join(_format_sse(name, data) for name, data in events_gen)
    assert wire.startswith("event: fast_gate\ndata: ")
    assert "\nevent: gate\ndata: " in wire
    assert "\nevent: reply\ndata: " in wire
    assert "\nevent: done\ndata: " in wire
    server_src = (REPO_ROOT / "uniduplex" / "server.py").read_text(encoding="utf-8")
    assert "for event_name, payload in eng.session_turn_stream(" in server_src
    assert "yield format_sse_event(event_name, payload)" in server_src

    # 2. generate=False + preempt -> fast_gate -> gate -> done (zero Gear-2, 1 audio_tower call)
    counts["calls"] = 0
    vlm.generate_calls.clear()
    events_nogen = list(
        eng.session_turn_stream(
            wav_b64=_make_b64_wav(),
            images_b64=[_make_b64_png()],
            exec_state="task=barista phase=pouring",
            generate=False,
        )
    )
    assert [ev[0] for ev in events_nogen] == ["fast_gate", "gate", "done"]
    assert counts["calls"] == 1
    assert len(vlm.generate_calls) == 0

    # 3. Non-streaming session_turn still calls audio_tower exactly once
    counts["calls"] = 0
    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=barista phase=pouring",
        generate=False,
    )
    assert counts["calls"] == 1
    assert res["preempt"] is True


@pytest.mark.parametrize("after", ["fast_gate", "gate", "reply", "text_gate"])
def test_session_reset_cancels_suspended_turn(after: str) -> None:
    eng, _, vlm, _ = _make_stub_engine(["old reply"], ctc_text="old request")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)
    eng.vdelta = SpatialTop8VisualDelta(hidden_size=eng.H)
    if after == "text_gate":
        stream = eng.session_turn_stream(text="old request")
        after = "gate"
    else:
        stream = eng.session_turn_stream(wav_b64=_make_b64_wav())
    for event, _ in stream:
        if event == after:
            break
    assert event == after
    calls = len(vlm.generate_calls)

    eng.session_reset()
    eng.session_add_frames(event_note="new episode")
    history = list(eng.memory.tier1_history)
    remaining = list(stream)
    assert eng.memory.tier1_history == history
    assert len(vlm.generate_calls) == calls
    assert remaining == [("done", {"cancelled": True, "reason": "session_reset"})]


def test_fast_gate_threshold_behavior_above_and_below() -> None:
    """fast_preempt respects config.audio_fast_thresh cleanly (both >= and < threshold)."""
    eng, _proc, _vlm, _toggles = _make_stub_engine(["继续制作。"], ctc_text="看起来不错")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=False)
    # Set fast_aud_mlp logits so p_fast = softmax([0, 0, 0.8])[2] ~= 0.526
    eng.fast_aud_mlp.bias.data.copy_(eng.fast_aud_mlp.bias.new_tensor([0.0, 0.0, 0.8]))

    # Default threshold 0.50 -> p_fast ~= 0.526 >= 0.50 => fast_preempt=True
    eng.config.audio_fast_thresh = 0.50
    ev_low_thresh = list(
        eng.session_turn_stream(
            wav_b64=_make_b64_wav(),
            images_b64=[_make_b64_png()],
            generate=False,
        )
    )
    assert ev_low_thresh[0][0] == "fast_gate"
    assert 0.50 <= ev_low_thresh[0][1]["p_fast"] < 0.70
    assert ev_low_thresh[0][1]["fast_preempt"] is True
    assert ev_low_thresh[0][1]["preempt"] is True

    # Raised threshold 0.70 -> p_fast ~= 0.526 < 0.70 => fast_preempt=False
    eng.config.audio_fast_thresh = 0.70
    ev_high_thresh = list(
        eng.session_turn_stream(
            wav_b64=_make_b64_wav(),
            images_b64=[_make_b64_png()],
            generate=False,
        )
    )
    assert ev_high_thresh[0][0] == "fast_gate"
    assert ev_high_thresh[0][1]["fast_preempt"] is False
    assert ev_high_thresh[0][1]["preempt"] is False


def test_fast_gate_reasserts_audio_lora_before_stage2_and_rejects_empty_input() -> None:
    """Re-enables AudioExpertLoRA before Stage-2 if toggled outside lock, and rejects empty input cleanly."""
    eng, _proc, _vlm, toggles = _make_stub_engine(["好的。"], ctc_text="停一下")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    # Empty wav & text must raise ValueError immediately without yielding bogus fast_preempt=True
    with pytest.raises(ValueError, match="Either 'wav_b64' or 'text' must be provided"):
        list(eng.session_turn_stream(wav_b64="", text="", images_b64=[]))

    # Simulate another thread toggling set_audio_lora(False) between fast_gate yield and Stage-2
    gen = eng.session_turn_stream(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        generate=False,
    )
    ev1_name, _ev1_data = next(gen)
    assert ev1_name == "fast_gate"
    eng.set_audio_lora(False)
    assert toggles[-1] is False

    ev2_name, _ev2_data = next(gen)
    assert ev2_name == "gate"
    # Stage-2 must have re-asserted set_audio_lora(True) before running AUDIO_EE
    assert toggles[-1] is True
    ev3_name, _ev3_data = next(gen)
    assert ev3_name == "done"


def test_realtime_client_stream_audio_turn_fast_gate_hook_and_backcompat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UniDuplexClient.stream_audio_turn stays backward-compatible when fast_gate is ignored and supports on_fast_gate_preempt."""
    rdl = _load_example("realtime_duplex_loop.py", "uniduplex_ex_rt_fast_gate")

    raw_sse_bytes = (
        _format_sse("fast_gate", {"p_fast": 0.94, "fast_preempt": True, "preempt": True, "t_fast_ms": 11.2})
        + _format_sse("gate", {"p_fast": 0.94, "p_ee": 0.91, "preempt": True, "ctc_txt": "换成冰美式"})
        + _format_sse("reply", {"text": "好的，马上换成冰美式。"})
        + _format_sse("done", {"preempt": True, "grounded_preempt": True, "text": "好的，马上换成冰美式。"})
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=60.0: _FakeResp(raw_sse_bytes))

    client = rdl.UniDuplexClient("http://127.0.0.1:7065")

    # 1. Legacy caller ignoring event: fast_gate (only passes on_gate_preempt)
    legacy_calls: list[str] = []
    done_legacy = client.stream_audio_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="phase=pouring",
        on_gate_preempt=lambda p: legacy_calls.append(f"gate:{p['ctc_txt']}"),
    )
    assert legacy_calls == ["gate:换成冰美式"]
    assert done_legacy["text"] == "好的，马上换成冰美式。"

    # 2. Low-latency caller hooking BOTH on_fast_gate_preempt (~11 ms) and on_gate_preempt (~60 ms)
    hook_order: list[tuple[str, Any]] = []
    done_fast = client.stream_audio_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="phase=pouring",
        on_fast_gate_preempt=lambda p: hook_order.append(("fast_gate", p["t_fast_ms"])),
        on_gate_preempt=lambda p: hook_order.append(("gate", p["ctc_txt"])),
    )
    assert hook_order == [("fast_gate", 11.2), ("gate", "换成冰美式")]
    assert json.dumps(done_fast, ensure_ascii=False)
