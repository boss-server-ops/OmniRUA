"""CPU unit tests for generic streaming primitives and hardware-agnostic full-duplex client.

Covers:
  - CTCAudioBridge soft non-blank retention (soft_keep_tau=0.15 vs default argmax)
  - UniDuplexEngine.fast_audio_gate (zero LLM forward + LoRA restore)
  - UniDuplexEngine.native_audio_plan (native_nolora, native_prefill_lora, native_full, audio splice)
  - UniDuplexEngine.constrained_plan (LoRA=False, enable_thinking=False)
  - FastAPI server route dispatch & input validation (/audio/fast_gate, /audio/native_plan, /v1/constrained_plan)
  - examples/live_mic_duplex_client.py (AdaptiveVadSegmenter, VisualConditionWatcher, run_mock_demo)
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_p0_fixes import (
    _attach_stage1_stage2_mocks,
    _make_b64_png,
    _make_b64_wav,
    _make_stub_engine,
)
from uniduplex.audio_bridge import CTCAudioBridge

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_example(filename: str, mod_name: str) -> Any:
    path = REPO_ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _prepare_native_plan_stub(eng: Any, reply_text: str) -> dict[str, Any]:
    """Attach minimal embed_tokens + audio-token-aware processor onto _make_stub_engine."""
    eng.audio_tok_str = "<|audio|>"
    eng.audio_tok_id = 99
    eng.lm_head_w = torch.zeros((128, 16), dtype=torch.bfloat16)
    eng.embed_w = torch.zeros((128, 16), dtype=torch.bfloat16)

    class _StubTM:
        def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros((ids.shape[0], ids.shape[1], 16), dtype=torch.bfloat16)

    eng.tm = _StubTM()

    # Override bridge to emit a recognizable continuous embedding vector (all 3.5s)
    orig_bridge = eng.bridge

    class _RichBridge:
        def build_embeds(self, af: Any, lm_w: Any, emb_w: Any, **kwargs: Any):
            ae = torch.full((4, 16), 3.5, dtype=torch.bfloat16)
            return ae, [11, 12]

    eng.bridge = _RichBridge()

    # Make processor place exact audio_tok_id tokens matching `<|audio|>` count
    orig_proc = eng.proc

    class _AudioProc:
        def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
            return json.dumps(msgs, ensure_ascii=False)

        def __call__(self, text: list[str], images: Any = None, return_tensors: str = "pt") -> Any:
            s = text[0]
            n_aud = s.count(eng.audio_tok_str)
            seq = [1, 2] + [eng.audio_tok_id] * n_aud + [3]

            class _Batch(dict):
                def to(self, _dev: Any) -> Any:
                    return self

            return _Batch({"input_ids": torch.tensor([seq], dtype=torch.long)})

    eng.proc = _AudioProc()

    # Capture inputs_embeds & logits_processor passed into vlm.generate
    captured: dict[str, Any] = {"calls": []}
    orig_gen = eng.vlm.generate

    def _gen(**kwargs: Any) -> torch.Tensor:
        captured["calls"].append(kwargs)
        lps = kwargs.get("logits_processor")
        if lps:
            dummy_ids = torch.tensor([[1]], dtype=torch.long)
            dummy_scores = torch.zeros((1, 128), dtype=torch.float32)
            for lp in lps:
                lp(dummy_ids, dummy_scores)
        return torch.tensor([[7, 8, 9]], dtype=torch.long)

    eng.vlm.generate = _gen

    class _DecodeTok:
        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            arr = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            if arr == [11, 12]:
                return "stop now"
            return reply_text

    eng.tok = _DecodeTok()
    captured["orig_bridge"] = orig_bridge
    captured["orig_proc"] = orig_proc
    captured["orig_gen"] = orig_gen
    return captured


# ---------------------------------------------------------------------------
# 1. CTCAudioBridge soft_keep_tau
# ---------------------------------------------------------------------------


def test_ctc_audio_bridge_soft_keep_tau_retention() -> None:
    torch.manual_seed(0)
    bridge = CTCAudioBridge(d_in=32, d_ctx=32, d_llm=16, n_layers=1, n_heads=4).eval()
    af = torch.randn(6, 32, dtype=torch.float32)
    lm_w = torch.randn(24, 16, dtype=torch.float32)
    emb_w = torch.randn(24, 16, dtype=torch.float32)

    emb_default, ids_default = bridge.build_embeds(af, lm_w, emb_w, out_dtype=torch.float32)
    emb_soft, ids_soft = bridge.build_embeds(
        af, lm_w, emb_w, out_dtype=torch.float32, soft_keep_tau=0.15, max_tokens=8
    )

    assert emb_default.ndim == 2 and emb_default.shape[1] == 16
    assert emb_soft.ndim == 2 and emb_soft.shape[1] == 16
    assert 1 <= emb_soft.shape[0] <= 8
    assert isinstance(ids_default, list) and isinstance(ids_soft, list)


# ---------------------------------------------------------------------------
# 2. fast_audio_gate (zero LLM forward + LoRA restored)
# ---------------------------------------------------------------------------


def test_fast_audio_gate_zero_llm_forward_and_restores_lora() -> None:
    eng, _proc, vlm, toggles = _make_stub_engine(["unused"], ctc_text="stop")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    res = eng.fast_audio_gate(_make_b64_wav(), include_ctc=True)

    assert res["fast_preempt"] is True
    assert res["p_fast"] >= 0.5
    assert res["ctc_raw"] == "stop"
    assert res["t_fast_ms"] >= 0.0
    assert res["ms"] >= 0.0
    assert len(vlm.generate_calls) == 0
    assert toggles[-1] is False

    res_no_ctc = eng.fast_audio_gate(_make_b64_wav(), include_ctc=False)
    assert res_no_ctc["ctc_raw"] == ""
    assert toggles[-1] is False


# ---------------------------------------------------------------------------
# 3. native_audio_plan (3 modes, continuous splice, LoRA safety)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["native_nolora", "native_prefill_lora", "native_full"])
def test_native_audio_plan_modes_and_continuous_splice(mode: str) -> None:
    eng, _proc, _vlm, toggles = _make_stub_engine(["unused"], ctc_text="stop now")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=False)
    cap = _prepare_native_plan_stub(eng, '{"op":"stop"}')

    res = eng.native_audio_plan(
        _make_b64_wav(),
        system_prompt="Return JSON.",
        user_prefix="Instruction: ",
        mode=mode,
        max_tokens=32,
    )

    assert res["content"] == '{"op":"stop"}'
    assert res["mode"] == mode
    assert res["n_aud_toks"] == 4
    assert res["ctc_raw_debug"] == "stop now"
    assert res["regex_constrained"] is False
    # AudioExpertLoRA MUST always be restored to False after return
    assert toggles[-1] is False

    # Verify continuous audio embeddings (3.5) were spliced into inputs_embeds at positions [2..6)
    assert len(cap["calls"]) == 1
    emb = cap["calls"][0]["inputs_embeds"]
    assert emb.shape == (1, 7, 16)
    assert torch.allclose(emb[0, 2:6], torch.full((4, 16), 3.5, dtype=emb.dtype))
    assert torch.allclose(emb[0, :2], torch.zeros((2, 16), dtype=emb.dtype))
    if mode == "native_prefill_lora":
        assert "logits_processor" in cap["calls"][0]


def test_native_audio_plan_invalid_mode_raises() -> None:
    eng, _proc, _vlm, _toggles = _make_stub_engine(["unused"])
    with pytest.raises(ValueError, match="Unsupported mode"):
        eng.native_audio_plan(_make_b64_wav(), mode="bad_mode")


# ---------------------------------------------------------------------------
# 4. constrained_plan (zero visual drift + enable_thinking=False)
# ---------------------------------------------------------------------------


def test_constrained_plan_disables_audio_lora_and_thinking() -> None:
    eng, proc, vlm, toggles = _make_stub_engine(["YES"])
    seen_kwargs: dict[str, Any] = {}
    orig_apply = proc.apply_chat_template

    def _capture_apply(msgs: Any, **kwargs: Any) -> str:
        seen_kwargs.update(kwargs)
        return orig_apply(msgs, **kwargs)

    proc.apply_chat_template = _capture_apply
    res = eng.constrained_plan(
        [
            {"role": "system", "content": "Answer YES or NO."},
            {"role": "user", "content": "Is there a bottle?"},
        ],
        max_tokens=8,
        enable_thinking=False,
    )
    assert res["content"] == "YES"
    assert res["regex_constrained"] is False
    assert res["ms"] >= 0.0
    assert toggles[-1] is False
    assert len(vlm.generate_calls) == 1
    assert vlm.generate_calls[0]["do_sample"] is False
    assert vlm.generate_calls[0]["max_new_tokens"] == 8
    assert seen_kwargs.get("enable_thinking") is False


# ---------------------------------------------------------------------------
# 5. FastAPI server routes dispatch & validation
# ---------------------------------------------------------------------------


def test_server_streaming_routes_dispatch_and_validation() -> None:
    pytest.importorskip("fastapi")
    from fastapi import HTTPException
    import uniduplex.server as srv

    eng, _proc, _vlm, _toggles = _make_stub_engine(["YES"], ctc_text="stop")
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    prev = srv.ENGINE
    srv.ENGINE = eng
    try:
        # /audio/fast_gate validation + dispatch
        with pytest.raises(HTTPException) as exc:
            srv.audio_fast_gate(srv.FastGateReq(wav_b64=""))
        assert exc.value.status_code == 400

        fg = srv.audio_fast_gate(srv.FastGateReq(wav_b64=_make_b64_wav()))
        assert fg["fast_preempt"] is True
        assert fg["ctc_raw"] == "stop"

        # /v1/constrained_plan validation + dispatch
        with pytest.raises(HTTPException) as exc2:
            srv.constrained_plan(srv.ConstrainedPlanReq(messages=[]))
        assert exc2.value.status_code == 400

        cp = srv.constrained_plan(
            srv.ConstrainedPlanReq(messages=[{"role": "user", "content": "ping"}], max_tokens=8)
        )
        assert cp["content"] == "YES"

        # /audio/native_plan validation + dispatch
        with pytest.raises(HTTPException) as exc3:
            srv.audio_native_plan(srv.NativeAudioPlanReq(wav_b64="  "))
        assert exc3.value.status_code == 400

        _prepare_native_plan_stub(eng, '{"op":"ignore"}')
        np_res = srv.audio_native_plan(
            srv.NativeAudioPlanReq(
                wav_b64=_make_b64_wav(),
                system_prompt="Return JSON.",
                mode="native_nolora",
            )
        )
        assert np_res["content"] == '{"op":"ignore"}'

        # /health advertises new generic modules
        h = srv.health()
        assert "FastGateProbe" in h["modules"]
        assert "NativeAudioPlan" in h["modules"]
        assert "ConstrainedPlan" in h["modules"]
    finally:
        srv.ENGINE = prev


# ---------------------------------------------------------------------------
# 6. Hardware-agnostic examples/live_mic_duplex_client.py
# ---------------------------------------------------------------------------


def test_live_mic_duplex_client_adaptive_vad_and_visual_watcher() -> None:
    mod = _load_example("live_mic_duplex_client.py", "live_mic_duplex_client_test")

    # AdaptiveVadSegmenter: 200 ms probe while busy + fast 200 ms busy cutoff vs 750 ms idle cutoff
    seg = mod.AdaptiveVadSegmenter(rms_thresh=0.01)
    loud = struct.pack("<h", 8000) * (seg.bytes_per_frame // 2)
    quiet = b"\x00" * seg.bytes_per_frame

    # Busy mode: probe fires at frame 4 (200 ms)
    evs_busy: list[str] = []
    for _ in range(4):
        evs_busy.extend(ev for ev, _ in seg.feed_frame(loud, is_busy=True))
    assert evs_busy == ["probe"]
    # 4 quiet frames (200 ms) ends utterance in busy mode
    end_busy: list[str] = []
    for _ in range(4):
        end_busy.extend(ev for ev, _ in seg.feed_frame(quiet, is_busy=True))
    assert end_busy == ["utterance"]

    # Idle mode: 4 quiet frames does NOT split; 15 quiet frames (750 ms) ends utterance
    for _ in range(6):
        assert seg.feed_frame(loud, is_busy=False) == []
    for _ in range(10):
        assert seg.feed_frame(quiet, is_busy=False) == []
    end_idle: list[str] = []
    for _ in range(5):
        end_idle.extend(ev for ev, _ in seg.feed_frame(quiet, is_busy=False))
    assert end_idle == ["utterance"]

    # VisualConditionWatcher: 2-frame debounce, latch suppression, 2-frame re-arm, cooldown, auto-promote
    watcher = mod.VisualConditionWatcher(confirm_frames=2, rearm_frames=2, cooldown_s=4.0)
    promoted = watcher.maybe_promote_rule(
        "clap when you see a red notebook",
        lambda _m, _k: {
            "content": json.dumps(
                {
                    "op": "visual_rule",
                    "watch": "red notebook",
                    "then": {"op": "action", "name": "clap", "args": {}},
                }
            )
        },
    )
    assert promoted is not None and promoted.watch == "red notebook"

    # 1st YES -> not yet; 2nd YES -> triggers once; 3rd YES -> latched; 2x NO -> re-armed; 2x YES after cooldown -> fires again
    seq_answers = iter(["YES", "YES", "YES", "NO", "NO", "YES", "YES"])
    fn = lambda _m, _k: {"content": next(seq_answers), "ms": 72.0}
    assert watcher.tick(_make_b64_png(), fn, now=10.0) == []
    fired1 = watcher.tick(_make_b64_png(), fn, now=10.6)
    assert len(fired1) == 1 and fired1[0][0].watch == "red notebook"
    assert watcher.tick(_make_b64_png(), fn, now=11.2) == []
    assert watcher.tick(_make_b64_png(), fn, now=11.8) == []
    assert watcher.tick(_make_b64_png(), fn, now=12.4) == []
    assert watcher.rules[0].present is False
    assert watcher.tick(_make_b64_png(), fn, now=15.0) == []
    fired2 = watcher.tick(_make_b64_png(), fn, now=15.6)
    assert len(fired2) == 1


def test_live_mic_duplex_client_mock_demo_runs_cleanly() -> None:
    mod = _load_example("live_mic_duplex_client.py", "live_mic_duplex_client_mock_test")
    summary = mod.run_mock_demo()
    assert summary["probe_hits"] == 1
    assert summary["utterance_hits"] == 1
    assert len(summary["stops"]) == 1
    assert summary["visual_triggers"] == 1
    assert summary["actions"] == [{"op": "action", "name": "clap", "args": {}}]
    assert summary["rearmed"] is True
