"""FastAPI inference server for UniDuplex single-model full-duplex serving.

Example:
    python -m uniduplex.server \\
        --ckpt-dir /path/to/UniDuplex-9B \\
        --audio-tower-dir /path/to/qwen3_omni_audio_tower \\
        --quant bf16 --host 127.0.0.1 --port 7065
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from uniduplex.engine import (
    DEFAULT_AUDIO_EE_THRESH,
    DEFAULT_AUDIO_FAST_THRESH,
    DEFAULT_AUDIO_LOW_FAST_CUTOFF,
    DEFAULT_AUDIO_LOW_FAST_EE_THRESH,
    DEFAULT_DROP_CHECK_PROMPT,
    DEFAULT_S2_MAX_PIXELS,
    DEFAULT_S2_REPETITION_PENALTY,
    DEFAULT_S2_TEMPERATURE,
    DEFAULT_S2_TOP_P,
    UniDuplexConfig,
    UniDuplexEngine,
)
from uniduplex.memory import (
    DEFAULT_S2_COLLAPSE_REPEAT_CYCLES,
    DEFAULT_S2_COLLAPSE_REPEAT_LOOK,
    DEFAULT_S2_MAX_VISUAL_FRAMES,
)

app = FastAPI(title="UniDuplex Full-Duplex Server", version="0.1.0")
ENGINE: UniDuplexEngine | None = None


class VisualReq(BaseModel):
    images_b64: list[str]
    exec_state: str = "task=manipulation phase=executing"


class ZeroShotVisualReq(BaseModel):
    image_b64: str
    question: str = DEFAULT_DROP_CHECK_PROMPT
    run_backfill_zeroshot: bool = True


class GroundReq(BaseModel):
    image_b64: str
    target_desc: str = "the target object closest to the center of the image"


class SessionTurnReq(BaseModel):
    wav_b64: str = ""
    text: str = ""
    images_b64: list[str] = []
    exec_state: str = ""
    n_silent_frames_since_last: int = 0
    generate: bool = True
    max_new_tokens: int = 96
    record_to_tier1: bool = True
    bargein_truncate_tokens: int = 0
    force_preempt: bool | None = None


class SessionEventReq(BaseModel):
    n_frames: int = 0
    event_note: str = ""
    bargein_truncate_tokens: int = 0


class FastGateReq(BaseModel):
    """~8-15 ms Stage-1 acoustic fast_gate + optional raw CTC probe (zero LLM forward)."""

    wav_b64: str
    include_ctc: bool = True


class NativeAudioPlanReq(BaseModel):
    """Single-pass continuous-audio planning directly into any custom system/user prompt."""

    wav_b64: str
    system_prompt: str = ""
    user_prefix: str = ""
    user_suffix: str = ""
    images_b64: list[str] = []
    mode: Literal["native_nolora", "native_prefill_lora", "native_full"] = "native_nolora"
    max_tokens: int = 120
    structured_outputs: dict[str, Any] | None = None


class ConstrainedPlanReq(BaseModel):
    """Low-latency non-thinking greedy multimodal planning / foreground visual-condition check."""

    messages: list[dict[str, Any]]
    max_tokens: int = 144
    enable_thinking: bool = False
    structured_outputs: dict[str, Any] | None = None


class ChatCompletionReq(BaseModel):
    """OpenAI-compatible /v1/chat/completions request with S2 visual-eviction & sampling controls.

    Recommended defaults on UniDuplex-9B BF16: ``temperature=0.6, top_p=0.95`` to avoid
    hybrid DeltaNet greedy repetition loops. Pass ``temperature=0.0`` to force greedy decoding.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "uniduplex"
    messages: list[dict[str, Any]]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = DEFAULT_S2_TEMPERATURE
    top_p: float | None = DEFAULT_S2_TOP_P
    top_k: int | None = None
    repetition_penalty: float | None = None
    max_visual_frames: int | None = None
    collapse_repeated_look_turns: bool | None = None
    collapse_repeated_action_cycles: bool | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    enable_thinking: bool = False
    stream: bool = False


def _require_engine() -> UniDuplexEngine:
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="UniDuplex engine is not initialized.")
    return ENGINE


@app.get("/health")
def health() -> dict[str, Any]:
    eng = ENGINE
    vram_alloc = round(torch.cuda.memory_allocated(0) / 1e9, 2) if torch.cuda.is_available() else 0.0
    vram_res = round(torch.cuda.memory_reserved(0) / 1e9, 2) if torch.cuda.is_available() else 0.0
    return {
        "ok": eng is not None,
        "quantization": eng.config.quantization if eng else "unloaded",
        "exit_layer": f"L{eng.exit_layer}/{eng.n_layers}" if eng else "N/A",
        "heads_sha256": getattr(eng, "heads_sha256", None) if eng else None,
        "external_asr": False,
        "modules": [
            "DualGearEarlyExit",
            "SpatialTop8VisualDelta",
            "CheckA_ZeroHoleBackfill",
            "TieredKV_O1",
            "CheckD_BargeInTruncation",
            "CTCAudioBridge",
            "AudioExpertLoRA_ZeroReg",
            "Gear2_VisualGroundedReject",
            "Gear2_GUIGuardrail",
            "S2_TieredKV_VisualEviction",
            "SessionTurnSSEStream",
            "FastGateProbe",
            "NativeAudioPlan",
            "ConstrainedPlan",
        ],
        "audio_thresholds": {
            "audio_fast_thresh": eng.config.audio_fast_thresh if eng else DEFAULT_AUDIO_FAST_THRESH,
            "audio_ee_thresh": eng.config.audio_ee_thresh if eng else DEFAULT_AUDIO_EE_THRESH,
            "audio_low_fast_cutoff": eng.config.audio_low_fast_cutoff if eng else DEFAULT_AUDIO_LOW_FAST_CUTOFF,
            "audio_low_fast_ee_thresh": (
                eng.config.audio_low_fast_ee_thresh if eng else DEFAULT_AUDIO_LOW_FAST_EE_THRESH
            ),
        },
        "s2_max_visual_frames": (
            eng.config.s2_max_visual_frames if eng else DEFAULT_S2_MAX_VISUAL_FRAMES
        ),
        "s2_collapse_repeat_look": (
            eng.config.s2_collapse_repeat_look if eng else DEFAULT_S2_COLLAPSE_REPEAT_LOOK
        ),
        "s2_collapse_repeat_cycles": (
            eng.config.s2_collapse_repeat_cycles if eng else DEFAULT_S2_COLLAPSE_REPEAT_CYCLES
        ),
        "s2_repetition_penalty": (
            eng.config.s2_repetition_penalty if eng else DEFAULT_S2_REPETITION_PENALTY
        ),
        "vram_allocated_gb": vram_alloc,
        "vram_reserved_gb": vram_res,
    }


@app.post("/visual_ground")
def visual_ground(req: GroundReq) -> dict[str, Any]:
    return _require_engine().visual_ground(req.image_b64, req.target_desc)


@app.post("/visual_zeroshot_check")
def visual_zeroshot_check(req: ZeroShotVisualReq) -> dict[str, Any]:
    return _require_engine().visual_stream_fused(req.image_b64, req.question, req.run_backfill_zeroshot)


@app.post("/visual_shadow")
def visual_shadow(req: VisualReq) -> dict[str, Any]:
    return _require_engine().visual_shadow(req.images_b64, req.exec_state)


@app.post("/session/reset")
def session_reset() -> dict[str, Any]:
    return _require_engine().session_reset()


@app.post("/session/event")
def session_event(req: SessionEventReq) -> dict[str, Any]:
    return _require_engine().session_add_frames(req.n_frames, req.event_note, req.bargein_truncate_tokens)


def _validate_turn_req(req: SessionTurnReq) -> None:
    if not (req.wav_b64 or "").strip() and not (req.text or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Either 'wav_b64' (16 kHz audio) or 'text' must be provided.",
        )


@app.post("/session/turn")
def session_turn(req: SessionTurnReq) -> dict[str, Any]:
    _validate_turn_req(req)
    return _require_engine().session_turn(
        req.wav_b64,
        req.images_b64,
        req.exec_state,
        req.n_silent_frames_since_last,
        req.generate,
        req.max_new_tokens,
        req.record_to_tier1,
        req.bargein_truncate_tokens,
        text=req.text,
        force_preempt=req.force_preempt,
    )


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame with JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/session/turn_stream")
def session_turn_stream(req: SessionTurnReq) -> StreamingResponse:
    """Single-RTT SSE turn: emits ``fast_gate`` (~11 ms, audio only) -> ``gate`` (~60 ms) -> ``reply`` -> ``done``."""
    _validate_turn_req(req)
    eng = _require_engine()

    def _event_gen() -> Iterator[str]:
        for event_name, payload in eng.session_turn_stream(
            req.wav_b64,
            req.images_b64,
            req.exec_state,
            req.n_silent_frames_since_last,
            req.generate,
            req.max_new_tokens,
            req.record_to_tier1,
            req.bargein_truncate_tokens,
            text=req.text,
            force_preempt=req.force_preempt,
        ):
            yield format_sse_event(event_name, payload)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/audio/fast_gate")
def audio_fast_gate(req: FastGateReq) -> dict[str, Any]:
    """~8-15 ms Stage-1 acoustic fast_gate probe (zero LLM forward) for 200 ms mid-utterance barge-in."""
    if not (req.wav_b64 or "").strip():
        raise HTTPException(status_code=400, detail="'wav_b64' (16 kHz audio) must be provided.")
    return _require_engine().fast_audio_gate(req.wav_b64, include_ctc=req.include_ctc)


@app.post("/audio/native_plan")
def audio_native_plan(req: NativeAudioPlanReq) -> dict[str, Any]:
    """Single-pass continuous-audio planning splicing CTCAudioBridge embeddings into custom prompts."""
    if not (req.wav_b64 or "").strip():
        raise HTTPException(status_code=400, detail="'wav_b64' (16 kHz audio) must be provided.")
    regex = (req.structured_outputs or {}).get("regex")
    return _require_engine().native_audio_plan(
        req.wav_b64,
        system_prompt=req.system_prompt,
        user_prefix=req.user_prefix,
        user_suffix=req.user_suffix,
        images_b64=req.images_b64,
        mode=req.mode,
        max_tokens=req.max_tokens,
        regex=regex,
    )


@app.post("/v1/constrained_plan")
def constrained_plan(req: ConstrainedPlanReq) -> dict[str, Any]:
    """Low-latency non-thinking greedy multimodal planning & visual-condition verification."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="'messages' must be non-empty.")
    regex = (req.structured_outputs or {}).get("regex")
    return _require_engine().constrained_plan(
        req.messages,
        max_tokens=req.max_tokens,
        regex=regex,
        enable_thinking=req.enable_thinking,
    )


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    eng = ENGINE
    model_id = eng.config.ckpt_dir.name if eng is not None else "uniduplex"
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "uniduplex",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionReq) -> dict[str, Any]:
    if req.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming (stream=True) is not supported on /v1/chat/completions; set stream=False.",
        )
    max_toks = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
    return _require_engine().chat_completions(
        req.messages,
        model=req.model,
        max_tokens=512 if max_toks is None else int(max_toks),
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        max_visual_frames=req.max_visual_frames,
        enable_thinking=req.enable_thinking,
        tools=req.tools,
        tool_choice=req.tool_choice,
        collapse_repeated_look_turns_flag=req.collapse_repeated_look_turns,
        collapse_repeated_action_cycles_flag=req.collapse_repeated_action_cycles,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve UniDuplex full-duplex embodied agent over HTTP.")
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=os.environ.get("UNIDUPLEX_CKPT_DIR", ""),
        help="Path to UniDuplex checkpoint directory (or set UNIDUPLEX_CKPT_DIR).",
    )
    parser.add_argument(
        "--audio-tower-dir",
        type=str,
        default=os.environ.get("UNIDUPLEX_AUDIO_TOWER_DIR", ""),
        help="Path to standalone Qwen3-Omni audio encoder directory (or set UNIDUPLEX_AUDIO_TOWER_DIR).",
    )
    parser.add_argument(
        "--quant",
        type=str,
        choices=["bf16", "nf4"],
        default=os.environ.get("UNIDUPLEX_QUANT", "bf16"),
        help="Precision mode: bf16 (9B native) or nf4 (27B single-GPU 4-bit).",
    )
    parser.add_argument("--device", type=str, default=os.environ.get("UNIDUPLEX_DEVICE", "cuda:0"))
    parser.add_argument("--window-frames", type=int, default=int(os.environ.get("UNIDUPLEX_WINDOW_FRAMES", "2")))
    parser.add_argument(
        "--s2-max-visual-frames",
        type=int,
        default=int(os.environ.get("UNIDUPLEX_S2_MAX_VISUAL_FRAMES", str(DEFAULT_S2_MAX_VISUAL_FRAMES))),
        help="Max recent visual frames retained across multi-turn /v1/chat/completions history (default: 8).",
    )
    parser.add_argument(
        "--s2-max-pixels",
        type=int,
        default=int(os.environ.get("UNIDUPLEX_S2_MAX_PIXELS", str(DEFAULT_S2_MAX_PIXELS))),
        help="Temporary high-res image_processor max_pixels for S2 /v1/chat/completions (default: 307200 = 640x480).",
    )
    parser.add_argument(
        "--s2-repetition-penalty",
        type=float,
        default=float(
            os.environ.get("UNIDUPLEX_S2_REPETITION_PENALTY", str(DEFAULT_S2_REPETITION_PENALTY))
        ),
        help="Default repetition_penalty for S2 /v1/chat/completions when omitted by caller (default: 1.05).",
    )
    parser.add_argument(
        "--no-collapse-repeat-look",
        action="store_true",
        default=os.environ.get("UNIDUPLEX_S2_COLLAPSE_REPEAT_LOOK", "1").strip().lower()
        in ("0", "false", "no", "off"),
        help="Disable collapsing consecutive identical robot.look() turns in /v1/chat/completions.",
    )
    parser.add_argument(
        "--no-collapse-repeat-cycles",
        action="store_true",
        default=os.environ.get("UNIDUPLEX_S2_COLLAPSE_REPEAT_CYCLES", "1").strip().lower()
        in ("0", "false", "no", "off"),
        help="Disable collapsing periodic action loops and repeated stale empty-grasp attempts in /v1/chat/completions.",
    )
    parser.add_argument(
        "--audio-fast-thresh",
        type=float,
        default=float(os.environ.get("UNIDUPLEX_AUDIO_FAST_THRESH", str(DEFAULT_AUDIO_FAST_THRESH))),
        help="Stage-1 FAST_AUD_GATE preemption threshold (paper default: 0.50).",
    )
    parser.add_argument(
        "--audio-ee-thresh",
        type=float,
        default=float(os.environ.get("UNIDUPLEX_AUDIO_EE_THRESH", str(DEFAULT_AUDIO_EE_THRESH))),
        help="Stage-2 AUDIO_EE preemption threshold (paper default: 0.50).",
    )
    parser.add_argument(
        "--audio-low-fast-cutoff",
        type=float,
        default=float(os.environ.get("UNIDUPLEX_AUDIO_LOW_FAST_CUTOFF", str(DEFAULT_AUDIO_LOW_FAST_CUTOFF))),
        help="p_fast cutoff below which --audio-low-fast-ee-thresh homophone guard activates (default: 0.05).",
    )
    _env_lf_ee = os.environ.get("UNIDUPLEX_AUDIO_LOW_FAST_EE_THRESH", "").strip()
    parser.add_argument(
        "--audio-low-fast-ee-thresh",
        type=float,
        default=(float(_env_lf_ee) if _env_lf_ee else DEFAULT_AUDIO_LOW_FAST_EE_THRESH),
        help=(
            "Stricter AUDIO_EE threshold when p_fast < --audio-low-fast-cutoff "
            "(paper default: disabled/None; recommended real-robot value: 0.75 against Mandarin homophones)."
        ),
    )
    parser.add_argument(
        "--real-robot-preset",
        action="store_true",
        help="Apply recommended real-robot serving preset (sets --audio-low-fast-ee-thresh 0.75 unless overridden).",
    )
    parser.add_argument("--no-warmup", action="store_true", help="Skip CUDA kernel warmup on startup.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7065)
    return parser.parse_args()


def main() -> None:
    global ENGINE
    args = parse_args()
    if not args.ckpt_dir or not args.audio_tower_dir:
        raise SystemExit(
            "Error: --ckpt-dir and --audio-tower-dir are required "
            "(or set UNIDUPLEX_CKPT_DIR and UNIDUPLEX_AUDIO_TOWER_DIR)."
        )
    low_fast_ee_thresh = args.audio_low_fast_ee_thresh
    if args.real_robot_preset and low_fast_ee_thresh is None:
        low_fast_ee_thresh = 0.75
    cfg = UniDuplexConfig(
        ckpt_dir=Path(args.ckpt_dir),
        audio_tower_dir=Path(args.audio_tower_dir),
        device=args.device,
        quantization=args.quant,
        s2_max_pixels=args.s2_max_pixels,
        s2_repetition_penalty=args.s2_repetition_penalty,
        tier2_window_frames=args.window_frames,
        s2_max_visual_frames=args.s2_max_visual_frames,
        s2_collapse_repeat_look=not args.no_collapse_repeat_look,
        s2_collapse_repeat_cycles=not args.no_collapse_repeat_cycles,
        audio_fast_thresh=args.audio_fast_thresh,
        audio_ee_thresh=args.audio_ee_thresh,
        audio_low_fast_cutoff=args.audio_low_fast_cutoff,
        audio_low_fast_ee_thresh=low_fast_ee_thresh,
        warmup=not args.no_warmup,
    )
    ENGINE = UniDuplexEngine(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
