"""Core UniDuplex Single-Model Full-Duplex Inference Engine.

Unifies high-frequency Dual-Gear Early-Exit visual monitoring (20-32 Hz on 9B
BF16 / 17-23 Hz on 27B), Check-A zero-hole upper-layer backfill, O(1) Tiered-KV
working memory with Check-D barge-in truncation, and native 16 kHz bilingual
audio understanding (CTCAudioBridge + modality-routed AudioExpertLoRA +
FAST_AUD_GATE / AUDIO_EE two-stage cascade) inside a single hybrid VLM.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoProcessor,
)

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover - allows CPU unit tests on older transformers
    AutoModelForImageTextToText = None  # type: ignore[assignment,misc]

try:
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
except ImportError:  # pragma: no cover - allows CPU unit tests on older transformers
    Qwen3OmniMoeAudioEncoder = None  # type: ignore[assignment,misc]

from uniduplex.audio_bridge import (
    AudioExpertLoRAWrapper,
    CTCAudioBridge,
    decode_wav_bytes,
)
from uniduplex.memory import (
    DEFAULT_S2_COLLAPSE_REPEAT_CYCLES,
    DEFAULT_S2_COLLAPSE_REPEAT_LOOK,
    DEFAULT_S2_MAX_VISUAL_FRAMES,
    TieredKVMemory,
    collapse_repeated_action_cycles,
    collapse_repeated_look_turns,
    evict_old_visual_frames,
)
from uniduplex.visual_delta import SpatialTop8VisualDelta

logger = logging.getLogger(__name__)

MODE_PREEMPT = 2

DEFAULT_S2_TEMPERATURE = 0.6
DEFAULT_S2_TOP_P = 0.95
DEFAULT_S2_REPETITION_PENALTY = 1.05
DEFAULT_S2_MAX_PIXELS = 307_200  # 640x480 high-res SoM budget for S2 /v1/chat/completions

# Paper-default audio preemption thresholds (preserved verbatim unless overridden)
DEFAULT_AUDIO_FAST_THRESH = 0.50
DEFAULT_AUDIO_EE_THRESH = 0.50
DEFAULT_AUDIO_LOW_FAST_CUTOFF = 0.05
DEFAULT_AUDIO_LOW_FAST_EE_THRESH: float | None = None  # Set 0.75 (or --real-robot-preset) to guard homophones

GEAR2_SYSTEM_PROMPT = (
    "You are UniDuplex, a single-model full-duplex physical tabletop manipulation robot with persistent "
    "Tier-1 episodic memory. Reply ONLY in concise natural spoken English or Mandarin (matching the user's "
    "language) without chain-of-thought tags. Resolve cross-turn references strictly from [TIER1_MEMORY]. "
    "Default to obeying safety stops (e.g., 停一下/stop/freeze) and rule, sorting, or container switches "
    "(e.g., 改按颜色分/放进篮子/倒进盘子). NEVER emit [VISUAL_REJECT] for safety stops, rule changes, "
    "NON_PREEMPT_CHAT turns, or minor speech-to-text homophone typos (e.g., l子=篮子, gems=beans). "
    "Also verify the requested target object's color and key visual attributes against the current camera "
    "frame before confirming; if only a different-colored or mismatched item is present and the requested "
    "target is clearly absent, refuse concisely and append [VISUAL_REJECT]. "
    "ONLY when [AUDIO_GATE] is PREEMPT and the user explicitly commands manipulating a completely unrelated "
    "or absent physical object (such as an apple, banana, stapler, mug, or a color not on the table) that is "
    "unmistakably absent from the attached camera image(s), write a complete refusal sentence explaining it is "
    "not visible on the table and append [VISUAL_REJECT] at the end. NEVER output [VISUAL_REJECT] alone without "
    "a refusal sentence. "
    "NEVER output GUI or screen actions, mouse clicks (left_click, right_click, double_click, mouse_move), "
    "pixel click coordinates, <tool_call> tags, code blocks, or JSON."
)

GEAR2_STRICT_RETRY_PROMPT = (
    "You are a physical tabletop robot assistant speaking aloud to a human operator. "
    "Output ONE short plain-language spoken sentence in English or Mandarin ONLY. "
    "Do NOT output bare tags, empty replies, or [VISUAL_REJECT] on stops, rule switches, or casual chat. "
    "STRICTLY FORBIDDEN: left_click, right_click, computer_use, pixel coordinates, <tool_call>, JSON, or markdown code blocks."
)

_VISUAL_REJECT_RE = re.compile(r"\[\s*VISUAL_REJECT\s*\]", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_APOSTROPHE_TRANS = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u2032": "'"})


def _normalize_apostrophes(text: str) -> str:
    """Normalize Unicode curly/modifier apostrophes to ASCII ``'`` for regex matching."""
    return text.translate(_APOSTROPHE_TRANS)


_ABSENCE_REFUSAL_RE = re.compile(
    r"(?:"
    r"没有(?:看到|发现|找到|这个|那个|红|绿|蓝|黄|白|黑|任何|可|苹果|香蕉|杯子|订书机)"
    r"|桌上(?:没|无)|桌面上(?:没|无)|视野里?(?:没|无)|画面里?(?:没|无)"
    r"|看不到|没看到|没见到|找不到|不存在|不在(?:桌上|桌面|视野|这里|画面)|未(?:看到|发现|找到)"
    r"|\b(?:don't\s+see|do\s+not\s+see|can't\s+see|cannot\s+see|cannot\s+find|can't\s+find|"
    r"couldn't\s+find|not\s+visible|not\s+on\s+the\s+(?:table|workspace|desk)|"
    r"no\s+[\w\s]{1,28}\s+(?:on\s+the\s+(?:table|workspace|desk)|visible|present|here)|"
    r"there\s+(?:isn't|is\s+not|aren't|are\s+not)\s+(?:one|any|a)\b|"
    r"it\s+(?:isn't|is\s+not)\s+(?:visible|there|present|on\s+the\s+(?:table|workspace|desk))\b|"
    r"(?:isn't|is\s+not|aren't|are\s+not)\s+(?:one|any|a|it)?\s*(?:visible|present|there)\b|"
    r"isn't\s+any|aren't\s+any|is\s+not\s+present|not\s+present|absent|"
    r"unable\s+to\s+(?:see|find|locate))\b"
    r")",
    re.IGNORECASE,
)
_EXEC_COMPLIANCE_RE = re.compile(
    r"(?:"
    r"改按|改为|改倒|改放|改抓|改用|切换到|换成|换成|我这就(?:去|抓|放|倒|改|换|停|按)"
    r"|马上(?:停|改|换|去|抓|放|倒|切)|立刻(?:停|改|换|去|抓|放|倒|切)"
    r"|停止[^。！？\n]{0,20}(?:改|换|切|倒|放|抓)"
    r"|\b(?:switching\s+to|changing\s+to|stopping\s+now|pausing\s+now|"
    r"will\s+(?:grab|pick|place|move|sort|pour|switch|stop|pause)|i'll\s+(?:grab|pick|place|switch|stop))\b"
    r")",
    re.IGNORECASE,
)
_CONTINUE_CURRENT_TASK_RE = re.compile(
    r"(?:继续(?:当前|原来|刚才|目前|这个)?(?:任务|操作|工作|动作)"
    r"|\bcontinu(?:e|ing)\s+(?:the\s+)?(?:current|previous|original)\s+(?:task|action|operation)\b)",
    re.IGNORECASE,
)
_POLITE_AGREE_START_RE = re.compile(
    r"^\s*(?:好的|明白|收到|没问题|了解|可以|行|okay|ok|got\s+it|understood|sure|will\s+do)\b",
    re.IGNORECASE,
)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_XML_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>", re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>", re.IGNORECASE)
_MALFORMED_GEAR2_PATTERNS = (
    re.compile(
        r"\b(?:left_click|right_click|double_click|middle_click|triple_click|"
        r"mouse_move|mouse_click|mouse_down|mouse_up|computer_use|cursor_position|"
        r"scroll_up|scroll_down|key_press|hotkey)\b",
        re.IGNORECASE,
    ),
    re.compile(r"</?(?:tool_call|tool_response|function_call)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:click|click_at|move_to|drag|point|tap)\s*[\(\[]\s*\d{1,4}\s*,\s*\d{1,4}",
        re.IGNORECASE,
    ),
    re.compile(r"\bcoordinate\s*[:=]\s*[\[\(]\s*\d{1,4}\s*,\s*\d{1,4}", re.IGNORECASE),
    re.compile(r"^\s*[\[\(]\s*\d{1,4}\s*,\s*\d{1,4}\s*[\]\)]\s*$"),
    re.compile(r"```"),
    re.compile(
        r'^\s*\{\s*"(?:name|action|tool|tool_name|arguments|coordinate|point|button)"\s*:',
        re.IGNORECASE,
    ),
)


def _is_malformed_gear2_output(text: str) -> bool:
    """Detect GUI computer_use, mouse-click, tool-call, or code-block leaks in Gear-2 output."""
    if not text:
        return False
    return any(pat.search(text) is not None for pat in _MALFORMED_GEAR2_PATTERNS)


def parse_visual_reject_tag(
    text: str,
    *,
    is_preempt: bool | None = None,
) -> tuple[str, bool]:
    """Strip ``[VISUAL_REJECT]`` from Gear-2 text and validate visual rejection.

    When ``is_preempt`` is ``None`` (legacy call), behaves as a pure tag parser.
    When ``is_preempt`` is explicitly provided (``True`` / ``False``), enforces
    semantic consistency validation via :func:`_validate_visual_reject`.
    """
    if not text:
        return "", False
    has_tag = _VISUAL_REJECT_RE.search(text) is not None
    cleaned = _VISUAL_REJECT_RE.sub("", text) if has_tag else text
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if is_preempt is None:
        return cleaned, has_tag
    _, accepted, _vetoed, _needs_recovery = _validate_visual_reject(text, is_preempt=is_preempt)
    return cleaned, accepted


def _validate_visual_reject(
    raw_text: str,
    *,
    is_preempt: bool,
) -> tuple[str, bool, bool, bool]:
    """Validate ``[VISUAL_REJECT]`` against semantic consistency & preempt gating rules.

    Returns ``(clean_text, visual_rejected, vetoed, needs_bare_tag_recovery)``:
      - Gate: Never allow ``visual_rejected=True`` when ``is_preempt=False`` (``NON_PREEMPT_CHAT``).
      - Rule A (No Bare Tag): Veto if stripped text has length < 4 and request recovery.
      - Rule B & C: Require explicit absence/refusal evidence AND no contradictory execution
        compliance (e.g., agreeing to stop/switch rules).
      - High-precision verbal-refusal fallback: if ``is_preempt=True`` without the tag, accept
        ONLY when text clearly states object absence AND continuing the current task with zero
        compliance phrasing.
    """
    has_tag = bool(raw_text and _VISUAL_REJECT_RE.search(raw_text) is not None)
    clean_text = _VISUAL_REJECT_RE.sub("", raw_text) if has_tag else (raw_text or "")
    clean_text = re.sub(r"[ \t]{2,}", " ", clean_text).strip()

    if not is_preempt:
        needs_recovery = has_tag and len(clean_text) < 4
        return clean_text, False, has_tag, needs_recovery

    norm_text = _normalize_apostrophes(clean_text)

    if has_tag:
        # Rule A: bare [VISUAL_REJECT] tag with no substantive refusal sentence
        if len(clean_text) < 4:
            return clean_text, False, True, True
        has_absence = _ABSENCE_REFUSAL_RE.search(norm_text) is not None
        has_exec_compliance = _EXEC_COMPLIANCE_RE.search(norm_text) is not None
        # Rule B + C: must contain explicit absence evidence and zero execution compliance
        if not has_absence or has_exec_compliance:
            return clean_text, False, True, False
        return clean_text, True, False, False

    # High-precision verbal-refusal fallback (e.g., 9B verbally refusing absent object without tag)
    if (
        len(clean_text) >= 8
        and _ABSENCE_REFUSAL_RE.search(norm_text) is not None
        and _CONTINUE_CURRENT_TASK_RE.search(norm_text) is not None
        and _EXEC_COMPLIANCE_RE.search(norm_text) is None
        and _POLITE_AGREE_START_RE.search(norm_text) is None
    ):
        return clean_text, True, False, False

    return clean_text, False, False, False


def _coerce_xml_param_value(raw_val: str) -> Any:
    """Coerce Qwen3.5 XML parameter string into JSON-native scalar/container when valid."""
    val = raw_val.strip()
    if not val:
        return ""
    if val in ("true", "false", "null") or val[0] in ("{", "[", '"', "-") or val[0].isdigit():
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def parse_qwen_tool_calls(text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse ``<tool_call>`` blocks (JSON or Qwen3.5 XML) into OpenAI ``tool_calls``.

    Supports:
      1. JSON payload: ``<tool_call>{"name": "fn", "arguments": {...}}</tool_call>``
      2. Qwen3.5 XML: ``<tool_call><function=fn><parameter=k>v</parameter></function></tool_call>``

    Returns ``(clean_content, tool_calls)``. If tool calls were parsed and no prose remains,
    ``clean_content`` is ``None`` per OpenAI ChatCompletion specification.
    """
    if not text or "<tool_call>" not in text.lower():
        return text.strip(), []

    tool_calls: list[dict[str, Any]] = []
    parsed_spans: list[tuple[int, int]] = []

    for match in _TOOL_CALL_BLOCK_RE.finditer(text):
        body = match.group(1).strip()
        block_calls: list[dict[str, Any]] = []

        # Format 1: JSON object or JSON list of tool calls
        if body.startswith("{") or body.startswith("["):
            try:
                loaded = json.loads(body)
                items = loaded if isinstance(loaded, list) else [loaded]
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
                        raw_args = item.get("arguments", {})
                        if isinstance(raw_args, str):
                            args_str = raw_args
                        else:
                            args_str = json.dumps(raw_args, ensure_ascii=False)
                        block_calls.append(
                            {
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {
                                    "name": item["name"].strip(),
                                    "arguments": args_str,
                                },
                            }
                        )
            except Exception:
                block_calls = []

        # Format 2: Qwen3.5 XML <function=name><parameter=k>v</parameter></function>
        if not block_calls and "<function=" in body.lower():
            for fn_match in _XML_FUNCTION_RE.finditer(body):
                fn_name = fn_match.group(1).strip()
                fn_body = fn_match.group(2)
                params: dict[str, Any] = {}
                for p_match in _XML_PARAM_RE.finditer(fn_body):
                    p_name = p_match.group(1).strip()
                    p_val = _coerce_xml_param_value(p_match.group(2))
                    params[p_name] = p_val
                block_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(params, ensure_ascii=False),
                        },
                    }
                )

        if block_calls:
            tool_calls.extend(block_calls)
            parsed_spans.append(match.span())

    if not tool_calls:
        return text.strip(), []

    # Strip parsed <tool_call> spans cleanly
    pieces: list[str] = []
    cursor = 0
    for start, end in parsed_spans:
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    remaining = "".join(pieces).strip()
    return (remaining if remaining else None), tool_calls


def _build_safe_gear2_fallback(ctc_txt: str, gate_tag: str) -> str:
    """Build a deterministic plain-language fallback grounded in CTC transcript and gate state."""
    clean_ctc = " ".join(ctc_txt.strip().split())
    is_zh = bool(_CJK_RE.search(clean_ctc))
    if gate_tag == "PREEMPT":
        if is_zh:
            if clean_ctc:
                return f"收到，我马上暂停当前动作，按您的指令处理：{clean_ctc}。"
            return "收到，我马上暂停当前动作并等待您的进一步指令。"
        if clean_ctc:
            return f"Understood, pausing current motion to handle your instruction: {clean_ctc}."
        return "Understood, pausing current motion and awaiting your next instruction."
    if is_zh:
        return "好的，我已收到，正在继续当前操作。"
    return "Got it, I hear you and am continuing the current task."


def build_generation_kwargs(
    *,
    max_new_tokens: int = 512,
    temperature: float | None = DEFAULT_S2_TEMPERATURE,
    top_p: float | None = DEFAULT_S2_TOP_P,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
) -> dict[str, Any]:
    """Translate OpenAI/S2 sampling controls into clean HF ``generate()`` kwargs.

    Uses non-greedy sampling whenever ``temperature > 0`` (default ``T=0.6, top_p=0.95``,
    recommended on 9B BF16 to prevent DeltaNet greedy repetition loops), and switches to
    deterministic greedy decoding only when ``temperature`` is ``0`` or ``None``.
    """
    gen_kwargs: dict[str, Any] = {"max_new_tokens": max(1, int(max_new_tokens))}
    if temperature is not None and float(temperature) > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
        if top_p is not None:
            gen_kwargs["top_p"] = float(top_p)
        if top_k is not None and int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
    else:
        gen_kwargs["do_sample"] = False

    if repetition_penalty is not None and float(repetition_penalty) != 1.0:
        gen_kwargs["repetition_penalty"] = float(repetition_penalty)
    return gen_kwargs


def check_fla_availability() -> bool:
    """Warn if ``flash-linear-attention`` (``fla``) is absent (causes 5-6x slower DeltaNet)."""
    has_fla = importlib.util.find_spec("fla") is not None
    if not has_fla:
        logger.warning(
            "flash-linear-attention (`fla`) is not installed. Qwen3.5 Gated DeltaNet will fall back "
            "to slow PyTorch kernels (~5-6x slower inference). Install for real-time serving: "
            "pip install flash-linear-attention==0.6.2 causal-conv1d"
        )
    return has_fla


def compute_file_sha256_short(path: Path, *, length: int = 8, chunk_size: int = 1 << 20) -> str:
    """Stream-compute the first ``length`` hex chars of a file's SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()[:length]


def resolve_device_map(device: torch.device | str) -> dict[str, int | str]:
    """Build a safe HuggingFace ``device_map`` for both CUDA (``cuda``, ``cuda:N``) and CPU."""
    dev = torch.device(device)
    dev_target: int | str = (
        (0 if dev.index is None else dev.index) if dev.type == "cuda" else str(dev)
    )
    return {"": dev_target}


def evaluate_audio_preempt_gate(
    p_fast: float,
    p_ee: float,
    *,
    fast_thresh: float = DEFAULT_AUDIO_FAST_THRESH,
    ee_thresh: float = DEFAULT_AUDIO_EE_THRESH,
    low_fast_cutoff: float = DEFAULT_AUDIO_LOW_FAST_CUTOFF,
    low_fast_ee_thresh: float | None = DEFAULT_AUDIO_LOW_FAST_EE_THRESH,
) -> tuple[bool, bool]:
    """Evaluate two-stage native-audio preemption gate with optional low-``p_fast`` homophone guard.

    Returns ``(acoustic_preempt, homophone_guarded)``:
      - When ``low_fast_ee_thresh is None`` (paper default), strictly reproduces
        ``(p_fast >= fast_thresh) or (p_ee >= ee_thresh)``.
      - When ``low_fast_ee_thresh`` is set (e.g. ``0.75`` for real-robot Mandarin deployment)
        and ``p_fast < low_fast_cutoff`` (fast acoustic gate deems utterance non-urgent),
        requires ``p_ee >= max(ee_thresh, low_fast_ee_thresh)`` to suppress homophone false alarms.
    """
    if p_fast >= float(fast_thresh):
        return True, False
    if low_fast_ee_thresh is not None and p_fast < float(low_fast_cutoff):
        eff_ee_thresh = max(float(ee_thresh), float(low_fast_ee_thresh))
        if p_ee >= eff_ee_thresh:
            return True, False
        return False, bool(p_ee >= float(ee_thresh))
    return bool(p_ee >= float(ee_thresh)), False

DEFAULT_SYSTEM_PROMPT = (
    "You are UniDuplex, an embodied real-time full-duplex manipulation monitor and planner. "
    "Observe live visual frames, [EXEC_STATE] telemetry, and raw [HUMAN_AUDIO] (English or Mandarin). "
    "Output </silence> if execution is normal. "
    "If the human speaks non-urgent chat or encouragement, output </response> followed by a concise natural reply "
    "WITHOUT [PREEMPT] and keep executing. "
    "If the human commands an urgent stop, pause, target switch, undo/rollback, or alerts a collision or object slip, "
    "immediately output [PREEMPT:HUMAN_REDIRECT] </response> followed by a concise acknowledgement stating the updated "
    "action/object, then </delegation> followed by the revised robot goal."
)

DEFAULT_DROP_CHECK_PROMPT = (
    "Look at the robotic gripper fingers in this wrist-camera image. "
    "Is an object currently held or situated directly between the fingers? "
    "Answer strictly YES or NO."
)


@dataclass
class UniDuplexConfig:
    """Configuration for loading and serving a UniDuplex single-model checkpoint."""

    ckpt_dir: Path
    audio_tower_dir: Path
    device: str = "cuda:0"
    quantization: str = "bf16"  # "bf16" (9B native) or "nf4" (27B single-GPU 4-bit)
    max_pixels: int = 100_000
    min_pixels: int = 20_000
    s2_max_pixels: int = DEFAULT_S2_MAX_PIXELS
    s2_repetition_penalty: float | None = DEFAULT_S2_REPETITION_PENALTY
    tier2_window_frames: int = 2
    s2_max_visual_frames: int = DEFAULT_S2_MAX_VISUAL_FRAMES
    s2_collapse_repeat_look: bool = DEFAULT_S2_COLLAPSE_REPEAT_LOOK
    s2_collapse_repeat_cycles: bool = DEFAULT_S2_COLLAPSE_REPEAT_CYCLES
    audio_fast_thresh: float = DEFAULT_AUDIO_FAST_THRESH
    audio_ee_thresh: float = DEFAULT_AUDIO_EE_THRESH
    audio_low_fast_cutoff: float = DEFAULT_AUDIO_LOW_FAST_CUTOFF
    audio_low_fast_ee_thresh: float | None = DEFAULT_AUDIO_LOW_FAST_EE_THRESH
    warmup: bool = True

    @classmethod
    def from_env(cls) -> UniDuplexConfig:
        """Build configuration from standard UNIDUPLEX_* environment variables."""
        ckpt = os.environ.get("UNIDUPLEX_CKPT_DIR", "")
        aud = os.environ.get("UNIDUPLEX_AUDIO_TOWER_DIR", "")
        if not ckpt or not aud:
            raise ValueError(
                "Set UNIDUPLEX_CKPT_DIR and UNIDUPLEX_AUDIO_TOWER_DIR (or pass --ckpt-dir / --audio-tower-dir)."
            )
        collapse_env = os.environ.get("UNIDUPLEX_S2_COLLAPSE_REPEAT_LOOK", "1").strip().lower()
        cycles_env = os.environ.get("UNIDUPLEX_S2_COLLAPSE_REPEAT_CYCLES", "1").strip().lower()
        rep_env = os.environ.get("UNIDUPLEX_S2_REPETITION_PENALTY", "").strip()
        s2_rep_penalty = float(rep_env) if rep_env else DEFAULT_S2_REPETITION_PENALTY
        low_fast_ee_env = os.environ.get("UNIDUPLEX_AUDIO_LOW_FAST_EE_THRESH", "").strip()
        low_fast_ee = float(low_fast_ee_env) if low_fast_ee_env else DEFAULT_AUDIO_LOW_FAST_EE_THRESH
        return cls(
            ckpt_dir=Path(ckpt),
            audio_tower_dir=Path(aud),
            device=os.environ.get("UNIDUPLEX_DEVICE", "cuda:0"),
            quantization=os.environ.get("UNIDUPLEX_QUANT", "bf16").lower(),
            s2_max_pixels=int(os.environ.get("UNIDUPLEX_S2_MAX_PIXELS", str(DEFAULT_S2_MAX_PIXELS))),
            s2_repetition_penalty=s2_rep_penalty,
            tier2_window_frames=int(os.environ.get("UNIDUPLEX_WINDOW_FRAMES", "2")),
            s2_max_visual_frames=int(
                os.environ.get("UNIDUPLEX_S2_MAX_VISUAL_FRAMES", str(DEFAULT_S2_MAX_VISUAL_FRAMES))
            ),
            s2_collapse_repeat_look=collapse_env not in ("0", "false", "no", "off"),
            s2_collapse_repeat_cycles=cycles_env not in ("0", "false", "no", "off"),
            audio_fast_thresh=float(
                os.environ.get("UNIDUPLEX_AUDIO_FAST_THRESH", str(DEFAULT_AUDIO_FAST_THRESH))
            ),
            audio_ee_thresh=float(
                os.environ.get("UNIDUPLEX_AUDIO_EE_THRESH", str(DEFAULT_AUDIO_EE_THRESH))
            ),
            audio_low_fast_cutoff=float(
                os.environ.get("UNIDUPLEX_AUDIO_LOW_FAST_CUTOFF", str(DEFAULT_AUDIO_LOW_FAST_CUTOFF))
            ),
            audio_low_fast_ee_thresh=low_fast_ee,
            warmup=os.environ.get("UNIDUPLEX_WARMUP", "1") != "0",
        )


class UniDuplexEngine:
    """Single-model native-audio full-duplex embodied inference engine."""

    def __init__(self, config: UniDuplexConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._infer_lock = threading.RLock()
        t0 = time.perf_counter()
        check_fla_availability()

        ckpt_dir = Path(config.ckpt_dir)
        audio_tower_dir = Path(config.audio_tower_dir)
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
        if not audio_tower_dir.exists():
            raise FileNotFoundError(f"Audio tower directory not found: {audio_tower_dir}")

        self.proc = AutoProcessor.from_pretrained(str(ckpt_dir))
        self.proc.image_processor.max_pixels = config.max_pixels
        self.proc.image_processor.min_pixels = config.min_pixels
        self.tok = self.proc.tokenizer

        load_kwargs: dict[str, Any] = {
            "device_map": resolve_device_map(self.device),
            "attn_implementation": "sdpa",
        }
        if config.quantization == "nf4":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            load_kwargs["dtype"] = torch.bfloat16

        if AutoModelForImageTextToText is None:
            raise ImportError(
                "AutoModelForImageTextToText requires transformers>=4.52.0."
            )
        self.vlm = AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), **load_kwargs).eval()
        self.tm = self.vlm.model.language_model
        self.H = int(self.vlm.config.text_config.hidden_size)
        self.n_layers = len(self.tm.layers)
        self.lm_head_w = self.vlm.lm_head.weight.detach()
        self.embed_w = self.tm.embed_tokens.weight.detach()

        heads_path = ckpt_dir / "ee16_loop_heads.pt"
        self.heads_sha256: str = (
            compute_file_sha256_short(heads_path) if heads_path.exists() else "unknown"
        )
        logger.info("Loaded audio/EE heads from %s (sha256=%s)", heads_path, self.heads_sha256)
        meta = torch.load(heads_path, map_location=self.device, weights_only=True)
        sd = meta["state_dict"]
        self.exit_layer = int(meta["exit_layer"])
        self.spatial_topk = int(meta.get("spatial_topk", 8))
        self.audio_tok_str = str(meta["audio_tok_str"])
        self.audio_tok_id = int(meta["audio_tok_id"])
        self.soft_keep_tau: float | None = (
            float(meta["soft_keep_tau"]) if "soft_keep_tau" in meta else None
        )

        # Attach modality-routed AudioExpertLoRA onto backbone projections
        self.lora_mods: list[AudioExpertLoRAWrapper] = []
        lora_sd = meta["audio_expert_lora"]
        targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
        for li, layer in enumerate(self.tm.layers):
            for attr in ("self_attn", "linear_attn"):
                sub = getattr(layer, attr, None)
                if sub is None:
                    continue
                for target in targets:
                    mod = getattr(sub, target, None)
                    k_a = f"layers.{li}.{attr}.{target}.lora_A"
                    k_b = f"layers.{li}.{attr}.{target}.lora_B"
                    if mod is not None and hasattr(mod, "in_features") and k_a in lora_sd:
                        wrapper = AudioExpertLoRAWrapper(
                            mod,
                            r=int(meta["lora_r"]),
                            alpha=float(meta["lora_alpha"]),
                            device=self.device,
                        )
                        with torch.no_grad():
                            wrapper.lora_A.copy_(lora_sd[k_a].to(self.device, dtype=torch.float32))
                            wrapper.lora_B.copy_(lora_sd[k_b].to(self.device, dtype=torch.float32))
                        setattr(sub, target, wrapper)
                        self.lora_mods.append(wrapper)

        # Load frozen 648M Qwen3-Omni audio encoder
        if Qwen3OmniMoeAudioEncoder is None:
            raise ImportError(
                "Qwen3OmniMoeAudioEncoder requires transformers>=4.52.0 with qwen3_omni_moe support."
            )
        aud_cfg = AutoConfig.from_pretrained(str(audio_tower_dir)).thinker_config.audio_config
        self.aud_fe = AutoFeatureExtractor.from_pretrained(str(audio_tower_dir))
        self.audio_tower = Qwen3OmniMoeAudioEncoder(aud_cfg).to(self.device, dtype=torch.bfloat16).eval()
        asd = {}
        with safe_open(str(audio_tower_dir / "audio_tower.safetensors"), framework="pt", device="cpu") as sf_o:
            for k in sf_o.keys():
                asd[k] = sf_o.get_tensor(k)
        self.audio_tower.load_state_dict(asd, strict=True)
        d_aud = int(aud_cfg.output_dim)

        # Tied-CTC audio bridge and dual-gear exit / audio wakeup heads
        self.bridge = CTCAudioBridge(d_aud, 1536, self.H, n_layers=4, n_heads=12).to(self.device).eval()
        self.bridge.load_state_dict(
            {k[len("bridge.") :]: v for k, v in sd.items() if k.startswith("bridge.")}, strict=True
        )

        self.ee16_norm = nn.LayerNorm(self.H, dtype=torch.bfloat16, device=self.device)
        self.ee16_cls = nn.Linear(self.H, 4, dtype=torch.bfloat16, device=self.device)
        self.ee_vdelta_norm = nn.LayerNorm(self.H, dtype=torch.bfloat16, device=self.device)
        self.ee_vdelta_fc1 = nn.Linear(3 * self.H, 512, dtype=torch.bfloat16, device=self.device)
        self.ee_vdelta_fc2 = nn.Linear(512, 4, dtype=torch.bfloat16, device=self.device)
        self.fast_aud_attn = nn.Linear(d_aud, 1, dtype=torch.float32, device=self.device)
        self.fast_aud_mlp = nn.Sequential(
            nn.LayerNorm(d_aud, dtype=torch.float32, device=self.device),
            nn.Linear(d_aud, 512, dtype=torch.float32, device=self.device),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 3, dtype=torch.float32, device=self.device),
        ).eval()
        self.ee_aud_fc1 = nn.Linear(d_aud, 512, dtype=torch.float32, device=self.device)
        self.ee_aud_fc2 = nn.Linear(512, 4, dtype=torch.float32, device=self.device)

        head_map = [
            ("ee16_norm", self.ee16_norm),
            ("ee16_cls", self.ee16_cls),
            ("ee_vdelta_norm", self.ee_vdelta_norm),
            ("ee_vdelta_fc1", self.ee_vdelta_fc1),
            ("ee_vdelta_fc2", self.ee_vdelta_fc2),
            ("fast_aud_attn", self.fast_aud_attn),
            ("fast_aud_mlp", self.fast_aud_mlp),
            ("ee_aud_fc1", self.ee_aud_fc1),
            ("ee_aud_fc2", self.ee_aud_fc2),
        ]
        for pref, mod in head_map:
            mod.load_state_dict(
                {k[len(pref) + 1 :]: v.to(self.device) for k, v in sd.items() if k.startswith(pref + ".")},
                strict=True,
            )

        self.yes_ids = [self.tok.encode(t, add_special_tokens=False)[0] for t in ("YES", "Yes", "yes")]
        self.no_ids = [self.tok.encode(t, add_special_tokens=False)[0] for t in ("NO", "No", "no")]

        self.vdelta = SpatialTop8VisualDelta(hidden_size=self.H, topk=self.spatial_topk)
        n_full_attn = sum(1 for layer in self.tm.layers if hasattr(layer, "self_attn"))
        self.memory = TieredKVMemory(
            num_full_attn_layers=n_full_attn,
            tier2_window_frames=config.tier2_window_frames,
        )

        if config.warmup:
            self._warmup()

        vram_gb = torch.cuda.memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
        print(
            f"[UniDuplex] Ready in {time.perf_counter() - t0:.1f}s | "
            f"exit=L{self.exit_layer}/{self.n_layers} | quant={config.quantization} | "
            f"heads_sha256={self.heads_sha256} | audio_lora={len(self.lora_mods)} | VRAM={vram_gb:.2f} GB",
            flush=True,
        )

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _warmup(self) -> None:
        dummy = Image.new("RGB", (336, 252), (120, 110, 100))
        buf = io.BytesIO()
        dummy.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        for _ in range(2):
            self.visual_stream_fused(b64, run_backfill_zeroshot=True)
        self.vdelta.reset()
        self.memory.reset()

    def _get_infer_lock(self) -> threading.RLock:
        lock = getattr(self, "_infer_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._infer_lock = lock
        return lock

    def set_audio_lora(self, enabled: bool, mult: float = 1.0) -> None:
        """Toggle modality-routed AudioExpertLoRA (False => 0.000000 visual diff)."""
        with self._get_infer_lock():
            for m in self.lora_mods:
                m.enabled = enabled
                m.scaling = m.base_scaling * mult

    @staticmethod
    def _decode_b64_img(b64: str, target_wh: tuple[int, int] | None = (336, 252)) -> Image.Image:
        raw = b64.split(",", 1)[1] if b64.startswith("data:") and "," in b64 else b64
        im = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        if target_wh is not None:
            im = im.resize(target_wh, Image.Resampling.BILINEAR)
        return im

    @classmethod
    def _decode_openai_image_part(cls, part: dict[str, Any]) -> Image.Image:
        """Decode an OpenAI/HF multimodal image content part into an RGB PIL Image."""
        part_type = part.get("type", "")
        raw_src: Any = None
        if part_type in ("image_url", "input_image") or "image_url" in part:
            img_field = part.get("image_url")
            raw_src = img_field.get("url") if isinstance(img_field, dict) else img_field
        elif part_type == "image":
            raw_src = part.get("image", part.get("b64", part.get("url")))

        if isinstance(raw_src, Image.Image):
            return raw_src.convert("RGB")
        if not isinstance(raw_src, str) or not raw_src:
            raise ValueError(f"Unsupported or empty multimodal image part: {part!r}")
        if raw_src.startswith("file://"):
            return Image.open(raw_src[len("file://") :]).convert("RGB")
        if not raw_src.startswith("data:") and os.path.exists(raw_src):
            return Image.open(raw_src).convert("RGB")
        return cls._decode_b64_img(raw_src, target_wh=None)

    @classmethod
    def _prepare_openai_chat_inputs(
        cls,
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Convert pruned OpenAI messages into HF chat-template messages + decoded PIL images."""
        hf_msgs: list[dict[str, Any]] = []
        pils: list[Image.Image] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            if role == "developer":
                role = "system"
            content = msg.get("content")
            out_msg: dict[str, Any] = {"role": role}
            if isinstance(content, list):
                hf_parts: list[dict[str, Any]] = []
                for part in content:
                    if isinstance(part, dict) and (
                        part.get("type") in ("image_url", "image", "input_image") or "image_url" in part
                    ):
                        pils.append(cls._decode_openai_image_part(part))
                        hf_parts.append({"type": "image"})
                    elif isinstance(part, dict) and part.get("type") == "text":
                        hf_parts.append({"type": "text", "text": str(part.get("text", ""))})
                    elif isinstance(part, str):
                        hf_parts.append({"type": "text", "text": part})
                    elif isinstance(part, dict) and "text" in part:
                        hf_parts.append({"type": "text", "text": str(part["text"])})
                out_msg["content"] = hf_parts
            else:
                out_msg["content"] = "" if content is None else str(content)
            for extra_key in ("tool_call_id", "name"):
                if extra_key in msg and msg[extra_key] is not None:
                    out_msg[extra_key] = msg[extra_key]
            if "tool_calls" in msg and msg["tool_calls"] is not None:
                norm_tcs: list[Any] = []
                for tc in msg["tool_calls"]:
                    tc_copy = copy.deepcopy(tc)
                    if isinstance(tc_copy, dict) and isinstance(tc_copy.get("function"), dict):
                        fn = tc_copy["function"]
                        raw_args = fn.get("arguments")
                        if isinstance(raw_args, str):
                            stripped = raw_args.strip()
                            if not stripped:
                                fn["arguments"] = {}
                            else:
                                try:
                                    parsed_args = json.loads(stripped)
                                    fn["arguments"] = (
                                        parsed_args if isinstance(parsed_args, dict) else {"raw": raw_args}
                                    )
                                except Exception:
                                    fn["arguments"] = {"raw": raw_args}
                        elif raw_args is None:
                            fn["arguments"] = {}
                        elif not isinstance(raw_args, dict):
                            fn["arguments"] = {"raw": raw_args}
                    norm_tcs.append(tc_copy)
                out_msg["tool_calls"] = norm_tcs
            hf_msgs.append(out_msg)
        return hf_msgs, pils

    def session_reset(self) -> dict[str, int | bool]:
        """Reset Tiered-KV episodic memory and Spatial Top-8 visual anchor state."""
        self.vdelta.reset()
        return self.memory.reset()

    def session_add_frames(
        self,
        n_frames: int = 1,
        event_note: str = "",
        bargein_truncate_tokens: int = 0,
    ) -> dict[str, int | float]:
        """Record silent frames, Check-D barge-in truncation, or a Tier-1 closed-loop event."""
        return self.memory.append_event(
            n_frames=n_frames,
            event_note=event_note,
            bargein_truncate_tokens=bargein_truncate_tokens,
        )

    @torch.no_grad()
    def visual_stream_fused(
        self,
        image_b64: str,
        question: str = DEFAULT_DROP_CHECK_PROMPT,
        run_backfill_zeroshot: bool = True,
    ) -> dict[str, Any]:
        """Unified two-gear visual tick: Gear-1 Early-Exit + optional Check-A upper-half backfill."""
        with self._get_infer_lock():
            return self._visual_stream_fused_unlocked(image_b64, question, run_backfill_zeroshot)

    @torch.no_grad()
    def _visual_stream_fused_unlocked(
        self,
        image_b64: str,
        question: str = DEFAULT_DROP_CHECK_PROMPT,
        run_backfill_zeroshot: bool = True,
    ) -> dict[str, Any]:
        self._sync()
        t0 = time.perf_counter()
        self.set_audio_lora(False)
        self.memory.record_visual_frames(1)

        pil = self._decode_b64_img(image_b64, target_wh=(336, 252))
        msgs = [
            {
                "role": "system",
                "content": "You are a precise robotic manipulation visual inspector. Answer strictly YES or NO.",
            },
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
        ]
        tp = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = self.proc(text=[tp], images=[pil], return_tensors="pt").to(self.device)
        ids = inp["input_ids"]
        emb = self.tm.embed_tokens(ids).clone()
        pv, thw = inp["pixel_values"], inp["image_grid_thw"]
        ve = self.vlm.model.visual(pv.to(self.device, dtype=torch.bfloat16), grid_thw=thw.to(self.device))
        if isinstance(ve, tuple):
            ve = ve[0]
        elif hasattr(ve, "pooler_output"):
            ve = ve.pooler_output
        im_mask = ids == int(self.vlm.config.image_token_id)
        if int(im_mask.sum().item()) == ve.shape[0]:
            emb[im_mask] = ve.to(emb.dtype)

        vds, vdw, top8_norm = self.vdelta.update(ve, out_dtype=torch.bfloat16)

        mm_tt = inp.get("mm_token_type_ids")
        if mm_tt is None:
            mm_tt = im_mask.long()
        pos_ids, _ = self.vlm.model.get_rope_index(
            ids,
            mm_token_type_ids=mm_tt.to(self.device),
            image_grid_thw=thw.to(self.device),
            attention_mask=torch.ones_like(ids),
        )
        pos_emb = self.tm.rotary_emb(emb, pos_ids)
        seq_len = ids.shape[1]
        causal_mask = (
            torch.triu(
                torch.full((seq_len, seq_len), torch.finfo(emb.dtype).min, device=self.device, dtype=emb.dtype),
                diagonal=1,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )

        # Gear-1: Early-Exit L0 .. L_exit-1
        h = emb
        for li in range(self.exit_layer):
            layer = self.tm.layers[li]
            is_fa = hasattr(layer, "self_attn")
            out = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=(causal_mask if is_fa else None),
                position_ids=pos_ids,
                use_cache=False,
            )
            h = out[0] if isinstance(out, tuple) else out
        h_ee = self.ee16_norm(h[:, seq_len - 1, :])
        delta_in = torch.cat([h_ee, self.ee_vdelta_norm(vds), self.ee_vdelta_norm(vdw)], dim=-1)
        ee_logits = self.ee16_cls(h_ee) + self.ee_vdelta_fc2(F.gelu(self.ee_vdelta_fc1(delta_in)))
        p_ee = float(torch.softmax(ee_logits[0, :3].float(), dim=-1)[MODE_PREEMPT].item())
        self._sync()
        t_ee_ms = (time.perf_counter() - t0) * 1000.0

        # Check-A: Zero-KV-Hole Upper-Half Continuation L_exit .. L_max-1
        p_holding, p_empty, top_tok, t_backfill_ms = 0.5, 0.5, "", 0.0
        if run_backfill_zeroshot:
            t_bf = time.perf_counter()
            for li in range(self.exit_layer, self.n_layers):
                layer = self.tm.layers[li]
                is_fa = hasattr(layer, "self_attn")
                out = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=(causal_mask if is_fa else None),
                    position_ids=pos_ids,
                    use_cache=False,
                )
                h = out[0] if isinstance(out, tuple) else out
            h_last = self.tm.norm(h[:, seq_len - 1, :])
            logits = F.linear(h_last, self.lm_head_w)[0].float()
            l_yes = float(torch.logsumexp(logits[self.yes_ids], dim=0).item())
            l_no = float(torch.logsumexp(logits[self.no_ids], dim=0).item())
            probs = torch.softmax(torch.tensor([l_yes, l_no]), dim=0)
            p_holding = float(probs[0].item())
            p_empty = float(probs[1].item())
            top_tok = self.tok.decode([int(logits.argmax().item())]).strip()
            self._sync()
            t_backfill_ms = (time.perf_counter() - t_bf) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "p_preempt": round(p_ee, 4),
            "top8_vdelta": round(top8_norm, 2),
            "t_gear1_ms": round(t_ee_ms, 2),
            "hz_gear1": round(1000.0 / max(t_ee_ms, 1e-3), 1),
            "t_backfill_ms": round(t_backfill_ms, 2),
            "p_holding": round(p_holding, 4),
            "p_anomaly_empty": round(p_empty, 4),
            "top_tok": top_tok,
            "latency_ms": round(total_ms, 2),
            "hz_fused": round(1000.0 / max(total_ms, 1e-3), 1),
            "kv_stats": self.memory.stats(),
        }

    @torch.no_grad()
    def visual_shadow(
        self,
        images_b64: list[str],
        exec_state: str = "task=manipulation phase=executing",
    ) -> dict[str, Any]:
        """Run fast Gear-1 visual monitoring without upper-half backfill."""
        if not images_b64:
            return {"p_preempt": 0.0, "latency_ms": 0.0, "hz": 0.0}
        res = self.visual_stream_fused(images_b64[-1], run_backfill_zeroshot=False)
        return {
            "p_preempt": res["p_preempt"],
            "latency_ms": res["t_gear1_ms"],
            "hz": res["hz_gear1"],
            "top8_vdelta": res["top8_vdelta"],
            "exec_state": exec_state,
        }

    @torch.no_grad()
    def visual_ground(
        self,
        image_b64: str,
        target_desc: str = "the target object closest to the center of the image",
    ) -> dict[str, Any]:
        """Zero-shot normalized [0..1000] 2D bounding-box localization."""
        with self._get_infer_lock():
            return self._visual_ground_unlocked(image_b64, target_desc)

    @torch.no_grad()
    def _visual_ground_unlocked(
        self,
        image_b64: str,
        target_desc: str = "the target object closest to the center of the image",
    ) -> dict[str, Any]:
        self._sync()
        t0 = time.perf_counter()
        self.set_audio_lora(False)
        pil = self._decode_b64_img(image_b64, target_wh=(224, 224))
        msgs = [
            {
                "role": "system",
                "content": "You are a precise robotic object localizer. Return ONLY valid JSON with normalized 0-1000 coordinates.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f'Locate {target_desc}. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}'},
                ],
            },
        ]
        tp = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = self.proc(text=[tp], images=[pil], return_tensors="pt").to(self.device)
        gen = self.vlm.generate(**inp, max_new_tokens=32, do_sample=False)
        raw = self.tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        self._sync()
        ms = round((time.perf_counter() - t0) * 1000.0, 1)

        match = re.search(r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", raw)
        if match:
            x1, y1, x2, y2 = (float(match.group(i)) for i in range(1, 5))
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            return {
                "ok": True,
                "bbox_2d": [x1, y1, x2, y2],
                "cx_1000": round(cx, 1),
                "cy_1000": round(cy, 1),
                "raw": raw,
                "latency_ms": ms,
            }
        return {"ok": False, "bbox_2d": None, "cx_1000": 500.0, "cy_1000": 500.0, "raw": raw, "latency_ms": ms}

    @torch.no_grad()
    def session_turn(
        self,
        wav_b64: str = "",
        images_b64: list[str] | None = None,
        exec_state: str = "",
        n_silent_frames_since_last: int = 0,
        generate: bool = True,
        max_new_tokens: int = 96,
        record_to_tier1: bool = True,
        bargein_truncate_tokens: int = 0,
        *,
        text: str = "",
        force_preempt: bool | None = None,
    ) -> dict[str, Any]:
        """Run a full-duplex turn accepting either 16 kHz native audio (``wav_b64``) or text (``text``)."""
        with self._get_infer_lock():
            return self._session_turn_unlocked(
                wav_b64=wav_b64,
                images_b64=list(images_b64 or []),
                exec_state=exec_state,
                n_silent_frames_since_last=n_silent_frames_since_last,
                generate=generate,
                max_new_tokens=max_new_tokens,
                record_to_tier1=record_to_tier1,
                bargein_truncate_tokens=bargein_truncate_tokens,
                text=text,
                force_preempt=force_preempt,
            )

    @torch.no_grad()
    def _run_fast_audio_gate_unlocked(
        self,
        *,
        wav_b64: str,
        n_silent_frames_since_last: int = 0,
        bargein_truncate_tokens: int = 0,
    ) -> dict[str, Any]:
        """Stage-1 (~10.4-11.8 ms): decode WAV + run ``audio_tower`` + ``FAST_AUD_GATE`` probe."""
        self.memory.record_visual_frames(max(1, int(n_silent_frames_since_last)))
        if bargein_truncate_tokens > 0:
            self.memory.truncate_unspoken_tail(bargein_truncate_tokens)

        self.set_audio_lora(True)
        wav = decode_wav_bytes(base64.b64decode(wav_b64))
        self._sync()
        t0 = time.perf_counter()

        # Stage-1: ~10.9 ms FAST_AUD_GATE acoustic speech wakeup probe
        fi = self.aud_fe(wav, sampling_rate=16000, padding=False, return_attention_mask=True, return_tensors="pt")
        feats = fi["input_features"][0].to(self.device, dtype=torch.bfloat16)
        af = self.audio_tower(
            feats,
            feature_lens=torch.tensor([feats.shape[-1]], device=self.device),
        ).last_hidden_state.detach()
        af32 = af.float()
        w_a = torch.softmax(self.fast_aud_attn(af32), dim=0)
        aud_pool = (w_a * af32).sum(dim=0, keepdim=True)
        p_fast = float(torch.softmax(self.fast_aud_mlp(aud_pool)[0], dim=-1)[MODE_PREEMPT].item())
        self._sync()
        t_fast_ms = (time.perf_counter() - t0) * 1000.0
        fast_thresh = float(getattr(getattr(self, "config", None), "audio_fast_thresh", DEFAULT_AUDIO_FAST_THRESH))
        fast_preempt = bool(p_fast >= fast_thresh)
        return {
            "af": af,
            "aud_pool": aud_pool,
            "p_fast": p_fast,
            "fast_preempt": fast_preempt,
            "t_fast_ms": t_fast_ms,
            "t0": t0,
        }

    @torch.no_grad()
    def _run_semantic_audio_gate_unlocked(
        self,
        stage1: dict[str, Any],
        *,
        images_b64: list[str],
        exec_state: str = "",
    ) -> dict[str, Any]:
        """Stage-2 (~50 ms): reuse Stage-1 ``af``/``aud_pool`` (zero duplicate ``audio_tower``) for CTC + AUDIO_EE."""
        # Re-assert AudioExpertLoRA in case another thread ran visual/S2 while lock was released after fast_gate
        self.set_audio_lora(True)
        af = stage1["af"]
        aud_pool = stage1["aud_pool"]
        p_fast = float(stage1["p_fast"])
        t_fast_ms = float(stage1["t_fast_ms"])
        t0 = float(stage1["t0"])

        # Stage-2: CTCAudioBridge + Gear-1 AUDIO_EE semantic preemption gate
        t1 = time.perf_counter()
        ae, ctc_ids = self._build_audio_embeds_unlocked(af)
        ctc_txt = self.tok.decode(ctc_ids, skip_special_tokens=True).strip()
        n_aud_toks = int(ae.shape[0])

        pils = [self._decode_b64_img(x, target_wh=(336, 252)) for x in images_b64[-2:]]
        msgs: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
        for hm in self.memory.tier1_history[-16:]:
            msgs.append({"role": hm["role"], "content": hm["content"]})
        user_blks: list[dict[str, Any]] = [
            {"type": "text", "text": f"[EXEC_STATE] {exec_state}\n[HUMAN_AUDIO] {self.audio_tok_str * n_aud_toks}\n"}
        ]
        for _ in pils:
            user_blks.append({"type": "image"})
        msgs.append({"role": "user", "content": user_blks})

        tp = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = self.proc(text=[tp], images=(pils if pils else None), return_tensors="pt").to(self.device)
        ids = inp["input_ids"]
        emb = self.tm.embed_tokens(ids).clone()
        pv, thw = inp.get("pixel_values"), inp.get("image_grid_thw")
        vds = torch.zeros((1, self.H), dtype=torch.bfloat16, device=self.device)
        vdw = torch.zeros((1, self.H), dtype=torch.bfloat16, device=self.device)

        if pv is not None and thw is not None:
            ve = self.vlm.model.visual(pv.to(self.device, dtype=torch.bfloat16), grid_thw=thw.to(self.device))
            if isinstance(ve, tuple):
                ve = ve[0]
            elif hasattr(ve, "pooler_output"):
                ve = ve.pooler_output
            im_mask = ids == int(self.vlm.config.image_token_id)
            if int(im_mask.sum().item()) == ve.shape[0]:
                emb[im_mask] = ve.to(emb.dtype)

        aud_mask = ids == self.audio_tok_id
        if int(aud_mask.sum().item()) == n_aud_toks:
            emb[aud_mask] = ae.to(emb.dtype)

        mm_tt = inp.get("mm_token_type_ids")
        if mm_tt is None:
            mm_tt = (ids == int(self.vlm.config.image_token_id)).long()
        pos_ids, _ = self.vlm.model.get_rope_index(
            ids,
            mm_token_type_ids=mm_tt.to(self.device),
            image_grid_thw=(thw.to(self.device) if thw is not None else None),
            attention_mask=torch.ones_like(ids),
        )
        pos_emb = self.tm.rotary_emb(emb, pos_ids)
        seq_len = ids.shape[1]
        causal_mask = (
            torch.triu(
                torch.full((seq_len, seq_len), torch.finfo(emb.dtype).min, device=self.device, dtype=emb.dtype),
                diagonal=1,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )

        h = emb
        for li in range(self.exit_layer):
            layer = self.tm.layers[li]
            is_fa = hasattr(layer, "self_attn")
            out = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=(causal_mask if is_fa else None),
                position_ids=pos_ids,
                use_cache=False,
            )
            h = out[0] if isinstance(out, tuple) else out
        h_ee = self.ee16_norm(h[:, seq_len - 1, :])
        delta_in = torch.cat([h_ee, self.ee_vdelta_norm(vds), self.ee_vdelta_norm(vdw)], dim=-1)
        ee_logits = (
            self.ee16_cls(h_ee) + self.ee_vdelta_fc2(F.gelu(self.ee_vdelta_fc1(delta_in)))
        ).float() + self.ee_aud_fc2(F.gelu(self.ee_aud_fc1(aud_pool)))
        p_ee = float(torch.softmax(ee_logits[0, :3], dim=-1)[MODE_PREEMPT].item())
        self._sync()
        t_ee_ms = (time.perf_counter() - t1) * 1000.0
        gate_ms = (time.perf_counter() - t0) * 1000.0

        cfg = getattr(self, "config", None)
        acoustic_preempt, homophone_guarded = evaluate_audio_preempt_gate(
            p_fast,
            p_ee,
            fast_thresh=getattr(cfg, "audio_fast_thresh", DEFAULT_AUDIO_FAST_THRESH),
            ee_thresh=getattr(cfg, "audio_ee_thresh", DEFAULT_AUDIO_EE_THRESH),
            low_fast_cutoff=getattr(cfg, "audio_low_fast_cutoff", DEFAULT_AUDIO_LOW_FAST_CUTOFF),
            low_fast_ee_thresh=getattr(cfg, "audio_low_fast_ee_thresh", DEFAULT_AUDIO_LOW_FAST_EE_THRESH),
        )
        return {
            "input_mode": "audio",
            "p_fast": p_fast,
            "p_ee": p_ee,
            "t_fast_ms": t_fast_ms,
            "t_ee_ms": t_ee_ms,
            "gate_ms": gate_ms,
            "ctc_txt": ctc_txt,
            "pils": pils,
            "acoustic_preempt": acoustic_preempt,
            "homophone_guarded": homophone_guarded,
        }

    @torch.no_grad()
    def _run_audio_gate_unlocked(
        self,
        *,
        wav_b64: str,
        images_b64: list[str],
        exec_state: str = "",
        n_silent_frames_since_last: int = 0,
        bargein_truncate_tokens: int = 0,
    ) -> dict[str, Any]:
        """Run Stage-1 FAST_AUD_GATE + Stage-2 CTCAudioBridge/AUDIO_EE once and return gate state."""
        stage1 = self._run_fast_audio_gate_unlocked(
            wav_b64=wav_b64,
            n_silent_frames_since_last=n_silent_frames_since_last,
            bargein_truncate_tokens=bargein_truncate_tokens,
        )
        return self._run_semantic_audio_gate_unlocked(
            stage1,
            images_b64=images_b64,
            exec_state=exec_state,
        )

    @torch.no_grad()
    def _run_text_gate_unlocked(
        self,
        *,
        text: str,
        images_b64: list[str],
        exec_state: str = "",
        n_silent_frames_since_last: int = 0,
        bargein_truncate_tokens: int = 0,
        force_preempt: bool | None = None,
    ) -> dict[str, Any]:
        """Run Gear-1 Early-Exit semantic preemption gate for a text turn with AudioExpertLoRA disabled."""
        self.memory.record_visual_frames(max(1, int(n_silent_frames_since_last)))
        if bargein_truncate_tokens > 0:
            self.memory.truncate_unspoken_tail(bargein_truncate_tokens)

        self.set_audio_lora(False)
        text_clean = str(text or "").strip()
        self._sync()
        t0 = time.perf_counter()

        pils = [self._decode_b64_img(x, target_wh=(336, 252)) for x in images_b64[-2:]]
        msgs: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
        for hm in self.memory.tier1_history[-16:]:
            msgs.append({"role": hm["role"], "content": hm["content"]})
        user_blks: list[dict[str, Any]] = [
            {"type": "text", "text": f"[EXEC_STATE] {exec_state}\n[HUMAN_TEXT] {text_clean}\n"}
        ]
        for _ in pils:
            user_blks.append({"type": "image"})
        msgs.append({"role": "user", "content": user_blks})

        tp = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        inp = self.proc(text=[tp], images=(pils if pils else None), return_tensors="pt").to(self.device)
        ids = inp["input_ids"]
        emb = self.tm.embed_tokens(ids).clone()
        pv, thw = inp.get("pixel_values"), inp.get("image_grid_thw")
        vds = torch.zeros((1, self.H), dtype=torch.bfloat16, device=self.device)
        vdw = torch.zeros((1, self.H), dtype=torch.bfloat16, device=self.device)

        if pv is not None and thw is not None:
            ve = self.vlm.model.visual(pv.to(self.device, dtype=torch.bfloat16), grid_thw=thw.to(self.device))
            if isinstance(ve, tuple):
                ve = ve[0]
            elif hasattr(ve, "pooler_output"):
                ve = ve.pooler_output
            im_mask = ids == int(self.vlm.config.image_token_id)
            if int(im_mask.sum().item()) == ve.shape[0]:
                emb[im_mask] = ve.to(emb.dtype)

        mm_tt = inp.get("mm_token_type_ids")
        if mm_tt is None:
            mm_tt = (ids == int(self.vlm.config.image_token_id)).long()
        pos_ids, _ = self.vlm.model.get_rope_index(
            ids,
            mm_token_type_ids=mm_tt.to(self.device),
            image_grid_thw=(thw.to(self.device) if thw is not None else None),
            attention_mask=torch.ones_like(ids),
        )
        pos_emb = self.tm.rotary_emb(emb, pos_ids)
        seq_len = ids.shape[1]
        causal_mask = (
            torch.triu(
                torch.full((seq_len, seq_len), torch.finfo(emb.dtype).min, device=self.device, dtype=emb.dtype),
                diagonal=1,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )

        h = emb
        for li in range(self.exit_layer):
            layer = self.tm.layers[li]
            is_fa = hasattr(layer, "self_attn")
            out = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=(causal_mask if is_fa else None),
                position_ids=pos_ids,
                use_cache=False,
            )
            h = out[0] if isinstance(out, tuple) else out
        h_ee = self.ee16_norm(h[:, seq_len - 1, :])
        delta_in = torch.cat([h_ee, self.ee_vdelta_norm(vds), self.ee_vdelta_norm(vdw)], dim=-1)
        ee_logits = (
            self.ee16_cls(h_ee) + self.ee_vdelta_fc2(F.gelu(self.ee_vdelta_fc1(delta_in)))
        ).float()
        p_ee = float(torch.softmax(ee_logits[0, :3], dim=-1)[MODE_PREEMPT].item())
        self._sync()
        gate_ms = (time.perf_counter() - t0) * 1000.0

        ee_thresh = float(getattr(self.config, "audio_ee_thresh", DEFAULT_AUDIO_EE_THRESH))
        preempt_hit = bool(force_preempt) if force_preempt is not None else bool(p_ee >= ee_thresh)
        return {
            "input_mode": "text",
            "p_fast": 0.0,
            "p_ee": p_ee,
            "t_fast_ms": 0.0,
            "t_ee_ms": gate_ms,
            "gate_ms": gate_ms,
            "ctc_txt": text_clean,
            "pils": pils,
            "acoustic_preempt": preempt_hit,
            "homophone_guarded": False,
        }

    def _finalize_audio_turn(
        self,
        gate: dict[str, Any],
        *,
        exec_state: str,
        generate: bool,
        max_new_tokens: int,
        record_to_tier1: bool,
    ) -> dict[str, Any]:
        """Run optional Gear-2 phase (skipping empty-audio silence/noise) and assemble turn dict."""
        p_fast = float(gate["p_fast"])
        p_ee = float(gate["p_ee"])
        t_fast_ms = float(gate["t_fast_ms"])
        t_ee_ms = float(gate["t_ee_ms"])
        gate_ms = float(gate["gate_ms"])
        ctc_txt = str(gate["ctc_txt"])
        pils: list[Image.Image] = gate["pils"]
        acoustic_preempt = bool(gate["acoustic_preempt"])
        homophone_guarded = bool(gate["homophone_guarded"])

        pred_txt = ""
        t_gen_ms = 0.0
        vis_rejected = False
        vis_reject_vetoed = False
        guardrail_triggered = False
        gear2_skipped = False

        if generate:
            if not acoustic_preempt and not ctc_txt:
                # Skip Gear-2 on empty silence/background noise (0 ms overhead)
                gear2_skipped = True
            else:
                pred_txt, vis_rejected, guardrail_triggered, t_gen_ms, vis_reject_vetoed = (
                    self._run_gear2_detailed(
                        ctc_txt=ctc_txt,
                        exec_state=exec_state,
                        is_preempt=acoustic_preempt,
                        images=pils,
                        max_new_tokens=max_new_tokens,
                    )
                )
                if record_to_tier1:
                    mem_tag = (
                        "VISUAL_REJECT"
                        if vis_rejected
                        else ("PREEMPT" if acoustic_preempt else "NON_PREEMPT_CHAT")
                    )
                    self.memory.append_turn(
                        user_content=f"[{exec_state} | {mem_tag}] {ctc_txt}",
                        assistant_content=pred_txt,
                    )

        grounded_preempt = bool(acoustic_preempt and not vis_rejected)
        return {
            "input_mode": str(gate.get("input_mode", "audio")),
            "p_fast": round(p_fast, 4),
            "p_audio_ee": round(p_ee, 4),
            "preempt": grounded_preempt,
            "acoustic_preempt": acoustic_preempt,
            "grounded_preempt": grounded_preempt,
            "homophone_guarded": homophone_guarded,
            "gear2_skipped": gear2_skipped,
            "visual_rejected": bool(vis_rejected),
            "visual_reject_vetoed": bool(vis_reject_vetoed),
            "guardrail_triggered": bool(guardrail_triggered),
            "t_fast_ms": round(t_fast_ms, 2),
            "t_audio_ee_ms": round(t_ee_ms, 2),
            "gate_ms": round(gate_ms, 2),
            "t_gen_ms": round(t_gen_ms, 1),
            "ctc_transcript": ctc_txt,
            "text": pred_txt,
            "kv_stats": self.memory.stats(),
        }

    @torch.no_grad()
    def _run_turn_gate_unlocked(
        self,
        *,
        wav_b64: str,
        text: str,
        images_b64: list[str],
        exec_state: str,
        n_silent_frames_since_last: int,
        bargein_truncate_tokens: int,
        force_preempt: bool | None,
    ) -> dict[str, Any]:
        has_wav = bool((wav_b64 or "").strip())
        has_text = bool((text or "").strip())
        if has_wav:
            gate = self._run_audio_gate_unlocked(
                wav_b64=wav_b64,
                images_b64=images_b64,
                exec_state=exec_state,
                n_silent_frames_since_last=n_silent_frames_since_last,
                bargein_truncate_tokens=bargein_truncate_tokens,
            )
            if force_preempt is not None:
                gate["acoustic_preempt"] = bool(force_preempt)
            return gate
        if has_text:
            return self._run_text_gate_unlocked(
                text=text,
                images_b64=images_b64,
                exec_state=exec_state,
                n_silent_frames_since_last=n_silent_frames_since_last,
                bargein_truncate_tokens=bargein_truncate_tokens,
                force_preempt=force_preempt,
            )
        raise ValueError("Either 'wav_b64' or 'text' must be provided.")

    @torch.no_grad()
    def _session_turn_unlocked(
        self,
        wav_b64: str = "",
        images_b64: list[str] | None = None,
        exec_state: str = "",
        n_silent_frames_since_last: int = 0,
        generate: bool = True,
        max_new_tokens: int = 96,
        record_to_tier1: bool = True,
        bargein_truncate_tokens: int = 0,
        *,
        text: str = "",
        force_preempt: bool | None = None,
    ) -> dict[str, Any]:
        gate = self._run_turn_gate_unlocked(
            wav_b64=wav_b64,
            text=text,
            images_b64=list(images_b64 or []),
            exec_state=exec_state,
            n_silent_frames_since_last=n_silent_frames_since_last,
            bargein_truncate_tokens=bargein_truncate_tokens,
            force_preempt=force_preempt,
        )
        return self._finalize_audio_turn(
            gate,
            exec_state=exec_state,
            generate=generate,
            max_new_tokens=max_new_tokens,
            record_to_tier1=record_to_tier1,
        )

    @torch.no_grad()
    def session_turn_stream(
        self,
        wav_b64: str = "",
        images_b64: list[str] | None = None,
        exec_state: str = "",
        n_silent_frames_since_last: int = 0,
        generate: bool = True,
        max_new_tokens: int = 96,
        record_to_tier1: bool = True,
        bargein_truncate_tokens: int = 0,
        *,
        text: str = "",
        force_preempt: bool | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Single-RTT streaming audio/text turn yielding optional ``('fast_gate', ...)``, ``('gate', ...)``, optional ``('reply', ...)``, ``('done', ...)``.

        For 16 kHz audio inputs, Stage-1 ``FAST_AUD_GATE`` runs first (~11 ms) and immediately
        yields ``('fast_gate', ...)`` outside the inference lock; Stage-2 then reuses the
        Stage-1 ``audio_tower`` features (zero duplicate audio forward) to emit ``('gate', ...)``
        (~60 ms), followed by optional Gear-2 ``('reply', ...)`` and ``('done', ...)``.
        """
        has_wav = bool((wav_b64 or "").strip())
        has_text = bool((text or "").strip())
        img_list = list(images_b64 or [])
        if not has_wav and not has_text:
            raise ValueError("Either 'wav_b64' or 'text' must be provided.")

        if has_wav:
            with self._get_infer_lock():
                stage1 = self._run_fast_audio_gate_unlocked(
                    wav_b64=wav_b64,
                    n_silent_frames_since_last=n_silent_frames_since_last,
                    bargein_truncate_tokens=bargein_truncate_tokens,
                )
            fast_preempt = bool(force_preempt) if force_preempt is not None else bool(stage1["fast_preempt"])
            # Yield ~11 ms fast_gate outside lock so robot clients can trigger early E-stop immediately
            yield (
                "fast_gate",
                {
                    "input_mode": "audio",
                    "p_fast": round(float(stage1["p_fast"]), 4),
                    "fast_preempt": fast_preempt,
                    "preempt": fast_preempt,
                    "t_fast_ms": round(float(stage1["t_fast_ms"]), 2),
                },
            )
            with self._get_infer_lock():
                gate = self._run_semantic_audio_gate_unlocked(
                    stage1,
                    images_b64=img_list,
                    exec_state=exec_state,
                )
                if force_preempt is not None:
                    gate["acoustic_preempt"] = bool(force_preempt)
                will_generate = bool(generate and (gate["acoustic_preempt"] or bool(gate["ctc_txt"])))
                gate_payload = {
                    "input_mode": str(gate.get("input_mode", "audio")),
                    "p_fast": round(float(gate["p_fast"]), 4),
                    "p_audio_ee": round(float(gate["p_ee"]), 4),
                    "p_ee": round(float(gate["p_ee"]), 4),
                    "preempt": bool(gate["acoustic_preempt"]),
                    "acoustic_preempt": bool(gate["acoustic_preempt"]),
                    "homophone_guarded": bool(gate["homophone_guarded"]),
                    "ctc_transcript": str(gate["ctc_txt"]),
                    "ctc_txt": str(gate["ctc_txt"]),
                    "t_fast_ms": round(float(gate["t_fast_ms"]), 2),
                    "t_audio_ee_ms": round(float(gate["t_ee_ms"]), 2),
                    "gate_ms": round(float(gate["gate_ms"]), 2),
                    "will_generate": will_generate,
                    "kv_stats": self.memory.stats(),
                }
        else:
            with self._get_infer_lock():
                gate = self._run_text_gate_unlocked(
                    text=text,
                    images_b64=img_list,
                    exec_state=exec_state,
                    n_silent_frames_since_last=n_silent_frames_since_last,
                    bargein_truncate_tokens=bargein_truncate_tokens,
                    force_preempt=force_preempt,
                )
                will_generate = bool(generate and (gate["acoustic_preempt"] or bool(gate["ctc_txt"])))
                gate_payload = {
                    "input_mode": str(gate.get("input_mode", "text")),
                    "p_fast": round(float(gate["p_fast"]), 4),
                    "p_audio_ee": round(float(gate["p_ee"]), 4),
                    "p_ee": round(float(gate["p_ee"]), 4),
                    "preempt": bool(gate["acoustic_preempt"]),
                    "acoustic_preempt": bool(gate["acoustic_preempt"]),
                    "homophone_guarded": bool(gate["homophone_guarded"]),
                    "ctc_transcript": str(gate["ctc_txt"]),
                    "ctc_txt": str(gate["ctc_txt"]),
                    "t_fast_ms": round(float(gate["t_fast_ms"]), 2),
                    "t_audio_ee_ms": round(float(gate["t_ee_ms"]), 2),
                    "gate_ms": round(float(gate["gate_ms"]), 2),
                    "will_generate": will_generate,
                    "kv_stats": self.memory.stats(),
                }
        # Yield gate outside lock so robot client receives semantic confirmation / E-stop immediately
        yield ("gate", gate_payload)

        with self._get_infer_lock():
            final_res = self._finalize_audio_turn(
                gate,
                exec_state=exec_state,
                generate=generate,
                max_new_tokens=max_new_tokens,
                record_to_tier1=record_to_tier1,
            )

        if will_generate:
            yield (
                "reply",
                {
                    "text": final_res["text"],
                    "preempt": final_res["preempt"],
                    "acoustic_preempt": final_res["acoustic_preempt"],
                    "grounded_preempt": final_res["grounded_preempt"],
                    "visual_rejected": final_res["visual_rejected"],
                    "visual_reject_vetoed": final_res["visual_reject_vetoed"],
                    "guardrail_triggered": final_res["guardrail_triggered"],
                    "t_gen_ms": final_res["t_gen_ms"],
                },
            )
        yield ("done", final_res)

    @torch.no_grad()
    def _run_gear2(
        self,
        *,
        ctc_txt: str,
        exec_state: str,
        is_preempt: bool,
        images: list[Image.Image] | None = None,
        max_new_tokens: int = 96,
    ) -> tuple[str, bool, bool, float]:
        """Run Gear-2 with attached camera frames, validated [VISUAL_REJECT], and GUI guardrail."""
        pred_txt, vis_rejected, guardrail_triggered, t_gen_ms, _ = self._run_gear2_detailed(
            ctc_txt=ctc_txt,
            exec_state=exec_state,
            is_preempt=is_preempt,
            images=images,
            max_new_tokens=max_new_tokens,
        )
        return pred_txt, vis_rejected, guardrail_triggered, t_gen_ms

    @torch.no_grad()
    def _run_gear2_detailed(
        self,
        *,
        ctc_txt: str,
        exec_state: str,
        is_preempt: bool,
        images: list[Image.Image] | None = None,
        max_new_tokens: int = 96,
    ) -> tuple[str, bool, bool, float, bool]:
        """Internal Gear-2 runner returning ``(text, visual_rejected, guardrail_triggered, ms, vetoed)``."""
        with self._get_infer_lock():
            t2 = time.perf_counter()
            self.set_audio_lora(False)
            mem_block = self.memory.format_ledger(max_pairs=8)
            gate_tag = "PREEMPT" if is_preempt else "NON_PREEMPT_CHAT"
            g2_images = list(images[-2:]) if images else []

            g2_user = (
                f"[TIER1_MEMORY]\n{mem_block}\n\n"
                f"[EXEC_STATE] {exec_state} | [AUDIO_GATE] {gate_tag}\n"
                f"[CTC_AUDIO_STREAM] {ctc_txt}"
            )
            if g2_images:
                g2_user_content: Any = [{"type": "image"} for _ in g2_images] + [
                    {"type": "text", "text": g2_user}
                ]
            else:
                g2_user_content = g2_user

            def _invoke(sys_prompt: str, gen_kwargs: dict[str, Any]) -> str:
                g2_msgs = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": g2_user_content},
                ]
                g2_tp = (
                    self.proc.apply_chat_template(g2_msgs, tokenize=False, add_generation_prompt=True)
                    + "<think>\n</think>\n"
                )
                g2_inp = self.proc(
                    text=[g2_tp],
                    images=(g2_images if g2_images else None),
                    return_tensors="pt",
                ).to(self.device)
                gen = self.vlm.generate(**g2_inp, **gen_kwargs)
                return self.tok.decode(
                    gen[0][g2_inp["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                ).strip()

            token_cap = min(max(1, int(max_new_tokens)), 96)
            raw_txt = _invoke(GEAR2_SYSTEM_PROMPT, {"max_new_tokens": token_cap, "do_sample": False})

            guardrail_triggered = False
            if _is_malformed_gear2_output(raw_txt):
                guardrail_triggered = True
                logger.warning("Gear-2 guardrail triggered on malformed output: %r", raw_txt[:160])
                retry_txt = _invoke(
                    GEAR2_STRICT_RETRY_PROMPT,
                    {
                        "max_new_tokens": token_cap,
                        "do_sample": True,
                        "temperature": 0.2,
                        "top_p": 0.9,
                    },
                )
                if _is_malformed_gear2_output(retry_txt) or not retry_txt.strip():
                    logger.warning(
                        "Gear-2 retry still malformed (%r); using deterministic fallback.",
                        retry_txt[:160],
                    )
                    raw_txt = _build_safe_gear2_fallback(ctc_txt, gate_tag)
                else:
                    raw_txt = retry_txt

            pred_txt, vis_rejected, vis_reject_vetoed, needs_bare_recovery = _validate_visual_reject(
                raw_txt,
                is_preempt=is_preempt,
            )
            if needs_bare_recovery:
                logger.warning(
                    "Gear-2 emitted bare [VISUAL_REJECT] (%r) on gate=%s; retrying for spoken response.",
                    raw_txt[:80],
                    gate_tag,
                )
                retry_txt = _invoke(
                    GEAR2_STRICT_RETRY_PROMPT,
                    {
                        "max_new_tokens": token_cap,
                        "do_sample": True,
                        "temperature": 0.2,
                        "top_p": 0.9,
                    },
                )
                if _is_malformed_gear2_output(retry_txt):
                    guardrail_triggered = True
                    pred_txt = _build_safe_gear2_fallback(ctc_txt, gate_tag)
                    vis_rejected = False
                else:
                    r_clean, r_rej, r_veto, r_bare = _validate_visual_reject(
                        retry_txt,
                        is_preempt=is_preempt,
                    )
                    if r_bare or len(r_clean.strip()) < 4:
                        pred_txt = _build_safe_gear2_fallback(ctc_txt, gate_tag)
                        vis_rejected = False
                    else:
                        pred_txt = r_clean
                        vis_rejected = r_rej
                        vis_reject_vetoed = vis_reject_vetoed or r_veto

            if not pred_txt:
                pred_txt = _build_safe_gear2_fallback(ctc_txt, gate_tag)

            self._sync()
            t_gen_ms = (time.perf_counter() - t2) * 1000.0
            return pred_txt, vis_rejected, guardrail_triggered, t_gen_ms, vis_reject_vetoed

    @torch.no_grad()
    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "uniduplex",
        max_tokens: int = 512,
        temperature: float | None = DEFAULT_S2_TEMPERATURE,
        top_p: float | None = DEFAULT_S2_TOP_P,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        max_visual_frames: int | None = None,
        enable_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        collapse_repeated_look_turns_flag: bool | None = None,
        collapse_repeated_action_cycles_flag: bool | None = None,
    ) -> dict[str, Any]:
        """OpenAI-compatible S2 multi-turn multimodal completion with O(1) eviction & tool parsing."""
        with self._get_infer_lock():
            self._sync()
            t0 = time.perf_counter()
            self.set_audio_lora(False)

            do_collapse = (
                self.config.s2_collapse_repeat_look
                if collapse_repeated_look_turns_flag is None
                else bool(collapse_repeated_look_turns_flag)
            )
            if do_collapse:
                working_msgs, collapse_stats = collapse_repeated_look_turns(messages)
            else:
                working_msgs = messages
                collapse_stats = {"collapsed_turns": 0, "collapsed_runs": 0}

            do_cycle_collapse = (
                getattr(self.config, "s2_collapse_repeat_cycles", DEFAULT_S2_COLLAPSE_REPEAT_CYCLES)
                if collapse_repeated_action_cycles_flag is None
                else bool(collapse_repeated_action_cycles_flag)
            )
            if do_cycle_collapse:
                working_msgs, cycle_stats = collapse_repeated_action_cycles(working_msgs)
            else:
                cycle_stats = {"collapsed_cycle_turns": 0, "collapsed_cycle_runs": 0}

            frame_cap = (
                self.config.s2_max_visual_frames
                if max_visual_frames is None
                else max(0, int(max_visual_frames))
            )
            pruned_msgs, evict_stats = evict_old_visual_frames(working_msgs, max_visual_frames=frame_cap)
            if (
                evict_stats["evicted_images"] > 0
                or collapse_stats["collapsed_turns"] > 0
                or cycle_stats["collapsed_cycle_turns"] > 0
            ):
                logger.info(
                    "S2 Tiered-KV compaction: total_imgs=%d kept=%d evicted=%d (cap=%d) "
                    "| collapsed_look_turns=%d | collapsed_cycle_turns=%d",
                    evict_stats["total_images"],
                    evict_stats["kept_images"],
                    evict_stats["evicted_images"],
                    evict_stats["max_visual_frames"],
                    collapse_stats["collapsed_turns"],
                    cycle_stats["collapsed_cycle_turns"],
                )

            hf_msgs, pils = self._prepare_openai_chat_inputs(pruned_msgs)
            template_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if tools:
                template_kwargs["tools"] = tools
            tp = self.proc.apply_chat_template(hf_msgs, **template_kwargs)
            if not enable_thinking:
                tp += "<think>\n</think>\n"

            # Temporarily raise image processor max_pixels for high-res S2 SoM frames,
            # then always restore so Gear-1 30 Hz monitoring stays fast and untouched.
            img_proc = getattr(self.proc, "image_processor", None)
            had_max_pixels = img_proc is not None and hasattr(img_proc, "max_pixels")
            orig_max_pixels = getattr(img_proc, "max_pixels", None) if had_max_pixels else None
            img_size = getattr(img_proc, "size", None) if img_proc is not None else None
            had_longest_edge = isinstance(img_size, dict) and "longest_edge" in img_size
            orig_longest_edge = img_size["longest_edge"] if had_longest_edge else None
            s2_px = int(getattr(self.config, "s2_max_pixels", DEFAULT_S2_MAX_PIXELS))
            try:
                if pils and img_proc is not None and s2_px > 0:
                    if had_max_pixels:
                        img_proc.max_pixels = s2_px
                    if had_longest_edge:
                        img_size["longest_edge"] = s2_px
                inp = self.proc(
                    text=[tp],
                    images=(pils if pils else None),
                    return_tensors="pt",
                ).to(self.device)
            finally:
                if had_max_pixels:
                    img_proc.max_pixels = orig_max_pixels
                if had_longest_edge:
                    img_size["longest_edge"] = orig_longest_edge

            eff_rep_penalty = (
                getattr(self.config, "s2_repetition_penalty", DEFAULT_S2_REPETITION_PENALTY)
                if repetition_penalty is None
                else repetition_penalty
            )
            gen_kwargs = build_generation_kwargs(
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=eff_rep_penalty,
            )
            gen = self.vlm.generate(**inp, **gen_kwargs)
            prompt_tokens = int(inp["input_ids"].shape[1])
            new_ids = gen[0][prompt_tokens:]
            completion_tokens = int(new_ids.shape[0])
            raw_content = self.tok.decode(new_ids, skip_special_tokens=True).strip()

            clean_content, parsed_tool_calls = parse_qwen_tool_calls(raw_content)
            if parsed_tool_calls:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": clean_content,
                    "tool_calls": parsed_tool_calls,
                }
                finish_reason = "tool_calls"
            else:
                assistant_msg = {"role": "assistant", "content": raw_content}
                finish_reason = "length" if completion_tokens >= gen_kwargs["max_new_tokens"] else "stop"

            self._sync()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_msg,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "uniduplex_meta": {
                    "evicted_images": evict_stats["evicted_images"],
                    "kept_images": evict_stats["kept_images"],
                    "total_images": evict_stats["total_images"],
                    "max_visual_frames": evict_stats["max_visual_frames"],
                    "collapsed_look_turns": collapse_stats["collapsed_turns"],
                    "collapsed_look_runs": collapse_stats["collapsed_runs"],
                    "collapsed_cycle_turns": cycle_stats["collapsed_cycle_turns"],
                    "collapsed_cycle_runs": cycle_stats["collapsed_cycle_runs"],
                    "tool_calls_parsed": len(parsed_tool_calls),
                    "tool_choice": tool_choice,
                    "sampling": gen_kwargs,
                    "latency_ms": round(latency_ms, 1),
                },
            }

    # ------------------------------------------------------------------
    # Generic Streaming Primitives: Fast-Gate Probe, Native Audio Plan,
    # and Low-Latency Constrained Plan
    # ------------------------------------------------------------------

    def _build_audio_embeds_unlocked(self, af: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """Invoke ``CTCAudioBridge.build_embeds`` with optional checkpoint ``soft_keep_tau``."""
        soft_tau = getattr(self, "soft_keep_tau", None)
        if soft_tau is not None:
            try:
                return self.bridge.build_embeds(
                    af, self.lm_head_w, self.embed_w, soft_keep_tau=soft_tau
                )
            except TypeError:
                pass
        return self.bridge.build_embeds(af, self.lm_head_w, self.embed_w)

    def _get_xgrammar_compiler(self) -> Any | None:
        """Lazily initialize optional ``xgrammar`` regex compiler (returns ``None`` if unavailable)."""
        sentinel = getattr(self, "_xgrammar_cache_init", False)
        if sentinel:
            return getattr(self, "_xgrammar_cache", None)
        self._xgrammar_cache_init = True
        try:
            import functools
            import xgrammar as xg

            eos = getattr(getattr(self.vlm, "generation_config", None), "eos_token_id", None)
            eos_ids = [eos] if isinstance(eos, int) else (list(eos) if eos is not None else [])
            comp = xg.GrammarCompiler(
                xg.TokenizerInfo.from_huggingface(
                    self.tok, vocab_size=self.lm_head_w.shape[0], stop_token_ids=eos_ids
                )
            )
            self._xgrammar_cache = (xg, functools.lru_cache(maxsize=8)(comp.compile_regex))
        except Exception:
            self._xgrammar_cache = None
        return self._xgrammar_cache

    @torch.no_grad()
    def fast_audio_gate(
        self,
        wav_b64: str,
        *,
        include_ctc: bool = True,
    ) -> dict[str, Any]:
        """Ultra-fast (~8-15 ms) Stage-1 acoustic ``fast_gate`` + optional raw CTC probe.

        Runs zero LLM layers, making it suitable for 200 ms sliding-window mid-utterance
        barge-in probing during active robot motion. Always restores ``AudioExpertLoRA=False``.
        """
        t0 = time.perf_counter()
        with self._get_infer_lock():
            try:
                stage1 = self._run_fast_audio_gate_unlocked(
                    wav_b64=wav_b64,
                    n_silent_frames_since_last=0,
                    bargein_truncate_tokens=0,
                )
                ctc_raw = ""
                if include_ctc:
                    _, ctc_ids = self._build_audio_embeds_unlocked(stage1["af"])
                    ctc_raw = self.tok.decode(ctc_ids, skip_special_tokens=True).strip()
            finally:
                self.set_audio_lora(False)
        return {
            "p_fast": round(float(stage1["p_fast"]), 4),
            "fast_preempt": bool(stage1["fast_preempt"]),
            "t_fast_ms": round(float(stage1["t_fast_ms"]), 2),
            "ctc_raw": ctc_raw,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def native_audio_plan(
        self,
        wav_b64: str,
        *,
        system_prompt: str = "",
        user_prefix: str = "",
        user_suffix: str = "",
        images_b64: list[str] | None = None,
        mode: str = "native_nolora",
        max_tokens: int = 120,
        regex: str | None = None,
    ) -> dict[str, Any]:
        """Single-pass continuous-audio planning directly into any caller-defined prompt.

        Splices ``CTCAudioBridge`` continuous embeddings ``ae`` (soft lexical embeddings +
        acoustic residuals) into ``inputs_embeds`` alongside optional camera frames so the
        frozen VLM backbone generates structured JSON/DSL plans in one forward pass without
        discrete ASR text handoff.

        Modes:
          - ``native_nolora`` (default): ``AudioExpertLoRA=False`` during prefill & decode;
            preserves 100% frozen instruction/JSON compliance while keeping continuous ``ae``.
          - ``native_prefill_lora``: ``AudioExpertLoRA=True`` during prefill, disabled after
            prefill for clean structured decoding.
          - ``native_full``: ``AudioExpertLoRA=True`` throughout prefill & decode.
        """
        valid_modes = ("native_nolora", "native_prefill_lora", "native_full")
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {valid_modes}.")

        try:
            from transformers import LogitsProcessor, LogitsProcessorList
        except ImportError:  # pragma: no cover - minimal CPU unit-test fallback
            LogitsProcessor = object  # type: ignore[assignment,misc]

            class LogitsProcessorList(list):  # type: ignore[no-redef]
                pass

        class _TurnOffLoRAAfterPrefill(LogitsProcessor):  # type: ignore[misc]
            def __init__(self, eng: UniDuplexEngine) -> None:
                self.eng = eng
                self.done = False

            def __call__(self, input_ids: Any, scores: Any) -> Any:
                if not self.done:
                    self.eng.set_audio_lora(False)
                    self.done = True
                return scores

        t0 = time.perf_counter()
        max_new = max(1, min(512, int(max_tokens)))
        imgs_in = list(images_b64 or [])

        with self._get_infer_lock():
            try:
                stage1 = self._run_fast_audio_gate_unlocked(
                    wav_b64=wav_b64,
                    n_silent_frames_since_last=0,
                    bargein_truncate_tokens=0,
                )
                af = stage1["af"]
                p_fast = float(stage1["p_fast"])
                fast_preempt = bool(stage1["fast_preempt"])
                t_fast_ms = float(stage1["t_fast_ms"])

                ae, ctc_ids = self._build_audio_embeds_unlocked(af)
                ctc_raw = self.tok.decode(ctc_ids, skip_special_tokens=True).strip()
                n_aud = int(ae.shape[0])

                pils = [self._decode_b64_img(x, target_wh=(336, 252)) for x in imgs_in[-1:]]
                user_blks: list[dict[str, Any]] = []
                for _ in pils:
                    user_blks.append({"type": "image"})
                user_blks.append(
                    {
                        "type": "text",
                        "text": f"{user_prefix}{self.audio_tok_str * n_aud}{user_suffix}",
                    }
                )
                msgs: list[dict[str, Any]] = []
                if system_prompt:
                    msgs.append({"role": "system", "content": system_prompt})
                msgs.append({"role": "user", "content": user_blks})

                try:
                    tp = self.proc.apply_chat_template(
                        msgs, tokenize=False, enable_thinking=False, add_generation_prompt=True
                    )
                except TypeError:
                    tp = self.proc.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                inp = self.proc(text=[tp], images=(pils or None), return_tensors="pt").to(self.device)
                ids = inp["input_ids"]
                emb = self.tm.embed_tokens(ids).clone()

                pv, thw = inp.get("pixel_values"), inp.get("image_grid_thw")
                if pv is not None and thw is not None:
                    ve = self.vlm.model.visual(
                        pv.to(self.device, dtype=torch.bfloat16), grid_thw=thw.to(self.device)
                    )
                    if isinstance(ve, tuple):
                        ve = ve[0]
                    elif hasattr(ve, "pooler_output"):
                        ve = ve.pooler_output
                    im_mask = ids == int(self.vlm.config.image_token_id)
                    if int(im_mask.sum().item()) == ve.shape[0]:
                        emb[im_mask] = ve.to(emb.dtype)

                aud_mask = ids == self.audio_tok_id
                if int(aud_mask.sum().item()) == n_aud:
                    emb[aud_mask] = ae.to(emb.dtype)

                lps: list[Any] = []
                if mode == "native_prefill_lora":
                    self.set_audio_lora(True)
                    lps.append(_TurnOffLoRAAfterPrefill(self))
                elif mode == "native_full":
                    self.set_audio_lora(True)
                else:
                    self.set_audio_lora(False)

                regex_active = False
                if regex:
                    xg_cache = self._get_xgrammar_compiler()
                    if xg_cache is not None:
                        xg, compile_fn = xg_cache
                        lps.append(xg.contrib.hf.LogitsProcessor(compile_fn(regex)))
                        regex_active = True

                gen_kw: dict[str, Any] = {
                    "inputs_embeds": emb,
                    "attention_mask": torch.ones((1, ids.shape[1]), device=self.device, dtype=torch.long),
                    "max_new_tokens": max_new,
                    "do_sample": False,
                    "use_cache": True,
                }
                if lps:
                    gen_kw["logits_processor"] = LogitsProcessorList(lps)

                out = self.vlm.generate(**gen_kw)
                text = self.tok.decode(out[0], skip_special_tokens=True).strip()
            finally:
                self.set_audio_lora(False)

        self._sync()
        return {
            "content": text,
            "mode": mode,
            "p_fast": round(p_fast, 4),
            "fast_preempt": fast_preempt,
            "t_fast_ms": round(t_fast_ms, 2),
            "n_aud_toks": n_aud,
            "ctc_raw_debug": ctc_raw,
            "regex_constrained": regex_active,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def constrained_plan(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 144,
        regex: str | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Low-latency greedy multimodal planning / visual-condition check with zero visual drift.

        Strictly disables ``AudioExpertLoRA`` (``0.000000`` logit perturbation) and defaults to
        ``enable_thinking=False`` for fast (~75 ms) YES/NO visual checks or structured JSON plans.
        """
        t0 = time.perf_counter()
        max_new = max(1, min(512, int(max_tokens)))
        regex_active = False

        with self._get_infer_lock():
            try:
                self.set_audio_lora(False)
                msgs, imgs = self._prepare_openai_chat_inputs(messages)
                try:
                    prompt = self.proc.apply_chat_template(
                        msgs,
                        tokenize=False,
                        enable_thinking=bool(enable_thinking),
                        add_generation_prompt=True,
                    )
                except TypeError:
                    prompt = self.proc.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                inputs = self.proc(text=[prompt], images=(imgs or None), return_tensors="pt").to(self.device)
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_new,
                    "do_sample": False,
                    "use_cache": True,
                }
                if regex:
                    xg_cache = self._get_xgrammar_compiler()
                    if xg_cache is not None:
                        from transformers import LogitsProcessorList

                        xg, compile_fn = xg_cache
                        gen_kw["logits_processor"] = LogitsProcessorList(
                            [xg.contrib.hf.LogitsProcessor(compile_fn(regex))]
                        )
                        regex_active = True
                out = self.vlm.generate(**inputs, **gen_kw)
                text = self.tok.decode(
                    out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
            finally:
                self.set_audio_lora(False)

        self._sync()
        return {
            "content": text,
            "regex_constrained": regex_active,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
