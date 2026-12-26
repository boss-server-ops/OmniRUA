"""Bounded O(1) Tiered Working Memory and Check-D Barge-In KV Truncation.

Separates session state into:
  - Tier-1 Persistent Episodic Memory: compact cross-turn user constraints,
    casual mid-flight remarks, and physical closed-loop environment events.
  - Tier-2 Bounded Sliding Visual Window (fixed cap ``W`` frames).
  - Silent-Evict Drain: routine normal frames are dropped immediately after
    Gear-1 Early-Exit so KV footprint stays O(1) over 1,000+ live frames.
  - Check-D Barge-In Truncation: rolls back unspoken assistant tokens when a
    human interrupts mid-utterance to prevent dialogue-state hallucination.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

DEFAULT_S2_MAX_VISUAL_FRAMES = 8
DEFAULT_S2_COLLAPSE_REPEAT_LOOK = True
DEFAULT_S2_COLLAPSE_REPEAT_CYCLES = True
DEFAULT_VISUAL_EVICTION_MARKER = "[earlier visual frame evicted by Tiered-KV]"
_IMAGE_PART_TYPES = frozenset({"image_url", "image", "input_image"})
_SYSTEM_ROLES = frozenset({"system", "developer"})

_LOOK_CALL_RE = re.compile(r"(?:\b[a-zA-Z_]\w*\.)?look\s*\(", re.IGNORECASE)
_XML_PYTHON_CODE_RE = re.compile(
    r"<function=(?:python|run_python|execute_python)>\s*"
    r"<parameter=code>([\s\S]*?)</parameter>\s*</function>",
    re.IGNORECASE,
)
_LOOK_TEXT_RE = re.compile(
    r"(?:(?:\b[a-zA-Z_]\w*\.)?look\s*\(([\s\S]*?)\)"
    r"|<function=(?:[a-zA-Z_]\w*\.)?look>([\s\S]*?)</function>"
    r'|"(?:name|function)"\s*:\s*"(?:[a-zA-Z_]\w*\.)?look")',
    re.IGNORECASE,
)
_PYTHON_TOOL_NAMES = frozenset({"python", "run_python", "execute_python"})
_MOTION_PRIMITIVE_RE = re.compile(
    r"\b(?:goto|go_to|move|move_to|move_arm|gripper|open_gripper|close_gripper|set_gripper|"
    r"grasp|pick|place|pour|push|pull|release|drop|lift|lower|rotate|reach|home|"
    r"retract|approach|align|insert|press|sweep|wipe|nudge|patch_\w+)\b",
    re.IGNORECASE,
)


def _parse_tool_args_dict(raw_args: Any) -> dict[str, Any] | None:
    """Parse tool arguments (dict or JSON string) into a dict if possible."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def _python_code_look_signature(code_str: str) -> str | None:
    """Return a deterministic signature if Python code performs ONLY look() with zero motion."""
    if not isinstance(code_str, str) or not code_str.strip():
        return None
    if _MOTION_PRIMITIVE_RE.search(code_str):
        return None
    if not _LOOK_CALL_RE.search(code_str):
        return None
    return "python_look:" + " ".join(code_str.strip().split())


def _extract_pure_look_signature(msg: dict[str, Any]) -> str | None:
    """Return a normalized signature if an assistant message is a pure look() turn with zero motion."""
    if str(msg.get("role", "")).lower() != "assistant":
        return None

    # Gather text content
    content = msg.get("content")
    if isinstance(content, list):
        text_chunks = [
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        text = "\n".join(text_chunks)
    else:
        text = "" if content is None else str(content)

    # Check structured OpenAI tool_calls first if present
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        sigs: list[str] = []
        for tc in tool_calls:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = str(fn.get("name", "")).strip().lower()
            raw_args = fn.get("arguments", "")
            args_dict = _parse_tool_args_dict(raw_args)

            # Handle rua_harness python tool calls carrying code=robot.look(...)
            if name in _PYTHON_TOOL_NAMES or (args_dict is not None and isinstance(args_dict.get("code"), str)):
                code_str = args_dict.get("code") if args_dict is not None else None
                if not isinstance(code_str, str):
                    return None
                py_sig = _python_code_look_signature(code_str)
                if py_sig is None:
                    return None
                sigs.append(py_sig)
                continue

            if not (name == "look" or name.endswith(".look")):
                return None
            if _MOTION_PRIMITIVE_RE.search(name):
                return None
            if args_dict is not None:
                norm_args = json.dumps(args_dict, sort_keys=True, ensure_ascii=False)
            else:
                norm_args = " ".join(str(raw_args).split())
            sigs.append(f"{name}({norm_args})")
        if text and _MOTION_PRIMITIVE_RE.search(text):
            return None
        return "|".join(sigs)

    # Fallback: text / code / <tool_call> look invocation (including XML python tool calls)
    if not text.strip():
        return None
    xml_py_matches = list(_XML_PYTHON_CODE_RE.finditer(text))
    if xml_py_matches:
        py_sigs: list[str] = []
        for m in xml_py_matches:
            py_sig = _python_code_look_signature(m.group(1))
            if py_sig is None:
                return None
            py_sigs.append(py_sig)
        return "|".join(py_sigs)

    if _MOTION_PRIMITIVE_RE.search(text):
        return None
    if _LOOK_CALL_RE.search(text):
        return "text_look:" + " ".join(text.strip().split())
    matches = list(_LOOK_TEXT_RE.finditer(text))
    if not matches:
        return None
    norm_calls = []
    for m in matches:
        arg_txt = m.group(1) or m.group(2) or ""
        norm_calls.append("look(" + " ".join(arg_txt.strip().split()) + ")")
    return "|".join(norm_calls)


def _append_tail_nudge(messages: list[dict[str, Any]], nudge: str) -> None:
    """Attach a recovery nudge to the very tail of ``messages`` in a Jinja-safe way."""
    if not messages:
        messages.append({"role": "user", "content": nudge})
        return
    last = messages[-1]
    role = str(last.get("role", "")).lower()
    if role in ("user", "tool"):
        content = last.get("content")
        if isinstance(content, list):
            content.append({"type": "text", "text": f"\n{nudge}"})
        elif isinstance(content, str) and content:
            last["content"] = f"{content}\n{nudge}"
        else:
            last["content"] = nudge
    else:
        messages.append({"role": "user", "content": nudge})


def collapse_repeated_look_turns(
    messages: list[dict[str, Any]],
    *,
    min_consecutive: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collapse consecutive near-identical pure ``look()`` turns to prevent S2 recurrence loops.

    Preserves all system/developer messages, all initial user prompts, all turns containing
    motion primitives (``goto``/``gripper``/``pick``/``place``/etc.), and the most recent
    ``look()`` + observation pair in any repeated run so the planner retains the freshest frame.
    When any redundant turns are collapsed, attaches the concise recovery nudge at the very
    tail of the returned message list so it sits immediately adjacent to the next generated token.
    """
    threshold = max(2, int(min_consecutive))
    prefix, units = _partition_chat_units(messages)

    signatures = [_extract_pure_look_signature(u[0]) for u in units]
    compacted: list[dict[str, Any]] = list(prefix)
    collapsed_turns = 0
    collapsed_runs = 0
    nudges: list[str] = []

    u_idx = 0
    n_units = len(units)
    while u_idx < n_units:
        sig = signatures[u_idx]
        if sig is None:
            compacted.extend(units[u_idx])
            u_idx += 1
            continue

        run_end = u_idx + 1
        while run_end < n_units and signatures[run_end] == sig:
            run_end += 1

        run_len = run_end - u_idx
        if run_len >= threshold:
            n_collapsed = run_len - 1
            collapsed_turns += n_collapsed
            collapsed_runs += 1
            plural = "turn" if n_collapsed == 1 else "turns"
            nudges.append(
                f"[Tiered-KV: collapsed {n_collapsed} repeated identical look() {plural}; "
                "proceed with a motion action or recover grasp pose]"
            )
            # Keep the latest look() + observation pair so freshest visual state stays intact
            compacted.extend(units[run_end - 1])
        else:
            for k in range(u_idx, run_end):
                compacted.extend(units[k])
        u_idx = run_end

    if nudges:
        _append_tail_nudge(compacted, "\n".join(nudges))

    return compacted, {
        "collapsed_turns": collapsed_turns,
        "collapsed_runs": collapsed_runs,
    }


_REDETECT_CALL_RE = re.compile(
    r"\b(?:find|measure|to_world|detect|segment|localize|ground)\s*\(",
    re.IGNORECASE,
)
_FLOAT_LITERAL_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?")
_EMPTY_GRASP_FEEDBACK_RE = re.compile(
    r"(?:closed\s+fully\s*\(\s*empty|empty\s+grasp|holding\s*[:=]\s*false|"
    r"gripper\s+empty|grasped\s+nothing)",
    re.IGNORECASE,
)
_HOLDING_TRUE_FEEDBACK_RE = re.compile(r"holding\s*[:=]\s*true", re.IGNORECASE)
_COORD_TUPLE_RE = re.compile(
    r"(?:goto|go_to|move|move_to|pick|grasp)\s*\(\s*[\(\[]\s*"
    r"([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)"
    r"(?:\s*,\s*[-+]?\d+(?:\.\d+)?)?\s*[\)\]]",
    re.IGNORECASE,
)
_COORD_KW_RE = re.compile(
    r"\bx\s*=\s*([-+]?\d+(?:\.\d+)?)\b[\s\S]{0,40}\by\s*=\s*([-+]?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def _partition_chat_units(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Split messages into leading non-assistant prefix and assistant-anchored turn units."""
    prefix: list[dict[str, Any]] = []
    units: list[list[dict[str, Any]]] = []
    idx = 0
    while idx < len(messages) and str(messages[idx].get("role", "")).lower() != "assistant":
        prefix.append(copy.deepcopy(messages[idx]))
        idx += 1
    while idx < len(messages):
        unit = [copy.deepcopy(messages[idx])]
        idx += 1
        while idx < len(messages) and str(messages[idx].get("role", "")).lower() != "assistant":
            unit.append(copy.deepcopy(messages[idx]))
            idx += 1
        units.append(unit)
    return prefix, units


def _extract_assistant_code_text(msg: dict[str, Any]) -> str:
    """Extract executable tool/python code or text payload from an assistant message."""
    chunks: list[str] = []
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        for tc in tool_calls:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = str(fn.get("name", "")).strip()
            raw_args = fn.get("arguments", "")
            args_dict = _parse_tool_args_dict(raw_args)
            if (
                name.lower() in _PYTHON_TOOL_NAMES
                or (args_dict is not None and isinstance(args_dict.get("code"), str))
            ) and args_dict is not None and isinstance(args_dict.get("code"), str):
                chunks.append(args_dict["code"])
            elif args_dict is not None:
                chunks.append(f"{name}({json.dumps(args_dict, sort_keys=True, ensure_ascii=False)})")
            else:
                chunks.append(f"{name}({raw_args})")
        return "\n".join(chunks).strip()

    content = msg.get("content")
    if isinstance(content, list):
        text = "\n".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    else:
        text = "" if content is None else str(content)

    xml_py = list(_XML_PYTHON_CODE_RE.finditer(text))
    if xml_py:
        return "\n".join(m.group(1).strip() for m in xml_py).strip()
    return text.strip()


def _round_floats_in_code(code: str, ndigits: int = 2) -> str:
    """Round floating-point literals so ~1 cm jitter matches as the same stale coordinate."""

    def _repl(match: re.Match[str]) -> str:
        val = round(float(match.group(0)), ndigits)
        if val == 0.0:
            val = 0.0
        return f"{val:.{ndigits}f}"

    return _FLOAT_LITERAL_RE.sub(_repl, code)


def _normalize_action_cycle_signature(code: str) -> str | None:
    """Return a float-rounded normalized action signature, or None if re-detecting/empty."""
    if not code or _REDETECT_CALL_RE.search(code):
        return None
    rounded = _round_floats_in_code(code, ndigits=2)
    return " ".join(rounded.split())


def _extract_unit_obs_text(unit: list[dict[str, Any]]) -> str:
    """Collect text from all tool/user observation messages following an assistant turn."""
    parts: list[str] = []
    for msg in unit[1:]:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    return "\n".join(parts)


def _unit_empty_grasp_and_holding(unit: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return ``(is_empty_grasp, is_holding_true)`` from a turn unit's observation messages."""
    obs_txt = _extract_unit_obs_text(unit)
    is_empty = _EMPTY_GRASP_FEEDBACK_RE.search(obs_txt) is not None
    is_holding = _HOLDING_TRUE_FEEDBACK_RE.search(obs_txt) is not None and not is_empty
    return is_empty, is_holding


def _extract_target_xy(code: str) -> tuple[float, float] | None:
    """Extract target ``(x, y)`` coordinates from a motion/grasp call if present."""
    m = _COORD_TUPLE_RE.search(code)
    if m is not None:
        return float(m.group(1)), float(m.group(2))
    m_kw = _COORD_KW_RE.search(code)
    if m_kw is not None:
        return float(m_kw.group(1)), float(m_kw.group(2))
    return None


def _cycle_recovery_text(n_collapsed: int, period: int | None = None) -> str:
    if period is not None:
        detail = f"collapsed {n_collapsed} repeated periodic action turns (period={period})"
    else:
        detail = f"collapsed {n_collapsed} repeated empty-grasp turns"
    return (
        f"[Tiered-KV: {detail} stuck at stale coordinates without re-detecting; "
        "lift arm clear of the workspace and re-run find()/measure()/to_world() "
        "on a fresh image before grasping again]"
    )


def collapse_repeated_action_cycles(
    messages: list[dict[str, Any]],
    *,
    min_period1_repeats: int = 3,
    min_period2_periods: int = 2,
    min_empty_grasps: int = 3,
    stale_xy_tol_m: float = 0.02,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collapse stuck periodic action loops and repeated stale-coordinate empty-grasp attempts.

    Applies two complementary rules while preserving all system/initial user messages, all
    distinct successful pick-and-place turns, all re-detection (``find``/``measure``/``to_world``)
    turns, and the most recent full period / latest failed grasp observation. Any triggered
    recovery nudge is attached cleanly at the very tail of the returned message list right
    before assistant generation:

      - **Rule A (Period-1 / Period-2 Cycles)**: Collapses ``>= 3`` consecutive identical
        1-turn action signatures or ``>= 2`` consecutive identical 2-turn alternating pairs
        ``(sig_A, sig_B)`` (floats rounded to 2 decimal places) with zero intervening
        re-detection calls and no explicit successful ``holding=True`` grasp.
      - **Rule B (Stale-Coordinate Empty-Grasp Guard)**: Collapses ``>= 3`` consecutive
        empty-grasp attempts targeting the same ``(x, y)`` within ``stale_xy_tol_m`` (2 cm)
        with zero intervening re-detection calls, even if minor z/gripper tweaks vary code.
    """
    prefix, units = _partition_chat_units(messages)
    if not units:
        return prefix, {"collapsed_cycle_turns": 0, "collapsed_cycle_runs": 0}

    p1_min = max(3, int(min_period1_repeats))
    p2_min = max(2, int(min_period2_periods))
    eg_min = max(3, int(min_empty_grasps))

    # --- Pass A: Period-1 and Period-2 identical action cycle collapse ---
    codes = [_extract_assistant_code_text(u[0]) for u in units]
    sigs = [_normalize_action_cycle_signature(c) for c in codes]
    flags = [_unit_empty_grasp_and_holding(u) for u in units]

    collapsed_turns = 0
    collapsed_runs = 0
    nudges: list[str] = []
    after_a_units: list[list[dict[str, Any]] | None] = []

    i = 0
    n = len(units)
    while i < n:
        sig_i = sigs[i]
        # Rule A1: Period-1 run (>= 3 identical consecutive turns, no holding=True)
        if sig_i is not None and not flags[i][1]:
            j = i + 1
            while j < n and sigs[j] == sig_i and not flags[j][1]:
                j += 1
            if (j - i) >= p1_min:
                n_col = (j - i) - 1
                collapsed_turns += n_col
                collapsed_runs += 1
                nudges.append(_cycle_recovery_text(n_col, period=1))
                after_a_units.append(None)  # boundary sentinel preventing Pass B merge across collapsed run
                after_a_units.append(units[j - 1])
                i = j
                continue

        # Rule A2: Period-2 alternating pair (sig_a, sig_b) repeating >= 2 full periods (4+ turns)
        if (
            i + 3 < n
            and sigs[i] is not None
            and sigs[i + 1] is not None
            and sigs[i] != sigs[i + 1]
            and not flags[i][1]
            and not flags[i + 1][1]
        ):
            sig_a, sig_b = sigs[i], sigs[i + 1]
            k = i + 2
            periods = 1
            while (
                k + 1 < n
                and sigs[k] == sig_a
                and sigs[k + 1] == sig_b
                and not flags[k][1]
                and not flags[k + 1][1]
            ):
                periods += 1
                k += 2
            if periods >= p2_min:
                # Include one trailing matching A turn if it continues the same stuck cycle
                if k < n and sigs[k] == sig_a and not flags[k][1]:
                    k += 1
                n_col = (k - i) - 2
                collapsed_turns += n_col
                collapsed_runs += 1
                nudges.append(_cycle_recovery_text(n_col, period=2))
                after_a_units.append(None)
                after_a_units.append(units[k - 2])
                after_a_units.append(units[k - 1])
                i = k
                continue

        after_a_units.append(units[i])
        i += 1

    # --- Pass B: Consecutive stale-coordinate empty-grasp guard ---
    final_units: list[list[dict[str, Any]]] = []
    idx = 0
    m = len(after_a_units)
    while idx < m:
        item = after_a_units[idx]
        if item is None:
            idx += 1
            continue

        code0 = _extract_assistant_code_text(item[0])
        is_empty0, is_hold0 = _unit_empty_grasp_and_holding(item)
        xy0 = _extract_target_xy(code0) if (is_empty0 and not _REDETECT_CALL_RE.search(code0)) else None
        if not is_empty0 or is_hold0 or xy0 is None:
            final_units.append(item)
            idx += 1
            continue

        # Grow a streak of empty grasps within stale_xy_tol_m, allowing at most 1 non-redetect
        # repositioning/look turn between consecutive empty-grasp attempts.
        empty_indices = [idx]
        cursor = idx + 1
        gap = 0
        while cursor < m:
            nxt = after_a_units[cursor]
            if nxt is None:
                break
            c_nxt = _extract_assistant_code_text(nxt[0])
            if _REDETECT_CALL_RE.search(c_nxt):
                break
            e_nxt, h_nxt = _unit_empty_grasp_and_holding(nxt)
            if h_nxt:
                break
            if e_nxt:
                xy_nxt = _extract_target_xy(c_nxt)
                if xy_nxt is not None and math.hypot(xy_nxt[0] - xy0[0], xy_nxt[1] - xy0[1]) <= stale_xy_tol_m:
                    empty_indices.append(cursor)
                    gap = 0
                    cursor += 1
                    continue
                break
            # Non-empty-grasp intermediate repositioning/look turn
            if gap == 0:
                gap = 1
                cursor += 1
                continue
            break

        if len(empty_indices) >= eg_min:
            last_empty_idx = empty_indices[-1]
            n_col = last_empty_idx - idx
            collapsed_turns += n_col
            collapsed_runs += 1
            nudges.append(_cycle_recovery_text(n_col, period=None))
            kept_unit = after_a_units[last_empty_idx]
            if kept_unit is not None:
                final_units.append(kept_unit)
            idx = last_empty_idx + 1
        else:
            final_units.append(item)
            idx += 1

    compacted: list[dict[str, Any]] = list(prefix)
    for unit in final_units:
        compacted.extend(unit)

    if nudges:
        _append_tail_nudge(compacted, "\n".join(nudges))

    return compacted, {
        "collapsed_cycle_turns": collapsed_turns,
        "collapsed_cycle_runs": collapsed_runs,
    }


def _is_image_content_part(part: Any) -> bool:
    """Return True if an OpenAI/HF multimodal content part represents an image."""
    if not isinstance(part, dict):
        return False
    part_type = part.get("type")
    if isinstance(part_type, str) and part_type in _IMAGE_PART_TYPES:
        return True
    return "image_url" in part


def evict_old_visual_frames(
    messages: list[dict[str, Any]],
    max_visual_frames: int = DEFAULT_S2_MAX_VISUAL_FRAMES,
    eviction_marker: str = DEFAULT_VISUAL_EVICTION_MARKER,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply O(1) Tiered-KV visual eviction to multi-turn OpenAI chat messages.

    Preserves ALL system/developer prompts and ALL text turns, assistant turns,
    and tool results verbatim, while retaining only the latest ``max_visual_frames``
    image parts across the conversation history. Earlier image parts are replaced
    in-place with a compact text marker so visual token count stays bounded at O(W).

    Returns:
        ``(pruned_messages, stats)`` where ``stats`` contains
        ``total_images``, ``kept_images``, ``evicted_images``, and ``max_visual_frames``.
    """
    keep_limit = max(0, int(max_visual_frames))
    image_coords: list[tuple[int, int]] = []

    for msg_idx, msg in enumerate(messages):
        role = str(msg.get("role", "")).lower()
        if role in _SYSTEM_ROLES:
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part_idx, part in enumerate(content):
                if _is_image_content_part(part):
                    image_coords.append((msg_idx, part_idx))

    total_images = len(image_coords)
    if keep_limit == 0:
        keep_coords: set[tuple[int, int]] = set()
    elif total_images > keep_limit:
        keep_coords = set(image_coords[-keep_limit:])
    else:
        keep_coords = set(image_coords)

    pruned: list[dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages):
        role = str(msg.get("role", "")).lower()
        if role in _SYSTEM_ROLES or not isinstance(msg.get("content"), list):
            pruned.append(copy.deepcopy(msg))
            continue

        new_msg = {k: copy.deepcopy(v) for k, v in msg.items() if k != "content"}
        new_parts: list[Any] = []
        for part_idx, part in enumerate(msg["content"]):
            if _is_image_content_part(part) and (msg_idx, part_idx) not in keep_coords:
                new_parts.append({"type": "text", "text": eviction_marker})
            else:
                new_parts.append(copy.deepcopy(part))
        new_msg["content"] = new_parts
        pruned.append(new_msg)

    kept_images = len(keep_coords)
    evicted_images = total_images - kept_images
    stats = {
        "total_images": total_images,
        "kept_images": kept_images,
        "evicted_images": evicted_images,
        "max_visual_frames": keep_limit,
    }
    return pruned, stats


@dataclass
class TieredKVMemory:
    """Tracks bounded O(1) Tier-1/Tier-2 session memory and KV compression stats."""

    num_full_attn_layers: int = 8  # 8 for 9B (32L), 16 for 27B (64L)
    num_kv_heads: int = 4
    head_dim: int = 256
    dtype_bytes: int = 2  # BF16 = 2 bytes
    tier2_window_frames: int = 2
    tokens_per_frame: int = 128
    base_prompt_tokens: int = 220
    max_tier1_messages: int = 32

    tier1_history: list[dict[str, str]] = field(default_factory=list)
    total_visual_frames: int = 0
    turn_count: int = 0
    truncated_unspoken_total: int = 0

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact full-attention KV cache bytes per token across hybrid layers."""
        return self.num_full_attn_layers * 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes

    def reset(self) -> dict[str, int | bool]:
        """Reset all episodic memory, visual frame counters, and truncation totals."""
        self.tier1_history.clear()
        self.total_visual_frames = 0
        self.turn_count = 0
        self.truncated_unspoken_total = 0
        return {"ok": True, "tier1_turns": 0, "total_visual_frames": 0}

    def record_visual_frames(self, n_frames: int = 1) -> None:
        """Increment total observed visual stream frames (silent frames evicted)."""
        self.total_visual_frames += max(0, int(n_frames))

    def truncate_unspoken_tail(self, unspoken_tokens: int, keep_chars: int = 18) -> None:
        """Apply Check-D Barge-In truncation to the most recent assistant message."""
        if unspoken_tokens <= 0:
            return
        self.truncated_unspoken_total += int(unspoken_tokens)
        if self.tier1_history and self.tier1_history[-1]["role"] == "assistant":
            txt = self.tier1_history[-1]["content"]
            if len(txt) > keep_chars:
                self.tier1_history[-1]["content"] = txt[:keep_chars] + "... <interrupted/>"

    def append_event(
        self,
        n_frames: int = 0,
        event_note: str = "",
        bargein_truncate_tokens: int = 0,
    ) -> dict[str, int | float]:
        """Record silent frames, optional Check-D truncation, and optional Tier-1 event."""
        self.record_visual_frames(n_frames)
        if bargein_truncate_tokens > 0:
            self.truncate_unspoken_tail(bargein_truncate_tokens)
        if event_note:
            self.tier1_history.append({"role": "user", "content": f"[ENV_EVENT] {event_note}"})
            self.tier1_history.append(
                {"role": "assistant", "content": "Logged closed-loop event to Tier-1 episodic memory."}
            )
            self._enforce_tier1_cap()
        return self.stats()

    def append_turn(self, user_content: str, assistant_content: str) -> None:
        """Persist a dialogue turn into Tier-1 episodic memory."""
        self.turn_count += 1
        self.tier1_history.append({"role": "user", "content": user_content})
        self.tier1_history.append({"role": "assistant", "content": assistant_content})
        self._enforce_tier1_cap()

    def _enforce_tier1_cap(self) -> None:
        if len(self.tier1_history) > self.max_tier1_messages:
            self.tier1_history = self.tier1_history[-self.max_tier1_messages :]

    def format_ledger(self, max_pairs: int = 8) -> str:
        """Format recent Tier-1 memory entries for compact cross-turn resolution."""
        lines: list[str] = []
        for idx in range(0, len(self.tier1_history), 2):
            u_msg = self.tier1_history[idx]["content"]
            a_msg = self.tier1_history[idx + 1]["content"] if idx + 1 < len(self.tier1_history) else ""
            lines.append(f"- {u_msg} => Reply: {a_msg}")
        return "\n".join(lines[-max_pairs:]) if lines else "(empty)"

    def stats(self) -> dict[str, int | float]:
        """Return live O(1) Tiered-KV vs unbounded O(T) KV memory statistics."""
        t1_toks = self.base_prompt_tokens + sum(
            max(16, len(m["content"]) // 2) for m in self.tier1_history
        )
        naive_toks = t1_toks + max(1, self.total_visual_frames) * self.tokens_per_frame
        tiered_toks = t1_toks + self.tier2_window_frames * self.tokens_per_frame

        naive_mb = (naive_toks * self.kv_bytes_per_token) / (1024.0**2)
        tiered_mb = (tiered_toks * self.kv_bytes_per_token) / (1024.0**2)
        return {
            "turn_count": self.turn_count,
            "tier1_msgs": len(self.tier1_history),
            "total_visual_frames": self.total_visual_frames,
            "naive_kv_mb": round(naive_mb, 1),
            "tiered_kv_mb": round(tiered_mb, 1),
            "kv_compress_x": round(naive_mb / max(tiered_mb, 1e-6), 1),
            "truncated_unspoken_total": self.truncated_unspoken_total,
        }

    @staticmethod
    def evict_chat_visual_frames(
        messages: list[dict[str, Any]],
        max_visual_frames: int = DEFAULT_S2_MAX_VISUAL_FRAMES,
        eviction_marker: str = DEFAULT_VISUAL_EVICTION_MARKER,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Convenience wrapper delegating to :func:`evict_old_visual_frames`."""
        return evict_old_visual_frames(
            messages=messages,
            max_visual_frames=max_visual_frames,
            eviction_marker=eviction_marker,
        )
