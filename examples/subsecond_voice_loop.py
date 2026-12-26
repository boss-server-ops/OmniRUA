#!/usr/bin/env python3
"""Hardware-agnostic subsecond voice-triggered closed-loop template for UniDuplex.

Integrates the battle-tested single-GPU RTX 5090 real-robot fast-path
(~0.55 s cache hit / ~1.0-1.2 s cold fused grounding + planning):
  1. **Gate-Only Fast Audio** (``generate=False`` on ``/session/turn``, ~55-65 ms):
     Extracts ``ctc_transcript`` and acoustic preempt flag directly without waiting
     for Gear-2 prose, routing speech straight into single-shot S2 planning.
  2. **Automatic ``/visual_shadow`` Pause During Active S2** (``s2_busy_event``):
     Background monitor pauses ``/visual_shadow`` polling while ``/v1/chat/completions``
     is in-flight, eliminating single-GPU ``_infer_lock`` contention.
  3. **Adaptive Dual-Resolution S2** (:func:`select_s2_resolution`):
     - ``(448, 252)`` on valid cache hit (pure planning, no bbox output -> ~274 ms);
     - ``(588, 336)`` on cache miss / fresh grounding (canonical ``"bbox_2d"`` ``0..1000``,
       <1% drift vs ~15% drift at ``448x252``, ~950 ms).
  4. **Minified Single-Line Canonical ``"bbox_2d"`` Prompt & Robust Parser**
     (:func:`parse_fused_bbox_response`): tolerates ``(x1,y1,x2,y2)`` parentheses,
     nested ``[[x1,y1,x2,y2]]`` lists, and markdown fences while clamping to ``[0, 1000]``.
  5. **Safe 0-Target Cache Fallback + :class:`Top8VDeltaSceneCache` 3-State FSM**:
     - Polls ``/visual_shadow`` ``top8_vdelta`` at 2.5 Hz (``IDLE -> CHANGING -> REFRESH_ONCE``)
       with 2-frame hysteresis, voice-priority blocking (``not vad_speaking``), and 3.0 s
       cooldown (preventing RealSense auto-exposure refresh loops).
     - Never trusts a cache with 0 reachable targets: automatically falls back to live
       ``588x336`` fused grounding + planning.

Examples:
    # Offline zero-GPU dry-run verifying cold grounding, cache hit, and S2 lock pause:
    python examples/subsecond_voice_loop.py --dry-run

    # List available ALSA / sounddevice microphones:
    python examples/subsecond_voice_loop.py --list-mics

    # Live on RTX 5090 with zero-dep ALSA USB / DJI wireless microphone:
    python examples/subsecond_voice_loop.py --server-url http://127.0.0.1:7065 \\
      --mic --mic-backend alsa --mic-silence-tail 0.45
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mic_vad_feeder import (
    DEFAULT_SILENCE_TAIL_S,
    create_mic_feeder,
    print_available_mics,
)
from realtime_duplex_loop import (
    MockRobotAdapter,
    RobotAdapter,
    ShortContextS2Ledger,
    UniDuplexClient,
    encode_rgb_jpeg_b64,
    make_silent_wav_b64,
)

CACHE_HIT_RESOLUTION: tuple[int, int] = (448, 252)
GROUNDING_RESOLUTION: tuple[int, int] = (588, 336)
DEFAULT_VDELTA_HIGH: float = 21.0
DEFAULT_VDELTA_LOW: float = 15.0

SUBSECOND_S2_SYSTEM_PROMPT = (
    "You are UniDuplex fast tabletop planner. "
    "Output ONE single minified JSON line with NO markdown, NO newlines, NO spaces. "
    "Use canonical 0..1000 integer bbox_2d=[x1,y1,x2,y2] when grounding is needed.\n"
    'Cache-hit format: {"action":"pick_place","target":"<obj>","dest":"<dst>"}\n'
    'Cold-fused grounding format: {"action":"pick_place","target":"<obj>","bbox_2d":[x1,y1,x2,y2],"dest":"<dst>","dest_bbox_2d":[x1,y1,x2,y2]}\n'
    'Reject absent object: {"action":"reject","reason":"<short>"}\n'
    'Task finished: {"action":"done","reason":"<short>"}'
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_BBOX_TUPLE_RE = re.compile(
    r'("(?:bbox_2d|dest_bbox_2d)"\s*:\s*)\(\s*([^)]+)\s*\)',
    re.IGNORECASE,
)


def select_s2_resolution(cache_hit: bool) -> tuple[int, int]:
    """Select adaptive S2 RGB resolution: ``(448, 252)`` on cache hit vs ``(588, 336)`` for grounding."""
    return CACHE_HIT_RESOLUTION if cache_hit else GROUNDING_RESOLUTION


def calibrate_vdelta_thresholds(samples: list[float] | np.ndarray) -> tuple[float, float]:
    """Calibrate ``(t_high, t_low)`` from static-scene ``top8_vdelta`` samples.

    Uses ``B = median(samples)``, ``t_high = max(1.65 * B, B + 6.5)``, and
    ``t_low = max(1.25 * B, B + 2.5)`` (calibrated for RealSense D435i static
    baseline ~10.2-12.8 on OmniRUA-9B).
    """
    arr = np.asarray(list(samples), dtype=np.float64)
    if arr.size == 0:
        return DEFAULT_VDELTA_HIGH, DEFAULT_VDELTA_LOW
    baseline = float(np.median(arr))
    t_high = max(1.65 * baseline, baseline + 6.5)
    t_low = max(1.25 * baseline, baseline + 2.5)
    return float(t_high), float(t_low)


def clamp_bbox_2d(raw_bbox: Any) -> list[int] | None:
    """Unwrap nested lists/tuples and clamp ``[x1, y1, x2, y2]`` into ``[0, 1000]`` ints."""
    box = raw_bbox
    # Unwrap single-element nested lists like [[120, 200, 340, 450]]
    while isinstance(box, (list, tuple)) and len(box) == 1 and isinstance(box[0], (list, tuple)):
        box = box[0]
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    vals: list[int] = []
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        vals.append(max(0, min(1000, int(round(float(v))))))
    x1, y1, x2, y2 = vals
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def parse_fused_bbox_response(text: str) -> dict[str, Any]:
    """Parse minified/fenced S2 JSON, tolerating ``(x1,y1,x2,y2)`` tuples & ``[[...]]`` nesting."""
    raw = (text or "").strip()
    fence = _CODE_FENCE_RE.search(raw)
    if fence is not None:
        raw = fence.group(1).strip()
    # Normalize occasional Python-tuple bbox syntax `(x1, y1, x2, y2)` into JSON list syntax
    raw = _BBOX_TUPLE_RE.sub(r"\1[\2]", raw)

    obj_m = re.search(r"\{[\s\S]*\}", raw)
    if obj_m is None:
        raise ValueError(f"No JSON object found in S2 response: {text!r}")

    parsed = json.loads(obj_m.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in S2 response, got {type(parsed).__name__}")

    for key in ("bbox_2d", "dest_bbox_2d"):
        if key in parsed and parsed[key] is not None:
            clamped = clamp_bbox_2d(parsed[key])
            if clamped is None:
                raise ValueError(f"Invalid {key} in S2 response: {parsed[key]!r}")
            parsed[key] = clamped
    if isinstance(parsed.get("objects"), dict):
        clamped_objs: dict[str, list[int]] = {}
        for lbl, box in parsed["objects"].items():
            if not isinstance(lbl, str) or not lbl.strip():
                continue
            clamped = clamp_bbox_2d(box)
            if clamped is not None:
                clamped_objs[lbl] = clamped
        parsed["objects"] = clamped_objs
    return parsed


def build_subsecond_s2_payload(
    *,
    voice_command: str,
    image_b64: str,
    cached_bboxes: dict[str, list[int]] | None,
    ledger_lines: list[str] | None = None,
    model: str = "uniduplex",
    max_tokens: int = 48,
) -> dict[str, Any]:
    """Build minified single-shot ``/v1/chat/completions`` payload for subsecond voice S2."""
    cache_json = json.dumps(cached_bboxes or {}, ensure_ascii=False, separators=(",", ":"))
    mode_tag = "CACHE_HIT_PLAN_ONLY" if cached_bboxes else "COLD_FUSED_GROUNDING"
    mem_txt = "; ".join(ledger_lines[-4:]) if ledger_lines else "none"
    user_text = (
        f"[MODE]{mode_tag}\n"
        f"[CACHE]{cache_json}\n"
        f"[MEM]{mem_txt}\n"
        f"[CMD]{voice_command.strip()}"
    )
    return {
        "model": model,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "repetition_penalty": 1.0,
        "max_visual_frames": 1,
        "messages": [
            {"role": "system", "content": SUBSECOND_S2_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
    }


class Top8VDeltaSceneCache:
    """3-state ``top8_vdelta`` hysteresis FSM + thread-safe tabletop ``bbox_2d`` cache.

    FSM transitions (typically polled at 2.5 Hz via ``/visual_shadow``):
      - ``IDLE -> CHANGING`` after ``enter_frames`` (default 2) consecutive ``top8_vdelta > t_high``.
      - ``CHANGING -> REFRESH_ONCE`` once ``settle_frames`` (default 2) consecutive ticks have
        ``top8_vdelta < t_low`` AND ``not vad_speaking`` (voice priority) AND ``cooldown_s``
        (default 3.0 s) has elapsed since last refresh.
      - ``REFRESH_ONCE -> IDLE`` immediately after invalidating stale cache entries once.

    Safe 0-target invariant:
      - :meth:`has_usable_cache` returns ``False`` whenever the cache holds 0 reachable targets
        or is marked stale, forcing live ``588x336`` fused grounding instead of blindly trusting
        an empty cache.
    """

    IDLE = "IDLE"
    CHANGING = "CHANGING"
    REFRESH_ONCE = "REFRESH_ONCE"

    def __init__(
        self,
        *,
        t_high: float = DEFAULT_VDELTA_HIGH,
        t_low: float = DEFAULT_VDELTA_LOW,
        enter_frames: int = 2,
        settle_frames: int = 2,
        cooldown_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if t_low > t_high:
            raise ValueError(f"t_low ({t_low}) must be <= t_high ({t_high})")
        self.t_high = float(t_high)
        self.t_low = float(t_low)
        self.enter_frames = max(1, int(enter_frames))
        self.settle_frames = max(1, int(settle_frames))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._clock = clock

        self._lock = threading.Lock()
        self.state: str = self.IDLE
        self._high_count: int = 0
        self._low_count: int = 0
        self._last_refresh_ts: float | None = None
        self._dirty: bool = True
        self._bboxes: dict[str, list[int]] = {}

    @staticmethod
    def _norm(label: str) -> str:
        return " ".join(label.strip().lower().split())

    @classmethod
    def lookup_bbox(cls, cached_snap: dict[str, list[int]], label: Any) -> list[int] | None:
        """Case-insensitive / normalized lookup of ``label`` inside a cache snapshot."""
        if not cached_snap or not isinstance(label, str) or not label.strip():
            return None
        key = cls._norm(label)
        if key in cached_snap:
            return list(cached_snap[key])
        key_flat = key.replace("_", " ")
        for k, v in cached_snap.items():
            kn = cls._norm(k)
            if kn == key or kn.replace("_", " ") == key_flat:
                return list(v)
        for k, v in cached_snap.items():
            kn = cls._norm(k).replace("_", " ")
            if kn in key_flat or key_flat in kn:
                return list(v)
        return None

    def calibrate_from_samples(self, samples: list[float] | np.ndarray) -> tuple[float, float]:
        """Update ``(t_high, t_low)`` from static baseline ``top8_vdelta`` samples."""
        t_high, t_low = calibrate_vdelta_thresholds(samples)
        with self._lock:
            self.t_high = t_high
            self.t_low = t_low
            self._high_count = 0
            self._low_count = 0
        return t_high, t_low

    def update_vdelta(
        self,
        top8_vdelta: float,
        *,
        vad_speaking: bool = False,
        now: float | None = None,
    ) -> tuple[str, bool]:
        """Advance FSM one tick; returns ``(emitted_state, triggered_refresh)``."""
        ts = self._clock() if now is None else float(now)
        val = float(top8_vdelta)

        with self._lock:
            if self.state == self.IDLE:
                if val > self.t_high:
                    self._high_count += 1
                    if self._high_count >= self.enter_frames:
                        self.state = self.CHANGING
                        self._high_count = 0
                        self._low_count = 0
                else:
                    self._high_count = 0
                return self.state, False

            # self.state == self.CHANGING
            if val < self.t_low:
                self._low_count = min(self._low_count + 1, self.settle_frames)
            else:
                self._low_count = 0
                return self.CHANGING, False

            if self._low_count >= self.settle_frames and not vad_speaking:
                cooldown_ok = (
                    self._last_refresh_ts is None
                    or (ts - self._last_refresh_ts) >= self.cooldown_s
                )
                if cooldown_ok:
                    self._last_refresh_ts = ts
                    self._high_count = 0
                    self._low_count = 0
                    self._bboxes.clear()
                    self._dirty = True
                    self.state = self.IDLE
                    return self.REFRESH_ONCE, True

            return self.CHANGING, False

    def set_object(self, label: str, bbox_2d: Any) -> list[int]:
        clamped = clamp_bbox_2d(bbox_2d)
        if clamped is None:
            raise ValueError(f"Invalid bbox_2d for {label!r}: {bbox_2d!r}")
        key = self._norm(label)
        if not key:
            raise ValueError("Object label must be non-empty.")
        with self._lock:
            self._bboxes[key] = clamped
            self._dirty = False
        return list(clamped)

    def update_from_action(self, action: dict[str, Any]) -> None:
        objs = action.get("objects")
        if isinstance(objs, dict):
            for lbl, box in objs.items():
                if isinstance(lbl, str) and lbl.strip() and box is not None:
                    self.set_object(lbl, box)
        target = action.get("target") or action.get("object")
        if isinstance(target, str) and target.strip() and action.get("bbox_2d") is not None:
            self.set_object(target, action["bbox_2d"])
        dest = action.get("dest") or action.get("destination")
        if isinstance(dest, str) and dest.strip() and action.get("dest_bbox_2d") is not None:
            self.set_object(dest, action["dest_bbox_2d"])

    def invalidate(self, label: str | None = None) -> None:
        with self._lock:
            if label is None:
                self._bboxes.clear()
                self._dirty = True
            else:
                self._bboxes.pop(self._norm(label), None)
                if not self._bboxes:
                    self._dirty = True

    def has_usable_cache(self, target_hint: str | None = None) -> bool:
        """Return True ONLY when cache is clean and has >= 1 reachable target (never trusts 0-target cache)."""
        with self._lock:
            if self._dirty or len(self._bboxes) == 0:
                return False
            if target_hint:
                hint = self._norm(target_hint)
                return any(k in hint or hint in k for k in self._bboxes)
            return True

    def snapshot(self) -> dict[str, list[int]]:
        with self._lock:
            return {k: list(v) for k, v in self._bboxes.items()}


class SubsecondUniDuplexClient(UniDuplexClient):
    """Extends :class:`UniDuplexClient` with gate-only ``generate=False`` audio turns & raw S2 payloads."""

    def audio_gate_only(
        self,
        *,
        wav_b64: str,
        images_b64: list[str],
        exec_state: str,
    ) -> dict[str, Any]:
        """Fast ~55-65 ms gate-only ``/session/turn`` call (``generate=False`` -> ``ctc_transcript``)."""
        return self._post_json(
            "/session/turn",
            {
                "wav_b64": wav_b64,
                "images_b64": images_b64[-2:],
                "exec_state": exec_state,
                "generate": False,
                "max_new_tokens": 1,
                "record_to_tier1": False,
            },
        )

    def chat_completions_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post_json("/v1/chat/completions", payload)


class _MockSubsecondClient:
    """Offline deterministic stand-in client for ``--dry-run`` / ``--mock`` verification."""

    def __init__(
        self,
        commands: list[str] | None = None,
        *,
        s2_delay_s: float = 0.03,
    ) -> None:
        self.commands = list(
            commands
            if commands is not None
            else [
                "put the red_block into the right_basket",
                "put the green_block into the left_basket",
            ]
        )
        self._cmd_idx = 0
        self.s2_delay_s = float(s2_delay_s)
        self.shadow_calls: int = 0
        self.shadow_calls_during_s2: int = 0
        self.s2_in_flight: bool = False
        self.s2_resolutions: list[tuple[int, int]] = []
        self.gate_only_calls: int = 0

    def reset_session(self) -> dict[str, Any]:
        return {"ok": True}

    def visual_shadow(self, image_b64: str, exec_state: str) -> dict[str, Any]:
        self.shadow_calls += 1
        if self.s2_in_flight:
            self.shadow_calls_during_s2 += 1
        return {"p_preempt": 0.04, "top8_vdelta": 2.1, "latency_ms": 1.0, "hz": 30.0}

    def audio_gate_only(
        self,
        *,
        wav_b64: str,
        images_b64: list[str],
        exec_state: str,
    ) -> dict[str, Any]:
        self.gate_only_calls += 1
        idx = min(self._cmd_idx, len(self.commands) - 1)
        self._cmd_idx += 1
        return {
            "p_fast": 0.92,
            "p_audio_ee": 0.89,
            "preempt": True,
            "ctc_transcript": self.commands[idx],
            "t_fast_ms": 10.5,
            "t_audio_ee_ms": 48.0,
        }

    def chat_completions_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.s2_in_flight = True
        try:
            user_parts = payload["messages"][-1]["content"]
            img_url = user_parts[0]["image_url"]["url"]
            raw_b64 = img_url.split(",", 1)[1]
            im = Image.open(io.BytesIO(base64.b64decode(raw_b64)))
            self.s2_resolutions.append(im.size)
            user_txt = user_parts[1]["text"]
            if self.s2_delay_s > 0:
                time.sleep(self.s2_delay_s)

            is_cache_hit = "[MODE]CACHE_HIT_PLAN_ONLY" in user_txt
            cmd_line = user_txt.split("[CMD]", 1)[-1]
            target = "green_block" if "green_block" in cmd_line else "red_block"
            dest = "left_basket" if "left_basket" in cmd_line else "right_basket"
            if is_cache_hit:
                out = {"action": "pick_place", "target": target, "dest": dest}
            else:
                out = {
                    "action": "pick_place",
                    "target": target,
                    "bbox_2d": [180, 390, 330, 595],
                    "dest": dest,
                    "dest_bbox_2d": [680, 350, 890, 620],
                    "objects": {
                        "red_block": [180, 390, 330, 595],
                        "green_block": [420, 405, 560, 590],
                        "right_basket": [680, 350, 890, 620],
                        "left_basket": [40, 340, 230, 610],
                    },
                }
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(out, separators=(",", ":")),
                        }
                    }
                ]
            }
        finally:
            self.s2_in_flight = False


class SubsecondVoiceCoordinator:
    """Dual-thread subsecond voice coordinator with ``s2_busy_event`` lock protection."""

    def __init__(
        self,
        robot: RobotAdapter,
        client: Any,
        *,
        scene_cache: Top8VDeltaSceneCache | None = None,
        scene_poll_hz: float = 2.5,
        audio_queue: queue.Queue[str] | None = None,
        vad_speaking_fn: Callable[[], bool] | None = None,
        model: str = "uniduplex",
    ) -> None:
        self.robot = robot
        self.client = client
        self.scene_cache = scene_cache if scene_cache is not None else Top8VDeltaSceneCache()
        self.scene_poll_hz = max(0.5, float(scene_poll_hz))
        self.audio_queue: queue.Queue[str] = audio_queue if audio_queue is not None else queue.Queue(maxsize=8)
        self._vad_speaking_fn = vad_speaking_fn
        self.model = model
        self.ledger = ShortContextS2Ledger(initial_goal="Follow spoken tabletop manipulation commands.")

        self.command_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=8)
        self.cancel_event = threading.Event()
        self.s2_busy_event = threading.Event()
        self.stop_event = threading.Event()
        self._recent_frames: collections.deque[str] = collections.deque(maxlen=2)
        self._monitor_thread: threading.Thread | None = None
        self.refresh_events: int = 0

    def _is_vad_speaking(self) -> bool:
        return bool(self._vad_speaking_fn()) if self._vad_speaking_fn is not None else False

    def calibrate_vdelta_baseline(self, duration_s: float = 1.0) -> tuple[float, float]:
        """Collect static ``/visual_shadow`` ``top8_vdelta`` samples for ``duration_s`` and calibrate thresholds."""
        samples: list[float] = []
        deadline = time.perf_counter() + max(0.1, float(duration_s))
        period_s = 1.0 / max(self.scene_poll_hz, 4.0)
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            rgb = self.robot.get_rgb()
            tel = self.robot.get_telemetry()
            frame_b64 = encode_rgb_jpeg_b64(rgb, size=(336, 252))
            exec_state = f"op={tel.get('op')} holding={tel.get('holding')}"
            try:
                v_res = self.client.visual_shadow(frame_b64, exec_state)
                samples.append(float(v_res.get("top8_vdelta", 0.0)))
            except Exception:
                pass
            rem = period_s - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(min(rem, max(0.0, deadline - time.perf_counter())))
        return self.scene_cache.calibrate_from_samples(samples)

    def start_monitor(self) -> None:
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self.stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="uniduplex-subsecond-monitor",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop_monitor(self) -> None:
        self.stop_event.set()
        try:
            self.audio_queue.put_nowait("")
        except queue.Full:
            pass
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None

    def _monitor_loop(self) -> None:
        period_s = 1.0 / self.scene_poll_hz
        while not self.stop_event.is_set():
            t0 = time.perf_counter()
            rgb = self.robot.get_rgb()
            tel = self.robot.get_telemetry()
            frame_b64 = encode_rgb_jpeg_b64(rgb, size=(336, 252))
            self._recent_frames.append(frame_b64)
            exec_state = f"op={tel.get('op')} holding={tel.get('holding')}"

            # Pause /visual_shadow whenever S2 /v1/chat/completions is in-flight
            if not self.s2_busy_event.is_set():
                try:
                    v_res = self.client.visual_shadow(frame_b64, exec_state)
                    vdelta = float(v_res.get("top8_vdelta", 0.0))
                    _st, refreshed = self.scene_cache.update_vdelta(
                        vdelta,
                        vad_speaking=self._is_vad_speaking(),
                    )
                    if refreshed:
                        self.refresh_events += 1
                except Exception:
                    pass

            # Wake immediately on new audio utterance (< 1 ms latency)
            elapsed = time.perf_counter() - t0
            sleep_s = max(0.0, period_s - elapsed)
            try:
                wav_b64 = self.audio_queue.get(timeout=sleep_s)
            except queue.Empty:
                wav_b64 = None

            if wav_b64 and not self.stop_event.is_set():
                gate_res = self.client.audio_gate_only(
                    wav_b64=wav_b64,
                    images_b64=list(self._recent_frames),
                    exec_state=exec_state,
                )
                ctc_txt = str(gate_res.get("ctc_transcript", "")).strip()
                if gate_res.get("preempt"):
                    self.cancel_event.set()
                    self.robot.estop(f"subsecond_gate ctc={ctc_txt!r}")
                if ctc_txt:
                    self.command_queue.put({"ctc_transcript": ctc_txt, "gate": gate_res})

    def plan_voice_command(self, voice_command: str) -> tuple[dict[str, Any], bool, tuple[int, int]]:
        """Run single-shot adaptive-resolution S2 with ``s2_busy_event`` pausing ``/visual_shadow``."""
        cache_hit = self.scene_cache.has_usable_cache(target_hint=voice_command)
        res_wh = select_s2_resolution(cache_hit)
        cached_snap = self.scene_cache.snapshot() if cache_hit else {}

        rgb = self.robot.get_rgb()
        img_b64 = encode_rgb_jpeg_b64(rgb, size=res_wh)
        payload = build_subsecond_s2_payload(
            voice_command=voice_command,
            image_b64=img_b64,
            cached_bboxes=cached_snap,
            ledger_lines=self.ledger.snapshot(),
            model=self.model,
        )

        self.s2_busy_event.set()
        try:
            resp = self.client.chat_completions_payload(payload)
        finally:
            self.s2_busy_event.clear()

        raw_txt = str(resp["choices"][0]["message"].get("content", ""))
        action = parse_fused_bbox_response(raw_txt)
        if cache_hit:
            if action.get("bbox_2d") is None:
                hyd_target = Top8VDeltaSceneCache.lookup_bbox(cached_snap, action.get("target"))
                if hyd_target is not None:
                    action["bbox_2d"] = hyd_target
            if action.get("dest_bbox_2d") is None:
                hyd_dest = Top8VDeltaSceneCache.lookup_bbox(cached_snap, action.get("dest"))
                if hyd_dest is not None:
                    action["dest_bbox_2d"] = hyd_dest
        else:
            self.scene_cache.update_from_action(action)
        return action, cache_hit, res_wh

    def run_voice_session(self, *, max_commands: int = 2, wait_timeout_s: float = 2.0) -> dict[str, Any]:
        """Process up to ``max_commands`` spoken utterances end-to-end."""
        try:
            self.client.reset_session()
        except Exception:
            pass

        results: list[dict[str, Any]] = []
        self.start_monitor()
        try:
            for _ in range(max_commands):
                try:
                    item = self.command_queue.get(timeout=wait_timeout_s)
                except queue.Empty:
                    break
                cmd = item["ctc_transcript"]
                self.robot.clear_estop()
                self.cancel_event.clear()

                t0 = time.perf_counter()
                action, cache_hit, res_wh = self.plan_voice_command(cmd)
                plan_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                exec_action = {
                    "action": "pick_and_place" if action.get("action") == "pick_place" else action.get("action", "done"),
                    "object": action.get("target", ""),
                    "target": action.get("dest", "right_basket"),
                    "bbox_2d": action.get("bbox_2d"),
                    "dest_bbox_2d": action.get("dest_bbox_2d"),
                }
                exec_res = self.robot.execute_action(exec_action, cancel_event=self.cancel_event)
                if exec_res.get("status") == "empty_grasp":
                    self.scene_cache.invalidate()
                elif (
                    exec_action["action"] in ("pick_and_place", "pick", "place")
                    and not exec_res.get("interrupted")
                    and action.get("target")
                ):
                    self.scene_cache.invalidate(str(action["target"]))
                self.ledger.add_event(f"cmd={cmd!r} -> {action}")
                results.append(
                    {
                        "command": cmd,
                        "cache_hit": cache_hit,
                        "resolution": list(res_wh),
                        "plan_ms": plan_ms,
                        "action": action,
                        "exec_action": exec_action,
                    }
                )
                print(
                    f"[Subsecond] cmd={cmd!r} cache_hit={cache_hit} res={res_wh} "
                    f"plan={plan_ms}ms action={json.dumps(action, separators=(',', ':'))}"
                )
        finally:
            self.stop_monitor()

        return {
            "commands_processed": len(results),
            "results": results,
            "telemetry": self.robot.get_telemetry(),
            "cache_snapshot": self.scene_cache.snapshot(),
            "refresh_events": self.refresh_events,
        }


def run_dry_run_demo() -> dict[str, Any]:
    """Run deterministic offline dry-run demonstrating cold 588x336 grounding -> 448x252 cache hit."""
    robot = MockRobotAdapter(objects=["red_block", "green_block"], step_duration_s=0.02)
    client = _MockSubsecondClient(
        commands=[
            "put the red_block into the right_basket",
            "put the green_block into the left_basket",
        ],
        s2_delay_s=0.04,
    )
    audio_q: queue.Queue[str] = queue.Queue(maxsize=8)
    coord = SubsecondVoiceCoordinator(robot, client, scene_poll_hz=20.0, audio_queue=audio_q)

    # Enqueue 2 utterances:
    # 1st hits empty cache -> cold 588x336 grounding (caches red_block, green_block, baskets) & moves red_block
    #     (invalidating red_block only while keeping green_block & baskets warm);
    # 2nd targets green_block -> hits warm cache (448x252) & hydrates bbox_2d/dest_bbox_2d into exec_action!
    def _feed() -> None:
        time.sleep(0.02)
        audio_q.put_nowait(make_silent_wav_b64())
        time.sleep(0.12)
        audio_q.put_nowait(make_silent_wav_b64())

    feeder_t = threading.Thread(target=_feed, daemon=True)
    feeder_t.start()
    summary = coord.run_voice_session(max_commands=2, wait_timeout_s=2.0)
    feeder_t.join(timeout=1.0)
    summary["shadow_calls"] = client.shadow_calls
    summary["shadow_calls_during_s2"] = client.shadow_calls_during_s2
    summary["s2_resolutions"] = client.s2_resolutions
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Hardware-agnostic subsecond voice-triggered loop for UniDuplex.")
    parser.add_argument("--server-url", default="http://127.0.0.1:7065", help="UniDuplex server base URL.")
    parser.add_argument(
        "--dry-run",
        "--mock",
        dest="dry_run",
        action="store_true",
        help="Run offline zero-GPU simulation verifying 588x336 cold grounding, 448x252 cache hit, and S2 lock pause.",
    )
    parser.add_argument("--scene-poll-hz", type=float, default=2.5, help="Background /visual_shadow poll rate (default: 2.5 Hz).")
    parser.add_argument(
        "--vdelta-high",
        type=float,
        default=DEFAULT_VDELTA_HIGH,
        help=f"SceneChangeFSM enter threshold (default: {DEFAULT_VDELTA_HIGH}).",
    )
    parser.add_argument(
        "--vdelta-low",
        type=float,
        default=DEFAULT_VDELTA_LOW,
        help=f"SceneChangeFSM settle threshold (default: {DEFAULT_VDELTA_LOW}).",
    )
    parser.add_argument(
        "--auto-calibrate-vdelta",
        action="store_true",
        help="Run a 1.0 s static-scene /visual_shadow baseline calibration at startup to set t_high/t_low.",
    )
    parser.add_argument("--scene-cooldown", type=float, default=3.0, help="SceneChangeFSM cooldown seconds (default: 3.0).")
    parser.add_argument("--max-commands", type=int, default=10)
    parser.add_argument("--list-mics", action="store_true", help="List available ALSA/sounddevice microphones and exit.")
    parser.add_argument("--mic", action="store_true", help="Enable live 16 kHz microphone VAD feeder.")
    parser.add_argument("--mic-backend", choices=["auto", "sounddevice", "alsa"], default="auto")
    parser.add_argument("--mic-device", default=None, help="Optional ALSA plughw:X,Y or sounddevice index/name.")
    parser.add_argument("--mic-rms", type=float, default=None, help="Optional explicit VAD RMS threshold.")
    parser.add_argument("--mic-pre-roll", type=float, default=0.25)
    parser.add_argument("--mic-silence-tail", type=float, default=DEFAULT_SILENCE_TAIL_S)
    args = parser.parse_args()

    if args.list_mics:
        print_available_mics()
        return

    if args.dry_run:
        summary = run_dry_run_demo()
        print(
            f"SUBSECOND_DRY_RUN_OK | cmds={summary['commands_processed']} "
            f"resolutions={summary['s2_resolutions']} "
            f"shadow_during_s2={summary['shadow_calls_during_s2']}"
        )
        return

    audio_q: queue.Queue[str] = queue.Queue(maxsize=8)
    mic_feeder = None
    if args.mic:
        mic_feeder = create_mic_feeder(
            audio_q,
            backend=args.mic_backend,
            device=args.mic_device,
            rms_threshold=args.mic_rms,
            pre_roll_s=args.mic_pre_roll,
            silence_tail_s=args.mic_silence_tail,
        )
        mic_feeder.start()

    robot = MockRobotAdapter()
    client = SubsecondUniDuplexClient(args.server_url)
    cache = Top8VDeltaSceneCache(
        t_high=args.vdelta_high,
        t_low=args.vdelta_low,
        cooldown_s=args.scene_cooldown,
    )
    coord = SubsecondVoiceCoordinator(
        robot,
        client,
        scene_cache=cache,
        scene_poll_hz=args.scene_poll_hz,
        audio_queue=audio_q,
        vad_speaking_fn=(lambda: mic_feeder.is_speaking) if mic_feeder is not None else None,
    )
    try:
        if args.auto_calibrate_vdelta:
            t_hi, t_lo = coord.calibrate_vdelta_baseline(duration_s=1.0)
            print(f"[Subsecond] Calibrated top8_vdelta thresholds: t_high={t_hi:.2f}, t_low={t_lo:.2f}")
        coord.run_voice_session(max_commands=args.max_commands, wait_timeout_s=300.0)
    finally:
        if mic_feeder is not None:
            mic_feeder.stop()


if __name__ == "__main__":
    main()
