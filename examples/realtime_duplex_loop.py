#!/usr/bin/env python3
"""True dual-thread, robot-agnostic UniDuplex full-duplex closed-loop template.

Architecture (zero blocking blind-gaps during 3-8 s robot motion execution):
  1. **Background Monitor Thread** (20-30 Hz): continuously polls ``/visual_shadow``
     with ``VisualDebounceMonitor`` (``tau_vis=0.70, debounce_k=2``) AND drains
     ``audio_queue`` -> ``POST /session/turn_stream`` (SSE).
     - On ``event: gate`` (``preempt=True``) or visual anomaly: IMMEDIATELY sets
       ``cancel_event`` and invokes ``robot.estop()`` (< 20 ms halt latency!).
     - Awaits the trailing ``event: reply`` / ``event: done`` from the SAME SSE stream:
       * If ``visual_rejected=True`` (``grounded_preempt=False``, e.g., user asked
         for an absent object): logs ``[VISUAL_REJECT]`` to the O(1) ledger, calls
         ``robot.clear_estop()``, clears ``cancel_event``, and resumes the prior goal!
       * If ``grounded_preempt=True``: keeps the stop latched, logs the spoken
         redirect to the O(1) ledger, and triggers foreground replanning.
  2. **Foreground Planning & Execution Thread**: runs O(1) short-context S2 planning
     (``ShortContextS2Ledger``, ~500-700 prompt tokens/turn) and calls interruptible
     ``robot.execute_action(action, cancel_event)``. After a grounded mid-air E-stop,
     calls ``robot.clear_camera_view()`` to lift/side-park the arm out of top-down
     camera occlusion before capturing a fresh replanning frame.
  3. **Optional USB Microphone VAD Feeder** (``--mic``): streams 16 kHz mono WAV
     utterances from ``examples/mic_vad_feeder.py`` directly into ``audio_queue``.

Examples:
    # Offline zero-server dual-thread simulation (CPU / CI):
    python examples/realtime_duplex_loop.py --dry-run
    python examples/realtime_duplex_loop.py --mock

    # Live against a running UniDuplex server (with optional USB microphone):
    python examples/realtime_duplex_loop.py --server-url http://127.0.0.1:7065 --mic
"""

from __future__ import annotations

import abc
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
import urllib.request
import wave
from dataclasses import dataclass, field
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

DEFAULT_S2_SYSTEM_PROMPT = (
    "You are UniDuplex, a real-time single-model full-duplex tabletop robot planner with O(1) Tiered-KV memory. "
    "Inspect the current camera image, [SCENE], and [TIER1_MEMORY]. "
    "Any [LIVE_HUMAN_REDIRECT] in [TIER1_MEMORY] immediately overrides the initial sorting rule. "
    "Reply ONLY with ONE compact JSON object (no markdown fences):\n"
    '- {"action": "pick_and_place", "object": "<name>", "target": "<destination>", "reason": "<short>"}\n'
    '- {"action": "place_held", "target": "<destination>", "reason": "<short>"}\n'
    '- {"action": "done", "reason": "<short>"}'
)


class RobotAdapter(abc.ABC):
    """Minimal interruptible hardware adapter interface for any physical robot arm."""

    @abc.abstractmethod
    def get_rgb(self) -> np.ndarray:
        """Return latest RGB camera frame as ``(H, W, 3)`` uint8 array."""

    @abc.abstractmethod
    def get_telemetry(self) -> dict[str, Any]:
        """Return current execution telemetry (e.g. ``op``, ``holding``, ``placed``)."""

    @abc.abstractmethod
    def estop(self, reason: str) -> None:
        """Immediately halt robot motion mid-trajectory."""

    def clear_estop(self) -> None:
        """Release E-stop latch so motion can resume (e.g., after ``visual_rejected=True``)."""

    def clear_camera_view(self) -> None:
        """Slightly lift or side-park the arm to clear top-down camera occlusion before replanning."""

    @abc.abstractmethod
    def execute_action(
        self,
        action: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Execute a high-level S2 action interruptibly, returning ``{'interrupted': bool, 'status': str}``."""


# Alias for external callers referencing RobotInterface
RobotInterface = RobotAdapter


class MockRobotAdapter(RobotAdapter):
    """Hardware-free interruptible tabletop robot for dry-run and dual-thread testing."""

    def __init__(
        self,
        objects: list[str] | None = None,
        *,
        step_duration_s: float = 0.12,
        poll_interval_s: float = 0.005,
    ) -> None:
        self.remaining = list(objects or ["red_block", "green_block", "blue_block"])
        self.placed: dict[str, str] = {}
        self.holding: str | None = None
        self.op: str = "idle"
        self.estopped: bool = False
        self.step_duration_s = max(0.0, float(step_duration_s))
        self.poll_interval_s = max(0.001, float(poll_interval_s))
        self.estop_events: list[str] = []
        self.clear_estop_events: int = 0
        self.clear_camera_view_calls: int = 0
        self._lock = threading.Lock()

    def get_rgb(self) -> np.ndarray:
        with self._lock:
            rem = list(self.remaining)
        frame = np.full((252, 336, 3), 215, dtype=np.uint8)
        if "red_block" in rem:
            frame[100:150, 60:110] = (210, 45, 45)
        if "green_block" in rem:
            frame[100:150, 145:195] = (45, 175, 65)
        if "blue_block" in rem:
            frame[100:150, 230:280] = (50, 90, 210)
        return frame

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "op": self.op,
                "estopped": self.estopped,
                "holding": self.holding is not None,
                "holding_object": self.holding,
                "remaining_on_table": list(self.remaining),
                "already_placed": dict(self.placed),
            }

    def estop(self, reason: str) -> None:
        with self._lock:
            self.estopped = True
            self.op = "estopped"
            self.estop_events.append(reason)

    def clear_estop(self) -> None:
        with self._lock:
            self.estopped = False
            if self.op == "estopped":
                self.op = "resumed"
            self.clear_estop_events += 1

    def clear_camera_view(self) -> None:
        with self._lock:
            self.clear_camera_view_calls += 1
            self.op = "parked_clear_view"

    def execute_action(
        self,
        action: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        kind = str(action.get("action", "done"))
        with self._lock:
            self.op = f"executing_{kind}"

        # Simulate interruptible physical trajectory execution
        if self.step_duration_s > 0.0 and kind != "done":
            deadline = t0 + self.step_duration_s
            while time.perf_counter() < deadline:
                if (cancel_event is not None and cancel_event.is_set()) or self.estopped:
                    return {
                        "interrupted": True,
                        "status": "interrupted",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "telemetry": self.get_telemetry(),
                    }
                rem_sleep = min(self.poll_interval_s, max(0.0, deadline - time.perf_counter()))
                if cancel_event is not None:
                    if cancel_event.wait(timeout=rem_sleep):
                        return {
                            "interrupted": True,
                            "status": "interrupted",
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "telemetry": self.get_telemetry(),
                        }
                else:
                    time.sleep(rem_sleep)

        if (cancel_event is not None and cancel_event.is_set()) or self.estopped:
            return {
                "interrupted": True,
                "status": "interrupted",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "telemetry": self.get_telemetry(),
            }

        with self._lock:
            if kind == "pick_and_place":
                obj = str(action.get("object", ""))
                target = str(action.get("target", "right_basket"))
                if obj in self.remaining:
                    self.remaining.remove(obj)
                    self.placed[obj] = target
                self.holding = None
                self.op = f"placed_{obj}"
            elif kind == "place_held":
                target = str(action.get("target", "right_basket"))
                if self.holding is not None:
                    self.placed[self.holding] = target
                    self.holding = None
                self.op = "placed_held"
            elif kind == "done":
                self.op = "done"

        return {
            "interrupted": False,
            "status": "completed",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "telemetry": self.get_telemetry(),
        }


@dataclass
class VisualDebounceMonitor:
    """Gear-1 visual anomaly debouncer (recommended real-robot setting: ``tau_vis=0.70, debounce_k=2``)."""

    tau_vis: float = 0.70
    debounce_k: int = 2
    _consec_hits: int = 0

    def reset(self) -> None:
        self._consec_hits = 0

    def update(self, p_preempt: float) -> bool:
        """Feed one ``/visual_shadow`` score; returns True only on ``debounce_k`` consecutive hits."""
        if float(p_preempt) >= self.tau_vis:
            self._consec_hits += 1
        else:
            self._consec_hits = 0
        return self._consec_hits >= max(1, int(self.debounce_k))


@dataclass
class ShortContextS2Ledger:
    """Thread-safe bounded O(1) short-context S2 ledger (~500-700 prompt tokens per decision)."""

    initial_goal: str
    max_entries: int = 6
    entries: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.entries:
            self.entries.append(f"Initial goal: {self.initial_goal}")

    def add_event(self, note: str) -> None:
        with self._lock:
            self.entries.append(note.strip())
            if len(self.entries) > self.max_entries:
                self.entries = [self.entries[0], *self.entries[-(self.max_entries - 1) :]]

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self.entries)

    def build_messages(
        self,
        *,
        scene_state: dict[str, Any],
        image_b64: str,
        system_prompt: str = DEFAULT_S2_SYSTEM_PROMPT,
    ) -> list[dict[str, Any]]:
        """Build a compact single-turn O(1) OpenAI multimodal payload."""
        items = self.snapshot()[-self.max_entries :]
        ledger_lines = "\n".join(f"- {item}" for item in items)
        user_text = (
            f"[SCENE] {json.dumps(scene_state, ensure_ascii=False)}\n"
            f"[TIER1_MEMORY]\n{ledger_lines}\n"
            "Decide the single next JSON action now."
        )
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]


def encode_rgb_jpeg_b64(rgb: np.ndarray, size: tuple[int, int] = (336, 252)) -> str:
    im = Image.fromarray(rgb).convert("RGB").resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_silent_wav_b64(duration_s: float = 0.25, sr: int = 16000) -> str:
    pcm = np.zeros(max(1600, int(duration_s * sr)), dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_json_action(text: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"S2 response did not contain a JSON object: {text!r}")
    return json.loads(match.group(0))


class UniDuplexClient:
    """Thin stdlib HTTP + SSE client for UniDuplex server endpoints."""

    def __init__(self, base_url: str = "http://127.0.0.1:7065", timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset_session(self) -> dict[str, Any]:
        return self._post_json("/session/reset", {})

    def visual_shadow(self, image_b64: str, exec_state: str) -> dict[str, Any]:
        return self._post_json("/visual_shadow", {"images_b64": [image_b64], "exec_state": exec_state})

    def plan_s2(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "uniduplex",
        max_tokens: int = 128,
        temperature: float = 0.6,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        )

    def stream_audio_turn(
        self,
        *,
        wav_b64: str,
        images_b64: list[str],
        exec_state: str,
        on_fast_gate_preempt: Callable[[dict[str, Any]], None] | None = None,
        on_gate_preempt: Callable[[dict[str, Any]], None] | None = None,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        """Call ``POST /session/turn_stream`` (SSE), firing optional ``on_fast_gate_preempt`` (~11 ms) & ``on_gate_preempt`` (~60 ms)."""
        req = urllib.request.Request(
            f"{self.base_url}/session/turn_stream",
            data=json.dumps(
                {
                    "wav_b64": wav_b64,
                    "images_b64": images_b64[-2:],
                    "exec_state": exec_state,
                    "generate": True,
                    "max_new_tokens": max_new_tokens,
                    "record_to_tier1": True,
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        cur_event = "message"
        cur_data: list[str] = []
        done_payload: dict[str, Any] = {}

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw_bytes in resp:
                line = raw_bytes.decode("utf-8").rstrip("\r\n")
                if not line:
                    if cur_data:
                        payload = json.loads("\n".join(cur_data))
                        is_gate_hit = bool(
                            payload.get("preempt") or payload.get("fast_preempt") or payload.get("barge_in")
                        )
                        if cur_event == "fast_gate":
                            if is_gate_hit and on_fast_gate_preempt is not None:
                                on_fast_gate_preempt(payload)
                        elif cur_event == "gate" and is_gate_hit and on_gate_preempt is not None:
                            on_gate_preempt(payload)
                        elif cur_event == "done":
                            done_payload = payload
                        cur_event = "message"
                        cur_data = []
                    continue
                if line.startswith("event:"):
                    cur_event = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    cur_data.append(line[len("data:") :].strip())

        if cur_data:
            payload = json.loads("\n".join(cur_data))
            if cur_event == "done":
                done_payload = payload
        return done_payload


class _MockDryRunClient:
    """Offline stand-in client for ``--dry-run`` / ``--mock`` dual-thread simulation."""

    def __init__(self, audio_script: list[dict[str, Any]] | None = None) -> None:
        self.audio_script = list(
            audio_script
            if audio_script is not None
            else [
                {
                    "gate": {"preempt": True, "p_fast": 0.94, "p_ee": 0.91, "ctc_txt": "put remaining blocks in left basket"},
                    "reply_delay_s": 0.015,
                    "done": {
                        "preempt": True,
                        "acoustic_preempt": True,
                        "grounded_preempt": True,
                        "visual_rejected": False,
                        "ctc_transcript": "put remaining blocks in left basket",
                        "text": "Got it, switching remaining blocks to left_basket.",
                    },
                }
            ]
        )
        self._audio_idx = 0
        self.visual_ticks = 0

    def reset_session(self) -> dict[str, Any]:
        return {"ok": True}

    def visual_shadow(self, image_b64: str, exec_state: str) -> dict[str, Any]:
        self.visual_ticks += 1
        return {"p_preempt": 0.05, "latency_ms": 1.0, "hz": 30.0}

    def stream_audio_turn(
        self,
        *,
        wav_b64: str,
        images_b64: list[str],
        exec_state: str,
        on_gate_preempt: Callable[[dict[str, Any]], None] | None = None,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        idx = min(self._audio_idx, len(self.audio_script) - 1)
        self._audio_idx += 1
        spec = self.audio_script[idx]
        gate = spec["gate"]
        if (gate.get("preempt") or gate.get("barge_in")) and on_gate_preempt is not None:
            on_gate_preempt(gate)
        delay_s = float(spec.get("reply_delay_s", 0.01))
        if delay_s > 0:
            time.sleep(delay_s)
        return dict(spec["done"])

    def plan_s2(self, messages: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        user_parts = messages[-1]["content"]
        txt = user_parts[-1]["text"] if isinstance(user_parts, list) else str(user_parts)
        scene_m = re.search(r"\[SCENE\]\s*(\{[^\n]+\})", txt)
        scene = json.loads(scene_m.group(1)) if scene_m else {}
        rem = scene.get("remaining_on_table") or []
        if not rem:
            action = {"action": "done", "reason": "all blocks placed"}
        else:
            dest = "left_basket" if "left_basket" in txt else "right_basket"
            action = {"action": "pick_and_place", "object": rem[0], "target": dest, "reason": "next block"}
        return {"choices": [{"message": {"role": "assistant", "content": json.dumps(action)}}]}


class FullDuplexCoordinator:
    """Dual-thread full-duplex coordinator: concurrent 20-30 Hz monitor + interruptible executor."""

    def __init__(
        self,
        robot: RobotAdapter,
        client: Any,
        *,
        initial_goal: str = "Place red_block, green_block, and blue_block into right_basket.",
        tau_vis: float = 0.70,
        debounce_k: int = 2,
        monitor_hz: float = 25.0,
        audio_queue: queue.Queue[str] | None = None,
    ) -> None:
        self.robot = robot
        self.client = client
        self.ledger = ShortContextS2Ledger(initial_goal=initial_goal)
        self.vis_mon = VisualDebounceMonitor(tau_vis=tau_vis, debounce_k=debounce_k)
        self.monitor_hz = max(1.0, float(monitor_hz))
        self.audio_queue: queue.Queue[str] = audio_queue if audio_queue is not None else queue.Queue(maxsize=8)

        self.cancel_event = threading.Event()
        self.stop_event = threading.Event()
        self._resolution_ready = threading.Event()
        self._resolution_ready.set()
        self._state_lock = threading.Lock()
        self._recent_frames: collections.deque[str] = collections.deque(maxlen=2)
        self._monitor_thread: threading.Thread | None = None

        self._last_interrupt_outcome: str | None = None  # "visual_rejected" | "grounded_preempt"
        self._last_preempt_source: str | None = None  # "audio" | "visual"
        self.monitor_ticks: int = 0
        self.visual_reject_recoveries: int = 0
        self.grounded_preempt_count: int = 0

    def start_monitor(self) -> None:
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self.stop_event.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, name="uniduplex-monitor", daemon=True)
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

    def _handle_audio_clip(self, wav_b64: str, exec_state: str) -> None:
        gate_fired = False

        def _on_gate(gate_payload: dict[str, Any]) -> None:
            nonlocal gate_fired
            gate_fired = True
            self._resolution_ready.clear()
            with self._state_lock:
                self._last_preempt_source = "audio"
                self._last_interrupt_outcome = None
            # Optimistic safety-first E-stop on SSE `event: gate` (~10-60 ms)
            self.cancel_event.set()
            self.robot.estop(
                f"audio_sse_gate p_fast={gate_payload.get('p_fast')} p_ee={gate_payload.get('p_ee')}"
            )

        try:
            done_res = self.client.stream_audio_turn(
                wav_b64=wav_b64,
                images_b64=list(self._recent_frames),
                exec_state=exec_state,
                on_gate_preempt=_on_gate,
            )
            if done_res.get("cancelled"):
                # A reset is neither a visual rejection nor permission to replan.
                self.stop_event.set()
                if not gate_fired:
                    self.cancel_event.set()
                    self.robot.estop("audio_turn_cancelled")
                self.ledger.add_event(f"[TURN_CANCELLED] {done_res.get('reason')}")
                return
            visual_rejected = bool(done_res.get("visual_rejected", False))
            grounded_preempt = bool(done_res.get("grounded_preempt", done_res.get("preempt", False)))
            ctc_txt = str(done_res.get("ctc_transcript", "")).strip()
            reply_txt = str(done_res.get("text", "")).strip()

            if visual_rejected:
                # Optimistic E-stop recovery: log [VISUAL_REJECT], clear E-stop & cancel_event, resume prior goal!
                self.ledger.add_event(f"[VISUAL_REJECT] ctc={ctc_txt!r} | reply={reply_txt!r}")
                self.robot.clear_estop()
                self.cancel_event.clear()
                with self._state_lock:
                    self._last_interrupt_outcome = "visual_rejected"
                    self.visual_reject_recoveries += 1
            elif grounded_preempt:
                # True grounded redirect: ensure E-stop latched & signal foreground to clear_camera_view + replan
                if not gate_fired:
                    self.cancel_event.set()
                    self.robot.estop(f"audio_grounded_preempt ctc={ctc_txt!r}")
                self.ledger.add_event(f"[LIVE_HUMAN_REDIRECT] ctc={ctc_txt!r} | reply={reply_txt!r}")
                with self._state_lock:
                    self._last_preempt_source = "audio"
                    self._last_interrupt_outcome = "grounded_preempt"
                    self.grounded_preempt_count += 1
            elif gate_fired:
                # Gate fired optimistically but final done had preempt=False (e.g. non-preempt fallback)
                self.robot.clear_estop()
                self.cancel_event.clear()
                with self._state_lock:
                    self._last_interrupt_outcome = "visual_rejected"
            elif ctc_txt or reply_txt:
                self.ledger.add_event(f"[HUMAN_CHAT] ctc={ctc_txt!r} | reply={reply_txt!r}")
        finally:
            self._resolution_ready.set()

    def _monitor_loop(self) -> None:
        period_s = 1.0 / self.monitor_hz
        while not self.stop_event.is_set():
            tick_t0 = time.perf_counter()
            rgb = self.robot.get_rgb()
            tel = self.robot.get_telemetry()
            frame_b64 = encode_rgb_jpeg_b64(rgb, size=(336, 252))
            self._recent_frames.append(frame_b64)
            exec_state = f"op={tel.get('op')} holding={tel.get('holding')}"

            # 1. Gear-1 visual monitoring tick (tau_vis + debounce_k)
            try:
                v_res = self.client.visual_shadow(frame_b64, exec_state)
                p_vis = float(v_res.get("p_preempt", 0.0))
                self.monitor_ticks += 1
                if self.vis_mon.update(p_vis):
                    with self._state_lock:
                        self._last_preempt_source = "visual"
                        self._last_interrupt_outcome = "grounded_preempt"
                        self.grounded_preempt_count += 1
                    self.cancel_event.set()
                    self.robot.estop(f"visual_anomaly p_preempt={p_vis:.3f}")
                    self.ledger.add_event(
                        f"[VISUAL_PREEMPT] Anomaly detected (p={p_vis:.3f}); re-ground fresh coordinates."
                    )
                    self.vis_mon.reset()
            except Exception:
                pass

            # 2. Wait for next visual tick OR wake up immediately (<1 ms) when an audio clip arrives
            elapsed = time.perf_counter() - tick_t0
            sleep_s = max(0.0, period_s - elapsed)
            try:
                wav_b64 = self.audio_queue.get(timeout=sleep_s)
            except queue.Empty:
                wav_b64 = None

            if wav_b64 and not self.stop_event.is_set():
                self._handle_audio_clip(wav_b64, exec_state)

    def run_episode(
        self,
        *,
        max_steps: int = 8,
        on_step_start: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run foreground S2 planning + interruptible execution concurrently with background monitor."""
        try:
            self.client.reset_session()
        except Exception:
            pass

        actions_taken: list[dict[str, Any]] = []
        resume_action: dict[str, Any] | None = None
        self.start_monitor()
        try:
            for step in range(max_steps):
                if self.stop_event.is_set():
                    break
                if resume_action is not None:
                    action = resume_action
                    resume_action = None
                else:
                    # Capture a fresh frame and run O(1) short-context S2 planning
                    rgb = self.robot.get_rgb()
                    tel = self.robot.get_telemetry()
                    s2_img_b64 = encode_rgb_jpeg_b64(rgb, size=(448, 336))
                    msgs = self.ledger.build_messages(scene_state=tel, image_b64=s2_img_b64)
                    resp = self.client.plan_s2(msgs)
                    content = str(resp["choices"][0]["message"].get("content", ""))
                    action = parse_json_action(content)

                actions_taken.append(action)
                if on_step_start is not None:
                    on_step_start(step, action)
                print(f"[Step {step}] action={json.dumps(action, ensure_ascii=False)}")
                if self.stop_event.is_set() or action.get("action") == "done":
                    break

                exec_res = self.robot.execute_action(action, cancel_event=self.cancel_event)
                if exec_res.get("interrupted"):
                    # Wait for SSE stream `reply`/`done` to finalize visual_rejected vs grounded_preempt
                    if not self._resolution_ready.wait(timeout=10.0) or self.stop_event.is_set():
                        break
                    with self._state_lock:
                        outcome = self._last_interrupt_outcome
                        source = self._last_preempt_source
                        self._last_interrupt_outcome = None
                    if outcome == "visual_rejected":
                        # Visually rejected command: arm already cleared E-stop; resume prior goal cleanly!
                        print(f"[Step {step}] visual_rejected=True ({source}) -> resuming prior goal: {action}")
                        resume_action = action
                        continue

                    # Grounded preempt: clear top-down camera occlusion, release stop, and replan S2
                    print(f"[Step {step}] grounded_preempt=True ({source}) -> clear_camera_view() & replan S2")
                    self.robot.clear_camera_view()
                    self.robot.clear_estop()
                    self.cancel_event.clear()
                    continue

                self.ledger.add_event(
                    f"Executed {action.get('action')} -> {action.get('object', '')} to {action.get('target', '')}"
                )
        finally:
            self.stop_monitor()

        return {
            "steps": len(actions_taken),
            "actions": actions_taken,
            "telemetry": self.robot.get_telemetry(),
            "ledger_entries": self.ledger.snapshot(),
            "monitor_ticks": self.monitor_ticks,
            "visual_reject_recoveries": self.visual_reject_recoveries,
            "grounded_preempt_count": self.grounded_preempt_count,
        }


def run_duplex_episode(
    robot: RobotAdapter,
    *,
    server_url: str | None = None,
    dry_run: bool = False,
    tau_vis: float = 0.70,
    debounce_k: int = 2,
    monitor_hz: float = 25.0,
    max_steps: int = 8,
    audio_queue: queue.Queue[str] | None = None,
) -> dict[str, Any]:
    """Run a dual-thread full-duplex episode (live UniDuplex server or offline dry-run/mock)."""
    q: queue.Queue[str] = audio_queue if audio_queue is not None else queue.Queue(maxsize=8)
    client: Any = _MockDryRunClient() if dry_run else UniDuplexClient(server_url or "http://127.0.0.1:7065")
    coord = FullDuplexCoordinator(
        robot,
        client,
        tau_vis=tau_vis,
        debounce_k=debounce_k,
        monitor_hz=monitor_hz,
        audio_queue=q,
    )

    def _inject_dry_run_redirect(step: int, _action: dict[str, Any]) -> None:
        if dry_run and step == 1:
            q.put_nowait(make_silent_wav_b64())

    return coord.run_episode(max_steps=max_steps, on_step_start=_inject_dry_run_redirect)


def main() -> None:
    parser = argparse.ArgumentParser(description="UniDuplex dual-thread full-duplex closed-loop template.")
    parser.add_argument("--server-url", default="http://127.0.0.1:7065", help="UniDuplex server base URL.")
    parser.add_argument(
        "--dry-run",
        "--mock",
        dest="dry_run",
        action="store_true",
        help="Run completely offline dual-thread simulation with MockRobotAdapter (no server or GPU required).",
    )
    parser.add_argument("--tau-vis", type=float, default=0.70, help="Gear-1 visual preempt threshold (default: 0.70).")
    parser.add_argument("--debounce-k", type=int, default=2, help="Consecutive Gear-1 hits required (default: 2).")
    parser.add_argument("--monitor-hz", type=float, default=25.0, help="Background visual monitor rate (default: 25 Hz).")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--list-mics", action="store_true", help="List available ALSA/sounddevice microphones and exit.")
    parser.add_argument("--mic", action="store_true", help="Enable live 16 kHz USB/wireless microphone VAD feeder.")
    parser.add_argument(
        "--mic-backend",
        choices=["auto", "sounddevice", "alsa"],
        default="auto",
        help="Microphone capture backend (default: auto; prefers zero-dep ALSA on Linux).",
    )
    parser.add_argument("--mic-device", default=None, help="Optional ALSA plughw:X,Y or sounddevice index/name.")
    parser.add_argument(
        "--mic-rms",
        type=float,
        default=None,
        help="Optional explicit VAD RMS threshold (ALSA auto-calibrates over 0.6 s when omitted).",
    )
    parser.add_argument("--mic-pre-roll", type=float, default=0.25, help="Mic VAD pre-roll seconds (default: 0.25).")
    parser.add_argument(
        "--mic-silence-tail",
        type=float,
        default=DEFAULT_SILENCE_TAIL_S,
        help="Mic VAD hangover silence seconds (default: 0.45 for Mandarin sentences; 0.25-0.30 for short cmds).",
    )
    args = parser.parse_args()

    if args.list_mics:
        print_available_mics()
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

    robot = MockRobotAdapter(step_duration_s=0.08 if args.dry_run else 0.05)
    t0 = time.perf_counter()
    try:
        summary = run_duplex_episode(
            robot,
            server_url=args.server_url,
            dry_run=args.dry_run,
            tau_vis=args.tau_vis,
            debounce_k=args.debounce_k,
            monitor_hz=args.monitor_hz,
            max_steps=args.max_steps,
            audio_queue=audio_q,
        )
    finally:
        if mic_feeder is not None:
            mic_feeder.stop()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Episode finished in {elapsed_ms:.1f} ms | monitor_ticks={summary['monitor_ticks']} "
        f"| placed={summary['telemetry']['already_placed']}"
    )


if __name__ == "__main__":
    main()
