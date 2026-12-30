"""Hardware-agnostic full-duplex streaming microphone + visual-watcher client for OmniRUA.

Demonstrates the complete single-GPU streaming pattern without any robot-specific SDK:
  1. 50 ms live audio framing with 200 ms sliding-window mid-utterance barge-in via
     ``POST /audio/fast_gate`` (~8-15 ms, zero LLM forward).
  2. Adaptive silence segmentation (200 ms rapid cutoff while an action is executing vs.
     750 ms cutoff while idle so multi-clause instructions are not split mid-sentence).
  3. Single-pass continuous-audio planning via ``POST /audio/native_plan`` (``mode="native_nolora"``),
     splicing ``CTCAudioBridge`` embeddings directly into a custom JSON action prompt.
  4. Proactive foreground visual-condition monitoring via ``POST /v1/constrained_plan``
     with 2-frame rising-edge debouncing, cooldown protection, disappearance re-arming,
     and zero-hardcode LLM promotion of visual-trigger rules.

Quick offline verification (zero GPU, zero microphone):
    python examples/live_mic_duplex_client.py --mock

Live microphone streaming against a running OmniRUA server:
    python examples/live_mic_duplex_client.py --base-url http://127.0.0.1:7065
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import math
import os
import select
import shutil
import struct
import subprocess
import threading
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Any, Callable


DEFAULT_PLANNER_SYSTEM_PROMPT = """You are the real-time full-duplex controller for an embodied robot agent.
Given the user's spoken instruction, current execution state, and remembered rules, output ONLY a single line of valid JSON (no markdown code fences, no extra text).

Allowed JSON operations:
1. Emergency stop: {"op":"stop"} (trigger on urgent stop/halt/freeze/wait/pause commands).
2. Ignore background chatter or non-commands: {"op":"ignore"} (also ignore incomplete fragments like a lone "remember").
3. Long-term memory:
   - Proactive visual-condition trigger (whenever a rule triggers on seeing an object, person attribute, or visual event in the camera):
     {"op":"visual_rule","watch":"visible physical object, person appearance, or action","then":{...action JSON...},"text":"rule description"}
   - Voice-command custom rule (only when triggered by a spoken phrase rather than camera vision):
     {"op":"rule","text":"rule description","replace_index":null}
   - Query remembered rules: {"op":"memory_qa"}
   - Clear all rules: {"op":"clear_rules"}
4. Visual question answering about the live camera frame: {"op":"vision_qa"}
5. Generic robot action (customize for your robot backend):
   {"op":"action","name":"<verb_or_skill>","args":{}}
"""

VISUAL_PROMOTE_SYSTEM_PROMPT = (
    "Decide whether the user rule below specifies a visual-condition trigger "
    "(i.e., automatically perform an action when the camera sees a specific object, "
    "person appearance, or visual event).\n"
    '- If YES, output ONLY one line of valid JSON: '
    '{"op":"visual_rule","watch":"visible object/person/event","then":{"op":"action","name":"...","args":{}},"text":"original rule"}\n'
    '- If NO (e.g., a pure spoken-keyword rule), output ONLY: {"is_visual":false}'
)

VISUAL_WATCH_SYSTEM_PROMPT = (
    "You are a foreground visual-event detector for a robot camera. "
    "Focus ONLY on prominent objects or people clearly visible in the near foreground "
    "(roughly within 1.5 m or held toward the camera). Ignore tiny distant background clutter. "
    "Output a single word: YES or NO (if uncertain, output NO)."
)


def rms_pcm16(pcm: bytes) -> float:
    """Compute normalized RMS amplitude in [0, 1] for 16-bit signed little-endian PCM."""
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    mean_sq = sum(s * s for s in samples) / float(n)
    return math.sqrt(mean_sq) / 32768.0


def pcm16_to_wav_b64(pcm: bytes, sr: int = 16000) -> str:
    """Wrap raw mono 16-bit PCM bytes in a WAV container and base64-encode it."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of the first JSON object from a model response."""
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    """Send a JSON POST request using stdlib urllib and return the parsed dict."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class AdaptiveVadSegmenter:
    """50 ms frame VAD with 200 ms mid-utterance barge-in probes and adaptive silence cutoff."""

    sample_rate: int = 16000
    frame_ms: int = 50
    rms_thresh: float = 0.015
    pre_roll_frames: int = 4  # 200 ms
    probe_every_frames: int = 4  # 200 ms sliding-window probe while busy
    busy_silence_frames: int = 4  # 200 ms fast cutoff while executing
    idle_silence_frames: int = 15  # 750 ms cutoff when idle
    min_utterance_s: float = 0.30
    max_utterance_s: float = 6.0

    _pre_roll: collections.deque[bytes] = field(init=False, repr=False)
    _buf: bytearray = field(default_factory=bytearray, init=False, repr=False)
    _in_speech: bool = field(default=False, init=False)
    _speech_frames: int = field(default=0, init=False)
    _silence_frames: int = field(default=0, init=False)
    _last_probe_frame: int = field(default=0, init=False)
    _mid_stopped: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._pre_roll = collections.deque(maxlen=max(1, int(self.pre_roll_frames)))

    @property
    def bytes_per_frame(self) -> int:
        return int(self.sample_rate * 2 * self.frame_ms / 1000)

    def mark_mid_stopped(self) -> None:
        """Suppress duplicate mid-utterance probes for the current utterance after a halt."""
        self._mid_stopped = True

    def feed_frame(self, chunk: bytes, *, is_busy: bool = False) -> list[tuple[str, bytes]]:
        """Process one 50 ms PCM16 frame and return zero or more ('probe'|'utterance', pcm) events."""
        events: list[tuple[str, bytes]] = []
        energy = rms_pcm16(chunk)
        if energy >= self.rms_thresh:
            if not self._in_speech:
                self._in_speech = True
                self._mid_stopped = False
                self._speech_frames = 0
                self._last_probe_frame = 0
                self._buf.clear()
                for pr in self._pre_roll:
                    self._buf.extend(pr)
            self._silence_frames = 0
            self._speech_frames += 1
            self._buf.extend(chunk)
            if (
                is_busy
                and not self._mid_stopped
                and self._speech_frames >= self.probe_every_frames
                and (self._speech_frames - self._last_probe_frame) >= self.probe_every_frames
            ):
                self._last_probe_frame = self._speech_frames
                events.append(("probe", bytes(self._buf)))
        elif self._in_speech:
            self._buf.extend(chunk)
            self._silence_frames += 1
            sil_need = self.busy_silence_frames if is_busy else self.idle_silence_frames
            max_bytes = int(self.sample_rate * 2 * self.max_utterance_s)
            if self._silence_frames >= sil_need or len(self._buf) >= max_bytes:
                dur_s = len(self._buf) / float(self.sample_rate * 2)
                if dur_s >= self.min_utterance_s:
                    events.append(("utterance", bytes(self._buf)))
                self._in_speech = False
                self._silence_frames = 0
                self._speech_frames = 0
                self._last_probe_frame = 0
                self._mid_stopped = False
                self._buf.clear()
        else:
            self._pre_roll.append(chunk)
        return events


@dataclass
class VisualConditionRule:
    """State for one rising-edge proactive visual-condition trigger."""

    watch: str
    then: dict[str, Any]
    text: str
    present: bool = False
    consec_yes: int = 0
    consec_no: int = 0
    last_fired: float = 0.0


class VisualConditionWatcher:
    """2-frame rising-edge debounced visual-condition monitor backed by /v1/constrained_plan."""

    def __init__(
        self,
        *,
        confirm_frames: int = 2,
        rearm_frames: int = 2,
        cooldown_s: float = 4.0,
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.rearm_frames = max(1, int(rearm_frames))
        self.cooldown_s = float(cooldown_s)
        self._lock = threading.Lock()
        self.rules: list[VisualConditionRule] = []

    def register(self, watch: str, then_op: dict[str, Any], text: str = "") -> VisualConditionRule:
        watch_clean = watch.strip()
        rule = VisualConditionRule(
            watch=watch_clean,
            then=dict(then_op),
            text=(text or f"When {watch_clean} appears, execute {then_op}").strip(),
        )
        with self._lock:
            self.rules = [r for r in self.rules if r.watch != watch_clean]
            self.rules.append(rule)
        return rule

    def clear(self) -> int:
        with self._lock:
            n = len(self.rules)
            self.rules.clear()
            return n

    def maybe_promote_rule(
        self,
        rule_text: str,
        constrained_plan_fn: Callable[[list[dict[str, Any]], int], dict[str, Any]],
    ) -> VisualConditionRule | None:
        """Use the VLM itself (zero hardcoded keyword lists) to promote visual rules."""
        msgs = [
            {"role": "system", "content": VISUAL_PROMOTE_SYSTEM_PROMPT},
            {"role": "user", "content": rule_text},
        ]
        res = constrained_plan_fn(msgs, 96)
        promo = extract_json_object(str(res.get("content", "")))
        if (
            isinstance(promo, dict)
            and promo.get("op") == "visual_rule"
            and str(promo.get("watch") or "").strip()
            and isinstance(promo.get("then"), dict)
            and "op" in promo["then"]
        ):
            return self.register(str(promo["watch"]), promo["then"], text=rule_text)
        return None

    def tick(
        self,
        image_b64: str,
        constrained_plan_fn: Callable[[list[dict[str, Any]], int], dict[str, Any]],
        *,
        now: float | None = None,
    ) -> list[tuple[VisualConditionRule, dict[str, Any]]]:
        """Evaluate every active visual rule on one frame and return newly triggered rules."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            snap = list(self.rules)
        fired: list[tuple[VisualConditionRule, dict[str, Any]]] = []
        for rule in snap:
            msgs = [
                {"role": "system", "content": VISUAL_WATCH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                        {
                            "type": "text",
                            "text": (
                                f"Is '{rule.watch}' clearly present in the near foreground right now? "
                                "Answer YES or NO only:"
                            ),
                        },
                    ],
                },
            ]
            ans = constrained_plan_fn(msgs, 6)
            txt = str(ans.get("content", "")).strip().upper()
            is_yes = txt.startswith("YES")
            with self._lock:
                if is_yes:
                    rule.consec_yes += 1
                    rule.consec_no = 0
                    if (
                        not rule.present
                        and rule.consec_yes >= self.confirm_frames
                        and (ts - rule.last_fired) >= self.cooldown_s
                    ):
                        rule.present = True
                        rule.last_fired = ts
                        fired.append((rule, ans))
                else:
                    rule.consec_no += 1
                    rule.consec_yes = 0
                    if rule.present and rule.consec_no >= self.rearm_frames:
                        rule.present = False
        return fired


class DuplexAgentClient:
    """Hardware-agnostic full-duplex client combining /audio/fast_gate, /audio/native_plan, and visual rules."""

    def __init__(
        self,
        base_url: str,
        *,
        mode: str = "native_nolora",
        fast_gate_thresh: float = 0.42,
        system_prompt: str = DEFAULT_PLANNER_SYSTEM_PROMPT,
        post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] = http_post_json,
        on_action: Callable[[dict[str, Any]], None] | None = None,
        on_stop: Callable[[str], None] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mode = mode
        self.fast_gate_thresh = float(fast_gate_thresh)
        self.system_prompt = system_prompt
        self._post = post_fn
        self._on_action = on_action or (lambda p: print(f"[ACTION] {json.dumps(p, ensure_ascii=False)}", flush=True))
        self._on_stop = on_stop or (lambda r: print(f"[EMERGENCY_STOP] reason={r}", flush=True))
        self.watcher = VisualConditionWatcher()
        self.text_rules: list[str] = []
        self.is_busy = False

    def _constrained_plan(self, messages: list[dict[str, Any]], max_tokens: int = 96) -> dict[str, Any]:
        return self._post(
            f"{self.base_url}/v1/constrained_plan",
            {"messages": messages, "max_tokens": max_tokens},
            10.0,
        )

    def probe_barge_in(self, wav_b64: str) -> dict[str, Any]:
        """Call ~10 ms /audio/fast_gate during active execution to trigger instant mid-utterance halt."""
        res = self._post(f"{self.base_url}/audio/fast_gate", {"wav_b64": wav_b64}, 2.0)
        p_fast = float(res.get("p_fast", 0.0))
        if bool(res.get("fast_preempt")) or p_fast >= self.fast_gate_thresh:
            self.is_busy = False
            self._on_stop(f"fast_gate(p={p_fast:.2f},t={res.get('t_fast_ms', 0.0)}ms)")
        return res

    def plan_utterance(self, wav_b64: str, *, images_b64: list[str] | None = None) -> dict[str, Any]:
        """Run single-pass continuous-audio planning via /audio/native_plan and dispatch the JSON plan."""
        rules_block = (
            "\n".join(f"[{i}] {r}" for i, r in enumerate(self.text_rules))
            if self.text_rules
            else "(none)"
        )
        user_prefix = (
            f"[CURRENT_STATE] busy={self.is_busy}\n"
            f"[REMEMBERED_RULES]\n{rules_block}\n\n"
            "Spoken instruction: "
        )
        res = self._post(
            f"{self.base_url}/audio/native_plan",
            {
                "wav_b64": wav_b64,
                "system_prompt": self.system_prompt,
                "user_prefix": user_prefix,
                "images_b64": list(images_b64 or []),
                "mode": self.mode,
                "max_tokens": 120,
            },
            20.0,
        )
        plan = extract_json_object(str(res.get("content", ""))) or {"op": "ignore"}
        self.dispatch_plan(plan)
        return {"plan": plan, "raw": res}

    def dispatch_plan(self, plan: dict[str, Any]) -> None:
        op = str(plan.get("op", "ignore")).lower().strip()
        if op == "ignore":
            return
        if op == "stop":
            self.is_busy = False
            self._on_stop("planner_stop")
            return
        if op == "visual_rule":
            watch = str(plan.get("watch") or "").strip()
            then_op = plan.get("then")
            text = str(plan.get("text") or "").strip()
            if watch and isinstance(then_op, dict) and "op" in then_op:
                rule = self.watcher.register(watch, then_op, text=text)
                if rule.text not in self.text_rules:
                    self.text_rules.append(rule.text)
                print(f"[VISUAL_RULE] Watching for {rule.watch!r} -> {rule.then}", flush=True)
            return
        if op == "rule":
            text = str(plan.get("text") or "").strip()
            if len(text) <= 3:
                return
            promoted = self.watcher.maybe_promote_rule(text, self._constrained_plan)
            if promoted is not None:
                if promoted.text not in self.text_rules:
                    self.text_rules.append(promoted.text)
                print(f"[VISUAL_RULE/PROMOTED] Watching for {promoted.watch!r} -> {promoted.then}", flush=True)
                return
            rep_idx = plan.get("replace_index")
            if isinstance(rep_idx, int) and 0 <= rep_idx < len(self.text_rules):
                self.text_rules[rep_idx] = text
            elif text not in self.text_rules:
                self.text_rules.append(text)
            print(f"[RULE] Saved: {text}", flush=True)
            return
        if op == "clear_rules":
            self.text_rules.clear()
            self.watcher.clear()
            print("[MEMORY] Cleared all rules.", flush=True)
            return
        if op == "memory_qa":
            print(f"[MEMORY] Rules={self.text_rules}", flush=True)
            return
        self._on_action(plan)


def run_mock_demo() -> dict[str, Any]:
    """Zero-GPU, zero-microphone self-test demonstrating barge-in, native_plan, and visual rules."""
    stops: list[str] = []
    actions: list[dict[str, Any]] = []
    visual_frames_seen = {"count": 0}

    def _mock_post(url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        if url.endswith("/audio/fast_gate"):
            return {"p_fast": 0.87, "fast_preempt": True, "t_fast_ms": 9.2, "ctc_raw": "stop", "ms": 10.4}
        if url.endswith("/audio/native_plan"):
            return {
                "content": json.dumps(
                    {
                        "op": "visual_rule",
                        "watch": "red notebook",
                        "then": {"op": "action", "name": "clap", "args": {}},
                        "text": "clap when you see a red notebook",
                    }
                ),
                "mode": payload.get("mode", "native_nolora"),
                "p_fast": 0.01,
                "t_fast_ms": 9.8,
                "n_aud_toks": 7,
                "ctc_raw_debug": "clap when you see a red notebook",
                "ms": 342.0,
            }
        if url.endswith("/v1/constrained_plan"):
            visual_frames_seen["count"] += 1
            # Frames 1-2: YES (triggers on 2nd frame); Frame 3: YES (suppressed by latch); Frames 4-5: NO (re-arm)
            ans = "YES" if visual_frames_seen["count"] <= 3 else "NO"
            return {"content": ans, "regex_constrained": False, "ms": 74.5}
        raise ValueError(f"Unexpected mock URL: {url}")

    client = DuplexAgentClient(
        "http://mock-omnirua",
        post_fn=_mock_post,
        on_action=actions.append,
        on_stop=stops.append,
    )
    seg = AdaptiveVadSegmenter(rms_thresh=0.01)
    loud = struct.pack("<h", 8000) * (seg.bytes_per_frame // 2)
    quiet = b"\x00" * seg.bytes_per_frame

    # 1. Simulate mid-utterance barge-in at 200 ms while busy
    client.is_busy = True
    probe_hits = 0
    for _ in range(4):
        for ev, pcm in seg.feed_frame(loud, is_busy=client.is_busy):
            if ev == "probe":
                probe_hits += 1
                client.probe_barge_in(pcm16_to_wav_b64(pcm))
                seg.mark_mid_stopped()
    # Finish quiet tail -> utterance arrives -> native_plan registers a visual_rule
    utterance_hits = 0
    for _ in range(16):
        for ev, pcm in seg.feed_frame(quiet, is_busy=client.is_busy):
            if ev == "utterance":
                utterance_hits += 1
                client.plan_utterance(pcm16_to_wav_b64(pcm))

    # 2. Simulate 5 camera frames: 2x YES -> fires once; 3rd YES -> debounced; 2x NO -> re-armed
    triggered_total = 0
    for _ in range(5):
        for rule, _ans in client.watcher.tick("AAAA", client._constrained_plan, now=100.0):
            triggered_total += 1
            client.dispatch_plan(rule.then)

    summary = {
        "probe_hits": probe_hits,
        "utterance_hits": utterance_hits,
        "stops": stops,
        "actions": actions,
        "visual_triggers": triggered_total,
        "rearmed": not client.watcher.rules[0].present,
    }
    print(f"[MOCK_SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def run_live_mic_loop(args: argparse.Namespace) -> None:
    """Stream 16 kHz mono PCM from parec/arecord to OmniRUA full-duplex endpoints."""
    client = DuplexAgentClient(
        args.base_url,
        mode=args.mode,
        fast_gate_thresh=args.fast_gate_thresh,
    )
    seg = AdaptiveVadSegmenter(rms_thresh=args.rms_thresh)

    if shutil.which("parec"):
        cmd = [
            "parec",
            "--latency-msec=50",
            "--process-time-msec=25",
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
        ]
    elif shutil.which("arecord"):
        cmd = ["arecord", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw", "-q"]
    else:
        raise RuntimeError("Neither 'parec' nor 'arecord' found in PATH. Use --mock for offline testing.")

    print(f"[MIC] Streaming 16 kHz audio via: {' '.join(cmd)} -> {args.base_url}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    try:
        while True:
            chunk = b""
            while len(chunk) < seg.bytes_per_frame:
                assert proc.stdout is not None
                r, _, _ = select.select([proc.stdout], [], [], 0.25)
                if not r:
                    continue
                part = os.read(proc.stdout.fileno(), seg.bytes_per_frame - len(chunk))
                if not part:
                    return
                chunk += part
            for ev, pcm in seg.feed_frame(chunk, is_busy=client.is_busy):
                wav_b64 = pcm16_to_wav_b64(pcm, sr=seg.sample_rate)
                if ev == "probe":
                    def _probe(w64: str) -> None:
                        res = client.probe_barge_in(w64)
                        if res.get("fast_preempt") or float(res.get("p_fast", 0.0)) >= client.fast_gate_thresh:
                            seg.mark_mid_stopped()
                    threading.Thread(target=_probe, args=(wav_b64,), daemon=True).start()
                elif ev == "utterance":
                    threading.Thread(target=client.plan_utterance, args=(wav_b64,), daemon=True).start()
    except KeyboardInterrupt:
        print("\n[MIC] Stopped.", flush=True)
    finally:
        proc.terminate()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hardware-agnostic OmniRUA live full-duplex streaming client.")
    p.add_argument("--base-url", default="http://127.0.0.1:7065", help="OmniRUA server base URL.")
    p.add_argument(
        "--mode",
        choices=["native_nolora", "native_prefill_lora", "native_full"],
        default="native_nolora",
        help="Continuous-audio planning mode for /audio/native_plan (default: native_nolora).",
    )
    p.add_argument("--rms-thresh", type=float, default=0.015, help="PCM16 RMS threshold for speech onset.")
    p.add_argument("--fast-gate-thresh", type=float, default=0.42, help="p_fast threshold for 200 ms barge-in.")
    p.add_argument("--mock", action="store_true", help="Run zero-GPU, zero-mic offline simulation.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mock:
        run_mock_demo()
        return
    run_live_mic_loop(args)


if __name__ == "__main__":
    main()
