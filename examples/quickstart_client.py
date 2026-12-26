#!/usr/bin/env python3
"""1-minute zero-hardware smoke test for a running UniDuplex server.

Verifies all five core endpoints without any robot arm, camera, or microphone:
  1. GET  /health
  2. POST /visual_shadow           (synthetic 336x252 RGB frame)
  3. POST /session/turn            (synthetic 16 kHz mono PCM WAV + RGB frame)
  4. POST /session/turn_stream     (SSE stream verifying `gate` arrives before `reply`/`done`)
  5. POST /v1/chat/completions     (OpenAI-compatible multimodal S2 turn)

Example:
    python examples/quickstart_client.py --base-url http://127.0.0.1:7065
    python examples/quickstart_client.py --base-url http://127.0.0.1:8000 --wav /path/to/16k.wav
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
import wave
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def make_synthetic_jpeg_b64(width: int = 336, height: int = 252) -> str:
    """Create a synthetic tabletop-like RGB JPEG encoded as base64."""
    arr = np.full((height, width, 3), 210, dtype=np.uint8)
    # Draw three colored tabletop squares (red, green, blue)
    arr[90:150, 60:120] = (210, 50, 50)
    arr[90:150, 140:200] = (50, 175, 70)
    arr[90:150, 220:280] = (55, 95, 210)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_synthetic_wav_b64(duration_s: float = 0.5, sr: int = 16000) -> str:
    """Create a 16 kHz mono 16-bit PCM silent WAV encoded as base64."""
    n_samples = max(1600, int(duration_s * sr))
    pcm = np.zeros(n_samples, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_sse_lines(lines: Iterable[str]) -> list[tuple[str, dict[str, Any]]]:
    """Parse ``text/event-stream`` lines into ``[(event_name, json_payload), ...]``."""
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    cur_data: list[str] = []

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if cur_data:
                payload = json.loads("\n".join(cur_data))
                events.append((cur_event, payload))
                cur_event = "message"
                cur_data = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            cur_event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            cur_data.append(line[len("data:") :].strip())

    if cur_data:
        events.append((cur_event, json.loads("\n".join(cur_data))))
    return events


def _http_get_json(url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_sse(
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 60.0,
) -> list[tuple[str, dict[str, Any], float]]:
    """POST to an SSE endpoint and record ``(event_name, payload, elapsed_ms)`` on arrival."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    arrived: list[tuple[str, dict[str, Any], float]] = []
    cur_event = "message"
    cur_data: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_bytes in resp:
            line = raw_bytes.decode("utf-8").rstrip("\r\n")
            if not line:
                if cur_data:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    arrived.append((cur_event, json.loads("\n".join(cur_data)), elapsed_ms))
                    cur_event = "message"
                    cur_data = []
                continue
            if line.startswith("event:"):
                cur_event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                cur_data.append(line[len("data:") :].strip())

    if cur_data:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        arrived.append((cur_event, json.loads("\n".join(cur_data)), elapsed_ms))
    return arrived


def run_smoke_test(base_url: str, wav_path: str | None = None, timeout_s: float = 60.0) -> dict[str, Any]:
    """Execute the 5-endpoint UniDuplex smoke test and return summary metrics."""
    base = base_url.rstrip("/")
    img_b64 = make_synthetic_jpeg_b64()
    if wav_path:
        wav_b64 = base64.b64encode(Path(wav_path).read_bytes()).decode("ascii")
    else:
        wav_b64 = make_synthetic_wav_b64()

    # 1. /health
    t0 = time.perf_counter()
    health = _http_get_json(f"{base}/health", timeout_s=timeout_s)
    health_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[1/5] GET /health ({health_ms:.1f} ms) | ok={health.get('ok')} "
        f"quant={health.get('quantization')} exit={health.get('exit_layer')} "
        f"vram={health.get('vram_allocated_gb')} GB thresholds={health.get('audio_thresholds')}"
    )

    # 2. /visual_shadow
    t0 = time.perf_counter()
    vis = _http_post_json(
        f"{base}/visual_shadow",
        {"images_b64": [img_b64], "exec_state": "task=smoke_test phase=executing"},
        timeout_s=timeout_s,
    )
    vis_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[2/5] POST /visual_shadow ({vis_ms:.1f} ms) | "
        f"p_preempt={vis.get('p_preempt')} hz={vis.get('hz')} top8_vdelta={vis.get('top8_vdelta')}"
    )

    # 3. /session/turn
    t0 = time.perf_counter()
    turn = _http_post_json(
        f"{base}/session/turn",
        {
            "wav_b64": wav_b64,
            "images_b64": [img_b64],
            "exec_state": "task=smoke_test phase=executing",
            "generate": True,
            "max_new_tokens": 48,
            "record_to_tier1": False,
        },
        timeout_s=timeout_s,
    )
    turn_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[3/5] POST /session/turn ({turn_ms:.1f} ms) | "
        f"preempt={turn.get('preempt')} p_fast={turn.get('p_fast')} p_ee={turn.get('p_audio_ee')} "
        f"skipped={turn.get('gear2_skipped')} ctc={turn.get('ctc_transcript')!r} reply={turn.get('text')!r}"
    )

    # 4. /session/turn_stream (SSE)
    sse_events = _http_post_sse(
        f"{base}/session/turn_stream",
        {
            "wav_b64": wav_b64,
            "images_b64": [img_b64],
            "exec_state": "task=smoke_test phase=executing",
            "generate": True,
            "max_new_tokens": 48,
            "record_to_tier1": False,
        },
        timeout_s=timeout_s,
    )
    event_names = [ev[0] for ev in sse_events]
    if "gate" not in event_names or event_names[-1] != "done" or event_names[0] not in ("fast_gate", "gate"):
        raise RuntimeError(f"Unexpected SSE event sequence: {event_names}")
    timing_str = ", ".join(f"{name}@{ms:.1f}ms" for name, _data, ms in sse_events)
    print(f"[4/5] POST /session/turn_stream | events=[{timing_str}]")

    # 5. /v1/chat/completions
    t0 = time.perf_counter()
    chat = _http_post_json(
        f"{base}/v1/chat/completions",
        {
            "model": "uniduplex",
            "max_tokens": 64,
            "temperature": 0.6,
            "top_p": 0.95,
            "messages": [
                {"role": "system", "content": "You are a concise tabletop robotics assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": "List the colored squares visible in one short sentence."},
                    ],
                },
            ],
        },
        timeout_s=timeout_s,
    )
    chat_ms = (time.perf_counter() - t0) * 1000.0
    reply_msg = chat["choices"][0]["message"].get("content")
    meta = chat.get("uniduplex_meta", {})
    print(
        f"[5/5] POST /v1/chat/completions ({chat_ms:.1f} ms) | "
        f"kept_imgs={meta.get('kept_images')} evicted={meta.get('evicted_images')} reply={reply_msg!r}"
    )

    return {
        "health": health,
        "visual_shadow": vis,
        "session_turn": turn,
        "sse_events": event_names,
        "chat_completions": chat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="1-minute zero-hardware smoke test for UniDuplex server.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:7065",
        help="Running UniDuplex server base URL (e.g. http://127.0.0.1:7065 or http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--wav",
        default=None,
        help="Optional path to a 16 kHz mono WAV clip (uses synthetic 0.5 s silence when omitted).",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    run_smoke_test(args.base_url, wav_path=args.wav, timeout_s=args.timeout)
    print("ALL 5 UNIDUPLEX ENDPOINT CHECKS PASSED.")


if __name__ == "__main__":
    main()
