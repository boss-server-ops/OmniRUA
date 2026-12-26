#!/usr/bin/env python3
"""Optional 16 kHz USB/wireless microphone VAD feeders for UniDuplex real-time audio turns.

Provides two lightweight, zero-ML-VAD capture backends sharing an identical
``queue.Queue[str]`` base64 16 kHz mono PCM16 WAV interface:
  1. :class:`AlsaMicVADFeeder`: Zero-Python-dependency Linux ALSA capture via ``arecord``
     at native 48 kHz stereo -> pure-NumPy stereo-to-mono + 3x box-average anti-aliasing
     downsample to 16 kHz mono, plus 0.6 s startup ambient noise-floor calibration.
     Solves ROS Jazzy isolated Python (``python3 -I``, missing ``sounddevice``/PortAudio)
     and headless SSH PipeWire ``SUSPENDED`` 0-byte capture issues.
  2. :class:`MicVADFeeder`: Cross-platform RMS-VAD capture using optional ``sounddevice``
     (``pip install sounddevice``) or direct CPU ``feed_chunk(pcm_float32)`` injection.

Default ``silence_tail_s=0.45`` s prevents natural 10+ char Mandarin sentences from
splitting at mid-sentence breathing pauses (use ``0.25-0.30`` s for crisp short commands).

Examples:
    python examples/mic_vad_feeder.py --list-mics
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import math
import queue
import re
import shutil
import subprocess
import sys
import threading
import wave
from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_SILENCE_TAIL_S = 0.45
DEFAULT_CALIBRATE_S = 0.60

_ARECORD_CARD_RE = re.compile(
    r"card\s+(\d+):\s+([^\[]+?)\s*\[([^\]]+)\],\s*device\s+(\d+):\s+([^\[]+?)\s*\[([^\]]+)\]",
    re.IGNORECASE,
)
_USB_MIC_PRIORITY_KEYWORDS = (
    ("dji", 100),
    ("wireless", 90),
    ("lavalier", 85),
    ("usb", 80),
    ("mic", 60),
    ("headset", 50),
    ("webcam", 40),
)
_DEPRIORITIZED_MIC_KEYWORDS = ("hdmi", "hda intel", "alc", "built-in", "pch")


def encode_pcm16_wav_b64(pcm_float32: np.ndarray, sample_rate: int = 16000) -> str:
    """Encode 1D float32 audio in ``[-1.0, 1.0]`` into a base64 16-bit mono WAV."""
    arr = np.asarray(pcm_float32, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def downsample_48k_stereo_to_16k_mono(
    pcm: bytes | bytearray | np.ndarray,
    *,
    capture_rate: int = 48000,
    capture_channels: int = 2,
    target_rate: int = 16000,
) -> np.ndarray:
    """Convert raw 48 kHz stereo S16_LE PCM to 16 kHz mono float32 via 3x box-average anti-aliasing.

    Avoids ALSA ``plughw`` linear 16 kHz resampling aliasing artifacts that degrade Mandarin CTC.
    """
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(pcm, dtype="<i2")
        samples = raw.astype(np.float32) / 32768.0
    else:
        arr = np.asarray(pcm)
        if np.issubdtype(arr.dtype, np.integer):
            samples = arr.astype(np.float32) / 32768.0
        else:
            samples = arr.astype(np.float32)

    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)

    ch = max(1, int(capture_channels))
    if samples.ndim == 2:
        mono = samples.mean(axis=1, dtype=np.float32)
    elif ch > 1:
        usable = (samples.size // ch) * ch
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        mono = samples[:usable].reshape(-1, ch).mean(axis=1, dtype=np.float32)
    else:
        mono = samples.reshape(-1)

    src_sr = max(1, int(capture_rate))
    dst_sr = max(1, int(target_rate))
    if src_sr == dst_sr:
        return mono.astype(np.float32, copy=False)

    if src_sr % dst_sr == 0:
        factor = src_sr // dst_sr
        usable = (mono.shape[0] // factor) * factor
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        return mono[:usable].reshape(-1, factor).mean(axis=1, dtype=np.float32)

    # Fallback linear interpolation for non-integer ratios
    n_out = max(1, int(round(mono.shape[0] * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, num=mono.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n_out, dtype=np.float64)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def calibrate_rms_threshold(chunk_rms_values: Sequence[float]) -> float:
    """Compute adaptive speech-onset RMS threshold from startup ambient noise chunks.

    Formula verified on real robot stations (PiPER + DJI wireless mic):
      ``ambient = median(chunk_rms_values)``
      ``rms_threshold = max(0.030, min(0.09, ambient * 3.5 + 0.010))``
    """
    if not chunk_rms_values:
        return 0.030
    ambient_rms = float(np.median(np.asarray(chunk_rms_values, dtype=np.float64)))
    return float(max(0.030, min(0.09, ambient_rms * 3.5 + 0.010)))


def list_alsa_capture_devices(arecord_output: str | None = None) -> list[dict[str, Any]]:
    """Parse ``arecord -l`` output into structured ALSA ``plughw:X,Y`` capture devices."""
    text = arecord_output
    if text is None:
        if shutil.which("arecord") is None:
            return []
        proc = subprocess.run(
            ["arecord", "-l"],
            capture_output=True,
            text=True,
            check=False,
        )
        text = proc.stdout or ""

    devices: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _ARECORD_CARD_RE.search(line)
        if m is None:
            continue
        card_idx = int(m.group(1))
        card_id = m.group(2).strip()
        card_name = m.group(3).strip()
        dev_idx = int(m.group(4))
        dev_id = m.group(5).strip()
        dev_name = m.group(6).strip()
        devices.append(
            {
                "card": card_idx,
                "device": dev_idx,
                "plughw": f"plughw:{card_idx},{dev_idx}",
                "card_id": card_id,
                "card_name": card_name,
                "device_id": dev_id,
                "device_name": dev_name,
                "description": f"{card_name} / {dev_name}",
            }
        )
    return devices


def detect_alsa_usb_mic(arecord_output: str | None = None) -> str | None:
    """Auto-detect USB / Wireless / DJI microphone ``plughw:X,Y`` from ``arecord -l``."""
    devices = list_alsa_capture_devices(arecord_output=arecord_output)
    if not devices:
        return None

    def _score(dev: dict[str, Any]) -> tuple[int, int]:
        blob = f"{dev['card_id']} {dev['card_name']} {dev['device_id']} {dev['device_name']}".lower()
        score = 0
        for kw, weight in _USB_MIC_PRIORITY_KEYWORDS:
            if kw in blob:
                score += weight
        for bad in _DEPRIORITIZED_MIC_KEYWORDS:
            if bad in blob:
                score -= 50
        # Break ties in favor of lower card/device index
        return (score, -(dev["card"] * 100 + dev["device"]))

    best = max(devices, key=_score)
    return str(best["plughw"])


def list_input_devices() -> list[dict[str, Any]]:
    """List available audio input devices via optional ``sounddevice``."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ImportError(
            "Listing sounddevice microphones requires `sounddevice`. "
            "Install it with: pip install sounddevice (or use --mic-backend alsa on Linux)."
        ) from exc

    devices = sd.query_devices()
    out: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in > 0:
            out.append(
                {
                    "index": idx,
                    "name": str(dev.get("name", f"device_{idx}")),
                    "channels": max_in,
                    "default_samplerate": float(dev.get("default_samplerate", 16000.0)),
                }
            )
    return out


def format_input_devices(devices: list[dict[str, Any]]) -> str:
    """Format :func:`list_input_devices` results into a readable console table."""
    if not devices:
        return "No sounddevice audio input devices found."
    lines = ["sounddevice audio input devices:"]
    for d in devices:
        lines.append(
            f"  [{d['index']:2d}] {d['name']} "
            f"(in_ch={d['channels']}, default_sr={int(round(d['default_samplerate']))} Hz)"
        )
    return "\n".join(lines)


def format_alsa_devices(devices: list[dict[str, Any]]) -> str:
    """Format :func:`list_alsa_capture_devices` results into a readable console table."""
    if not devices:
        return "No ALSA capture devices found (arecord -l)."
    lines = ["ALSA capture devices (arecord -l):"]
    for d in devices:
        lines.append(f"  {d['plughw']:12s} {d['description']}")
    return "\n".join(lines)


class MicVADFeeder:
    """RMS energy-gated 16 kHz microphone feeder with pre-roll & silence hangover tail.

    Parameters:
        audio_queue: Thread-safe ``queue.Queue[str]`` receiving base64 WAV clips.
        sample_rate: Audio sampling rate in Hz (default ``16000``).
        block_ms: Capture block duration in milliseconds (default ``100``).
        rms_threshold: Speech onset/activity RMS energy threshold in ``[0, 1]``.
        pre_roll_s: Pre-onset ring-buffer duration preserved before speech trigger.
        silence_tail_s: Hangover silence duration ending an utterance clip (default ``0.45`` s
            for natural 10+ char Mandarin sentences; use ``0.25-0.30`` s for short commands).
        min_clip_s: Minimum utterance length (shorter transient clicks are discarded).
        max_clip_s: Maximum utterance length before forced clip emission.
        device: Optional ``sounddevice`` input device index or name.
    """

    def __init__(
        self,
        audio_queue: queue.Queue[str],
        *,
        sample_rate: int = 16000,
        block_ms: int = 100,
        rms_threshold: float = 0.015,
        pre_roll_s: float = 0.25,
        silence_tail_s: float = DEFAULT_SILENCE_TAIL_S,
        min_clip_s: float = 0.4,
        max_clip_s: float = 5.0,
        device: int | str | None = None,
    ) -> None:
        self.audio_queue = audio_queue
        self.sample_rate = int(sample_rate)
        self.block_ms = max(10, int(block_ms))
        self.block_samples = max(1, int(round(self.sample_rate * self.block_ms / 1000.0)))
        self.rms_threshold = float(rms_threshold)
        self.pre_roll_s = max(0.0, float(pre_roll_s))
        self.silence_tail_s = max(0.0, float(silence_tail_s))
        self.min_clip_s = max(0.05, float(min_clip_s))
        self.max_clip_s = max(self.min_clip_s, float(max_clip_s))
        self.device = device

        self._min_samples = int(round(self.min_clip_s * self.sample_rate))
        self._max_samples = int(round(self.max_clip_s * self.sample_rate))
        self._tail_samples = int(round(self.silence_tail_s * self.sample_rate))
        pre_roll_blocks = max(1, math.ceil(self.pre_roll_s / (self.block_ms / 1000.0))) if self.pre_roll_s > 0 else 0

        self._pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, pre_roll_blocks))
        self._keep_pre_roll = pre_roll_blocks > 0
        self._recording = False
        self._active_chunks: list[np.ndarray] = []
        self._active_samples = 0
        self._silence_samples = 0
        self._stream: Any | None = None

    @property
    def is_speaking(self) -> bool:
        """Return True while VAD is actively capturing an utterance."""
        return bool(self._recording)

    def reset(self) -> None:
        """Reset internal ring buffer and VAD utterance state."""
        self._pre_roll.clear()
        self._recording = False
        self._active_chunks.clear()
        self._active_samples = 0
        self._silence_samples = 0

    def _enqueue_wav(self, wav_b64: str) -> None:
        try:
            self.audio_queue.put_nowait(wav_b64)
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.audio_queue.put_nowait(wav_b64)
            except queue.Full:
                pass

    def _finalize_clip(self, *, truncate_to_max: bool = False) -> str | None:
        if not self._active_chunks:
            self.reset()
            return None
        audio = np.concatenate(self._active_chunks, axis=0)
        if truncate_to_max and audio.shape[0] > self._max_samples:
            audio = audio[: self._max_samples]
        self.reset()
        if audio.shape[0] < self._min_samples:
            return None
        wav_b64 = encode_pcm16_wav_b64(audio, sample_rate=self.sample_rate)
        self._enqueue_wav(wav_b64)
        return wav_b64

    def feed_chunk(self, pcm_float32: np.ndarray) -> str | None:
        """Feed one float32 PCM audio block; returns emitted base64 WAV when an utterance ends."""
        chunk = np.asarray(pcm_float32, dtype=np.float32)
        if chunk.ndim > 1:
            chunk = chunk.mean(axis=-1)
        if chunk.size == 0:
            return None

        rms = float(np.sqrt(np.mean(np.square(chunk))))
        is_speech = rms >= self.rms_threshold

        if not self._recording:
            if is_speech:
                self._recording = True
                self._active_chunks = list(self._pre_roll) if self._keep_pre_roll else []
                self._active_chunks.append(chunk.copy())
                self._active_samples = sum(c.shape[0] for c in self._active_chunks)
                self._silence_samples = 0
                if self._active_samples >= self._max_samples:
                    return self._finalize_clip(truncate_to_max=True)
            elif self._keep_pre_roll:
                self._pre_roll.append(chunk.copy())
            return None

        self._active_chunks.append(chunk.copy())
        self._active_samples += chunk.shape[0]
        if is_speech:
            self._silence_samples = 0
        else:
            self._silence_samples += chunk.shape[0]

        if self._active_samples >= self._max_samples:
            return self._finalize_clip(truncate_to_max=True)
        if self._silence_samples >= self._tail_samples:
            return self._finalize_clip(truncate_to_max=False)
        return None

    def flush(self) -> str | None:
        """Emit any in-progress utterance meeting ``min_clip_s`` and reset state."""
        if not self._recording:
            return None
        return self._finalize_clip(truncate_to_max=True)

    def start(self) -> None:
        """Start background USB microphone capture via optional ``sounddevice``."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise ImportError(
                "Live USB microphone capture requires `sounddevice`. "
                "Install it with: pip install sounddevice (or use --mic-backend alsa on Linux)."
            ) from exc

        if self._stream is not None:
            return

        def _callback(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            if frames > 0:
                self.feed_chunk(indata[:, 0] if indata.ndim > 1 else indata)

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_samples,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop live microphone capture cleanly."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def __enter__(self) -> MicVADFeeder:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


class AlsaMicVADFeeder:
    """Zero-dep Linux ALSA ``arecord`` 48 kHz stereo -> 16 kHz mono anti-aliased VAD feeder.

    Captures raw S16_LE PCM via ``arecord -D <device> -f S16_LE -r 48000 -c 2 -t raw``,
    downsamples with pure-NumPy 3x box-averaging, performs 0.6 s ambient noise-floor
    calibration (when ``rms_threshold is None``), and pushes base64 16 kHz mono WAV
    utterances into ``audio_queue`` (100% compatible with :class:`MicVADFeeder`).
    """

    def __init__(
        self,
        audio_queue: queue.Queue[str],
        *,
        device: str | None = None,
        capture_rate: int = 48000,
        capture_channels: int = 2,
        target_rate: int = 16000,
        block_ms: int = 100,
        rms_threshold: float | None = None,
        calibrate_s: float = DEFAULT_CALIBRATE_S,
        pre_roll_s: float = 0.25,
        silence_tail_s: float = DEFAULT_SILENCE_TAIL_S,
        min_clip_s: float = 0.4,
        max_clip_s: float = 5.0,
    ) -> None:
        self.audio_queue = audio_queue
        self.device = device
        self.capture_rate = int(capture_rate)
        self.capture_channels = max(1, int(capture_channels))
        self.target_rate = int(target_rate)
        self.block_ms = max(10, int(block_ms))
        self.calibrate_s = max(0.0, float(calibrate_s))
        self._auto_calibrate = rms_threshold is None and self.calibrate_s > 0.0
        self._calibrate_samples_target = int(round(self.calibrate_s * self.target_rate))
        self._calibrate_samples_seen = 0
        self._calibrate_rms_values: list[float] = []
        self.calibrated: bool = not self._auto_calibrate

        self._vad = MicVADFeeder(
            audio_queue,
            sample_rate=self.target_rate,
            block_ms=self.block_ms,
            rms_threshold=(0.035 if rms_threshold is None else float(rms_threshold)),
            pre_roll_s=pre_roll_s,
            silence_tail_s=silence_tail_s,
            min_clip_s=min_clip_s,
            max_clip_s=max_clip_s,
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def rms_threshold(self) -> float:
        return self._vad.rms_threshold

    @property
    def is_speaking(self) -> bool:
        return self._vad.is_speaking

    def feed_raw_chunk(self, pcm: bytes | bytearray | np.ndarray) -> str | None:
        """Downsample one raw capture chunk (e.g. 48 kHz stereo S16_LE) and advance VAD/calibration."""
        mono_16k = downsample_48k_stereo_to_16k_mono(
            pcm,
            capture_rate=self.capture_rate,
            capture_channels=self.capture_channels,
            target_rate=self.target_rate,
        )
        if mono_16k.size == 0:
            return None

        if not self.calibrated:
            rms = float(np.sqrt(np.mean(np.square(mono_16k))))
            self._calibrate_rms_values.append(rms)
            self._calibrate_samples_seen += mono_16k.shape[0]
            if self._calibrate_samples_seen >= self._calibrate_samples_target:
                self._vad.rms_threshold = calibrate_rms_threshold(self._calibrate_rms_values)
                self.calibrated = True
            return None

        return self._vad.feed_chunk(mono_16k)

    def flush(self) -> str | None:
        return self._vad.flush()

    def _resolve_device(self) -> str:
        if self.device:
            return str(self.device)
        detected = detect_alsa_usb_mic()
        return detected or "default"

    def start(self) -> None:
        """Launch ``arecord`` subprocess and background reader thread."""
        if shutil.which("arecord") is None:
            raise RuntimeError(
                "ALSA `arecord` binary not found in PATH. Install `alsa-utils` "
                "(e.g. `sudo apt-get install alsa-utils`) or use --mic-backend sounddevice."
            )
        if self._proc is not None:
            return

        dev = self._resolve_device()
        cmd = [
            "arecord",
            "-D",
            dev,
            "-f",
            "S16_LE",
            "-r",
            str(self.capture_rate),
            "-c",
            str(self.capture_channels),
            "-t",
            "raw",
            "-q",
        ]
        self._stop_event.clear()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        frames_per_block = max(1, int(round(self.capture_rate * self.block_ms / 1000.0)))
        bytes_per_block = frames_per_block * self.capture_channels * 2

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            while not self._stop_event.is_set():
                buf = self._proc.stdout.read(bytes_per_block)
                if not buf:
                    break
                self.feed_raw_chunk(buf)

        self._thread = threading.Thread(target=_reader, name="uniduplex-alsa-vad", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Terminate ``arecord`` cleanly and join the reader thread."""
        self._stop_event.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def __enter__(self) -> AlsaMicVADFeeder:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def create_mic_feeder(
    audio_queue: queue.Queue[str],
    *,
    backend: str = "auto",
    device: int | str | None = None,
    rms_threshold: float | None = None,
    pre_roll_s: float = 0.25,
    silence_tail_s: float = DEFAULT_SILENCE_TAIL_S,
    min_clip_s: float = 0.4,
    max_clip_s: float = 5.0,
) -> MicVADFeeder | AlsaMicVADFeeder:
    """Instantiate either :class:`AlsaMicVADFeeder` or :class:`MicVADFeeder` cleanly."""
    mode = backend.strip().lower()
    if mode not in ("auto", "alsa", "sounddevice"):
        raise ValueError(f"Unsupported mic backend: {backend!r} (expected auto|alsa|sounddevice)")

    if mode == "auto":
        use_alsa = sys.platform.startswith("linux") and shutil.which("arecord") is not None
        if use_alsa and detect_alsa_usb_mic() is not None:
            mode = "alsa"
        else:
            mode = "sounddevice"

    if mode == "alsa":
        return AlsaMicVADFeeder(
            audio_queue,
            device=(str(device) if device is not None else None),
            rms_threshold=rms_threshold,
            pre_roll_s=pre_roll_s,
            silence_tail_s=silence_tail_s,
            min_clip_s=min_clip_s,
            max_clip_s=max_clip_s,
        )

    sd_dev: int | str | None = device
    if isinstance(sd_dev, str) and sd_dev.isdigit():
        sd_dev = int(sd_dev)
    return MicVADFeeder(
        audio_queue,
        device=sd_dev,
        rms_threshold=(0.015 if rms_threshold is None else float(rms_threshold)),
        pre_roll_s=pre_roll_s,
        silence_tail_s=silence_tail_s,
        min_clip_s=min_clip_s,
        max_clip_s=max_clip_s,
    )


def print_available_mics() -> None:
    """Print available ALSA and/or sounddevice capture microphones cleanly."""
    printed_any = False
    alsa_devs = list_alsa_capture_devices()
    if alsa_devs:
        print(format_alsa_devices(alsa_devs))
        best = detect_alsa_usb_mic()
        if best:
            print(f"  Auto-detected preferred ALSA mic: {best}")
        printed_any = True

    try:
        sd_devs = list_input_devices()
        print(format_input_devices(sd_devs))
        printed_any = True
    except ImportError as exc:
        if not printed_any:
            print(str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description="16 kHz USB/wireless microphone RMS-VAD utility for UniDuplex.")
    parser.add_argument(
        "--list-mics",
        action="store_true",
        help="List available ALSA (arecord -l) and sounddevice microphone indices and exit.",
    )
    args = parser.parse_args()
    if args.list_mics:
        print_available_mics()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
