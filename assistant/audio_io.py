from __future__ import annotations

import queue
from typing import Protocol

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
CHUNK_MS = 20
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000
DTYPE = "float32"


class AudioSource(Protocol):
    sample_rate: int
    chunk_samples: int

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def read_chunk(self, timeout: float | None = None) -> np.ndarray | None: ...


class AudioSink(Protocol):
    sample_rate: int

    def play(self, audio: np.ndarray, blocking: bool = False) -> None: ...
    def stop(self) -> None: ...
    def wait(self) -> None: ...


class QueueSource:
    """Base for any source that pushes fixed-size float32 chunks into a queue."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_samples: int = CHUNK_SAMPLES, max_chunks: int = 500):
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_chunks)
        self.dropped_chunks = 0

    def push(self, chunk: np.ndarray) -> None:
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            self.dropped_chunks += 1

    def read_chunk(self, timeout: float | None = None) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


class MicrophoneSource(QueueSource):
    """Captures mono float32 audio from the default (or given) input device."""

    def __init__(self, device: int | str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.device = device
        self.overflows = 0
        self._stream: sd.InputStream | None = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status: sd.CallbackFlags) -> None:
        if status.input_overflow:
            self.overflows += 1
        self.push(indata[:, 0].copy())

    def start(self) -> None:
        if self._stream is not None:
            return
        self.clear()
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.chunk_samples,
            channels=1,
            dtype=DTYPE,
            device=self.device,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None


class SpeakerSink:
    """Plays float32 buffers on the default (or given) output device."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, device: int | str | None = None):
        self.sample_rate = sample_rate
        self.device = device

    def play(self, audio: np.ndarray, blocking: bool = False) -> None:
        sd.play(prepare_for_playback(audio), self.sample_rate, device=self.device, blocking=blocking)

    def stop(self) -> None:
        sd.stop()

    def wait(self) -> None:
        sd.wait()


def record(source: AudioSource, seconds: float) -> np.ndarray:
    """Pulls chunks from any AudioSource until `seconds` of audio are collected."""
    needed = int(seconds * source.sample_rate)
    chunks: list[np.ndarray] = []
    collected = 0
    while collected < needed:
        chunk = source.read_chunk(timeout=1.0)
        if chunk is None:
            raise TimeoutError("Audio source stopped delivering chunks")
        chunks.append(chunk)
        collected += len(chunk)
    return np.concatenate(chunks)[:needed]


def prepare_for_playback(audio: np.ndarray, fade_ms: float = 5.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Clips to [-1, 1] and adds tiny fades so playback never starts or ends with a click."""
    out = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0).copy()
    fade = min(int(sample_rate * fade_ms / 1000), len(out) // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def float_to_pcm16(audio: np.ndarray) -> bytes:
    """Float32 [-1, 1] -> little-endian int16 bytes, the format an ESP32 will send/receive."""
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
