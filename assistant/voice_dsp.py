from __future__ import annotations

import asyncio
import hashlib
import io
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from .audio_io import SAMPLE_RATE

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
INTERRUPTION_TEXT = "Na-na-naaa! Hold your tongue, my dear!"


@dataclass(frozen=True)
class Voice:
    name: str = "en-US-GuyNeural"
    rate: str = "+8%"
    pitch: str = "+4Hz"


@dataclass(frozen=True)
class RadioSettings:
    low_hz: float = 350.0
    high_hz: float = 3200.0
    filter_order: int = 4
    drive: float = 3.0
    tube_bias: float = 0.15
    tremolo_hz: float = 4.5
    tremolo_depth: float = 0.12
    hiss_level: float = 0.015
    crackles_per_second: float = 8.0
    crackle_level: float = 0.3
    tuning_sweep: bool = True
    sweep_seconds: float = 0.7
    output_peak: float = 0.9
    seed: int = 1920


ALASTOR_VOICE = Voice()
AM_RADIO = RadioSettings()


async def synthesize_async(text: str, voice: Voice = ALASTOR_VOICE, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    communicate = edge_tts.Communicate(text, voice.name, rate=voice.rate, pitch=voice.pitch)
    mp3 = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3.extend(chunk["data"])
    audio, source_rate = sf.read(io.BytesIO(bytes(mp3)), dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), source_rate, sample_rate)


def synthesize(text: str, voice: Voice = ALASTOR_VOICE, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    return asyncio.run(synthesize_async(text, voice, sample_rate))


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32)
    g = gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // g, source_rate // g).astype(np.float32)


def normalize(audio: np.ndarray, peak: float = 1.0) -> np.ndarray:
    loudest = np.max(np.abs(audio)) if audio.size else 0.0
    return audio if loudest < 1e-9 else audio * (peak / loudest)


@lru_cache(maxsize=16)
def _bandpass_sos(low_hz: float, high_hz: float, order: int, sample_rate: int) -> np.ndarray:
    return butter(order, [low_hz, high_hz], btype="bandpass", fs=sample_rate, output="sos")


def bandpass(audio: np.ndarray, sample_rate: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    return sosfilt(_bandpass_sos(low_hz, high_hz, order, sample_rate), audio)


def tube_saturate(audio: np.ndarray, drive: float, bias: float = 0.0) -> np.ndarray:
    """Soft clipping like an overdriven vacuum tube; bias makes it asymmetric (even harmonics)."""
    shaped = np.tanh(drive * (audio + bias)) - np.tanh(drive * bias)
    return shaped / np.tanh(drive)


def tremolo(audio: np.ndarray, sample_rate: int, rate_hz: float, depth: float) -> np.ndarray:
    t = np.arange(len(audio)) / sample_rate
    gain = 1.0 - depth * 0.5 * (1.0 + np.sin(2 * np.pi * rate_hz * t))
    return audio * gain


def radio_static(n: int, sample_rate: int, hiss_level: float, crackles_per_second: float,
                 crackle_level: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(n) * hiss_level
    count = rng.poisson(crackles_per_second * n / sample_rate)
    positions = rng.integers(0, n, size=count)
    noise[positions] += rng.uniform(-1.0, 1.0, size=count) * crackle_level
    return noise


def tuning_sweep(sample_rate: int, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """A heterodyne whistle gliding down in pitch, buried in gated noise, like turning a dial."""
    n = int(sample_rate * seconds)
    t = np.linspace(0.0, 1.0, n)
    freq = 2800.0 * (450.0 / 2800.0) ** t
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate
    whistle = 0.35 * np.sin(phase)
    flutter = np.repeat(rng.uniform(0.2, 1.0, size=n // 160 + 1), 160)[:n]
    scratch = 0.6 * rng.standard_normal(n) * flutter
    envelope = np.sin(np.pi * np.clip(t * 1.2, 0.0, 1.0)) ** 0.5
    return (whistle + scratch) * envelope


def apply_radio(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, settings: RadioSettings = AM_RADIO) -> np.ndarray:
    rng = np.random.default_rng(settings.seed)
    band = (sample_rate, settings.low_hz, settings.high_hz, settings.filter_order)

    signal = normalize(np.asarray(audio, dtype=np.float64))
    if settings.tuning_sweep:
        signal = np.concatenate([tuning_sweep(sample_rate, settings.sweep_seconds, rng), signal])

    signal = normalize(bandpass(signal, *band))
    signal = tube_saturate(signal, settings.drive, settings.tube_bias)
    signal = tremolo(signal, sample_rate, settings.tremolo_hz, settings.tremolo_depth)
    signal += radio_static(len(signal), sample_rate, settings.hiss_level,
                           settings.crackles_per_second, settings.crackle_level, rng)
    signal = bandpass(signal, *band)
    return normalize(signal, settings.output_peak).astype(np.float32)


def render_radio_line(text: str, voice: Voice = ALASTOR_VOICE, settings: RadioSettings = AM_RADIO) -> np.ndarray:
    return apply_radio(synthesize(text, voice), SAMPLE_RATE, settings)


def cache_path(text: str, voice: Voice, settings: RadioSettings, cache_dir: Path = CACHE_DIR) -> Path:
    key = hashlib.sha1(repr((text, voice, settings, SAMPLE_RATE)).encode()).hexdigest()[:12]
    return cache_dir / f"radio_{key}.wav"


def load_or_render(text: str, voice: Voice = ALASTOR_VOICE, settings: RadioSettings = AM_RADIO,
                   cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """Returns the radio-processed line, synthesizing it only if it is not already on disk."""
    path = cache_path(text, voice, settings, cache_dir)
    if path.exists():
        audio, _ = sf.read(path, dtype="float32")
        return audio
    audio = render_radio_line(text, voice, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
    return audio


def load_interruption_clip() -> np.ndarray:
    return load_or_render(INTERRUPTION_TEXT)
