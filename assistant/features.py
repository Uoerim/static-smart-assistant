from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from .audio_io import SAMPLE_RATE

N_MFCC = 13
N_MELS = 40
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
FEATURE_DIM = 3 * N_MFCC
WINDOW_SECONDS = 1.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
FRAMES_PER_WINDOW = 1 + WINDOW_SAMPLES // HOP_LENGTH
DITHER = 3e-5

PITCH_FMIN = 65.0
PITCH_FMAX = 450.0
PITCH_FRAME_LENGTH = 1024
PITCH_HOP_LENGTH = 2 * HOP_LENGTH
PITCH_RESOLUTION = 0.25
PHRASE_PEAK = 0.5
TRIM_TOP_DB = 35
MIN_PHRASE_SAMPLES = int(0.3 * SAMPLE_RATE)
MAX_PHRASE_SAMPLES = int(6.0 * SAMPLE_RATE)
ENERGY_FLOOR_DB = -60.0
TONE_EXTRA = ("energy_db", "d_energy", "log_centroid", "d_centroid", "pitch_st", "d_pitch", "voicing")
TONE_FEATURE_DIM = FEATURE_DIM + len(TONE_EXTRA)
TONE_COLUMNS = {name: FEATURE_DIM + i for i, name in enumerate(TONE_EXTRA)}


def fix_length(audio: np.ndarray, samples: int = WINDOW_SAMPLES) -> np.ndarray:
    return librosa.util.fix_length(np.asarray(audio, dtype=np.float32), size=samples)


def mfcc(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """(samples,) float32 audio -> (frames, 39) MFCC + delta + delta-delta, 25 ms windows every 10 ms."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio + DITHER * np.random.default_rng(0).standard_normal(len(audio)).astype(np.float32)
    coeffs = librosa.feature.mfcc(
        y=audio, sr=sample_rate, n_mfcc=N_MFCC, n_fft=N_FFT,
        win_length=WIN_LENGTH, hop_length=HOP_LENGTH, n_mels=N_MELS, fmin=20, fmax=sample_rate / 2,
    )
    delta = librosa.feature.delta(coeffs, order=1, mode="nearest")
    delta2 = librosa.feature.delta(coeffs, order=2, mode="nearest")
    return np.vstack([coeffs, delta, delta2]).T.astype(np.float32)


def window_features(audio: np.ndarray) -> np.ndarray:
    """Pads/trims to exactly one window, so every sequence has FRAMES_PER_WINDOW frames."""
    return mfcc(fix_length(audio))


def sliding_windows(audio: np.ndarray, hop_seconds: float = 0.5) -> list[tuple[float, np.ndarray]]:
    hop = int(SAMPLE_RATE * hop_seconds)
    starts = range(0, max(len(audio) - WINDOW_SAMPLES, 0) + 1, hop)
    return [(start / SAMPLE_RATE, audio[start:start + WINDOW_SAMPLES]) for start in starts]


def prepare_phrase(audio: np.ndarray) -> np.ndarray:
    """Peak-normalizes (so mic gain stops mattering), trims silence at both ends and bounds the length."""
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-4:
        return np.zeros(MIN_PHRASE_SAMPLES, dtype=np.float32)
    audio = audio * (PHRASE_PEAK / peak)
    trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB, frame_length=N_FFT, hop_length=HOP_LENGTH)
    trimmed = trimmed[:MAX_PHRASE_SAMPLES]
    missing = MIN_PHRASE_SAMPLES - len(trimmed)
    if missing > 0:
        trimmed = np.pad(trimmed, (missing // 2, missing - missing // 2))
    return trimmed.astype(np.float32)


def pitch_track(audio: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """pYIN f0 every 20 ms, as semitones relative to the phrase's median voiced pitch, resampled to 10 ms frames.

    Unvoiced frames get 0 semitones; the second array is pYIN's Viterbi voiced/unvoiced decision (1 = voiced).
    """
    f0, voiced, _ = librosa.pyin(
        audio, fmin=PITCH_FMIN, fmax=PITCH_FMAX, sr=SAMPLE_RATE, frame_length=PITCH_FRAME_LENGTH,
        hop_length=PITCH_HOP_LENGTH, resolution=PITCH_RESOLUTION,
    )
    semitones = np.zeros(len(f0))
    if voiced.any():
        semitones[voiced] = 12 * np.log2(f0[voiced] / np.median(f0[voiced]))
    pitch_times = np.arange(len(f0)) * PITCH_HOP_LENGTH
    frame_times = np.arange(frames) * HOP_LENGTH
    return np.interp(frame_times, pitch_times, semitones), np.interp(frame_times, pitch_times, voiced.astype(float))


def tone_features(audio: np.ndarray) -> np.ndarray:
    """Phrase audio -> (frames, 46): MFCC+delta+delta-delta, then energy, spectral centroid and relative pitch
    (each with its delta) and voicing probability, all on the same 10 ms frame grid."""
    audio = prepare_phrase(audio)
    cepstra = mfcc(audio)
    frames = len(cepstra)
    rms = librosa.feature.rms(y=audio, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    energy = 20 * np.log10(rms + 1e-5)
    energy = np.maximum(energy - energy.max(), ENERGY_FLOOR_DB)
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)[0]
    log_centroid = np.log(centroid + 1.0)
    pitch, voicing = pitch_track(audio, frames)
    tracks = np.vstack([energy[:frames], log_centroid[:frames], pitch])
    deltas = librosa.feature.delta(tracks, order=1, mode="nearest")
    extra = np.vstack([tracks[0], deltas[0], tracks[1], deltas[1], tracks[2], deltas[2], voicing])
    return np.hstack([cepstra, extra.T]).astype(np.float32)


@dataclass
class Normalizer:
    """Per-dimension standardization learned from training data and reused everywhere."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, sequences: np.ndarray) -> Normalizer:
        frames = sequences.reshape(-1, sequences.shape[-1])
        return cls(frames.mean(axis=0).astype(np.float32), (frames.std(axis=0) + 1e-6).astype(np.float32))

    def transform(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.std).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> Normalizer:
        data = np.load(path)
        return cls(data["mean"], data["std"])
