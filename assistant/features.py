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
