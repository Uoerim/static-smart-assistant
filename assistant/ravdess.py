from __future__ import annotations

import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_io import SAMPLE_RATE
from .download import fetch_resumable
from .features import tone_features
from .paths import DATA_DIR
from .voice_dsp import resample

URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
DATASET_DIR = DATA_DIR / "ravdess"
FEATURES_FILE = DATA_DIR / "tone_features_v1.npz"

EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}
TONES = ("calm", "energetic", "urgent")
CALM, ENERGETIC, URGENT = range(3)
EMOTION_TO_TONE = {
    "neutral": CALM, "calm": CALM, "sad": CALM,
    "happy": ENERGETIC, "surprised": ENERGETIC,
    "angry": URGENT, "fearful": URGENT, "disgust": URGENT,
}
SPLIT_ACTORS = {"train": range(1, 19), "val": range(19, 22), "test": range(22, 25)}
NOISE_SNR_DB = (10.0, 30.0)


@dataclass(frozen=True)
class Clip:
    path: Path
    emotion: str
    intensity: str
    actor: int

    @property
    def tone(self) -> int:
        return EMOTION_TO_TONE[self.emotion]

    @property
    def split(self) -> str:
        return next(name for name, actors in SPLIT_ACTORS.items() if self.actor in actors)

    @staticmethod
    def parse(path: Path) -> Clip:
        """RAVDESS names encode everything: modality-channel-EMOTION-INTENSITY-statement-repetition-ACTOR.wav"""
        _, _, emotion, intensity, _, _, actor = (int(part) for part in path.stem.split("-"))
        return Clip(path, EMOTIONS[emotion], "strong" if intensity == 2 else "normal", actor)


def download(dataset_dir: Path = DATASET_DIR) -> Path:
    """Downloads the 208 MB speech-only RAVDESS zip (resumable), extracts the WAVs, then deletes the zip."""
    marker = dataset_dir / ".complete"
    if marker.exists():
        return dataset_dir
    dataset_dir.mkdir(parents=True, exist_ok=True)
    archive = dataset_dir.parent / Path(URL).name
    if not archive.exists():
        print(f"Downloading RAVDESS (speech) from {URL}")
        fetch_resumable(URL, archive)
    print("Extracting...")
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            if member.filename.endswith(".wav"):
                zf.extract(member, dataset_dir)
    marker.touch()
    archive.unlink()
    return dataset_dir


def clips(dataset_dir: Path = DATASET_DIR) -> list[Clip]:
    return [Clip.parse(path) for path in sorted(dataset_dir.glob("Actor_*/*.wav"))]


def load_audio(path: Path) -> np.ndarray:
    """RAVDESS is 48 kHz; everything in this project runs at 16 kHz mono."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), rate, SAMPLE_RATE)


def add_noise(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """White noise at a random 10-30 dB SNR, measured against the loud part of the speech."""
    speech_rms = np.sqrt(np.mean(audio[np.abs(audio) > 0.02 * np.abs(audio).max()] ** 2))
    snr_db = rng.uniform(*NOISE_SNR_DB)
    noise = rng.standard_normal(len(audio)).astype(np.float32) * speech_rms / 10 ** (snr_db / 20)
    return audio + noise


def _extract(job: tuple[Path, int | None]) -> np.ndarray:
    path, noise_seed = job
    audio = load_audio(path)
    if noise_seed is not None:
        audio = add_noise(audio, np.random.default_rng(noise_seed))
    return tone_features(audio)


def build_features(dataset_dir: Path = DATASET_DIR, out_file: Path = FEATURES_FILE, workers: int | None = None) -> Path:
    """Variable-length (frames, 46) sequences for every clip, plus one noisy copy of each training clip.

    Sequences are stored back to back in one big frame array; `lengths` says where each one ends.
    """
    all_clips = clips(dataset_dir)
    jobs, meta = [], []
    for index, clip in enumerate(all_clips):
        jobs.append((clip.path, None))
        meta.append((clip, False))
        if clip.split == "train":
            jobs.append((clip.path, index))
            meta.append((clip, True))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"  extracting tone features for {len(jobs)} clips on {workers} processes...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sequences = []
        for done, features in enumerate(pool.map(_extract, jobs, chunksize=8), start=1):
            sequences.append(features)
            if done % 200 == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)}", flush=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        frames=np.concatenate(sequences),
        lengths=np.array([len(s) for s in sequences], dtype=np.int64),
        tone=np.array([clip.tone for clip, _ in meta], dtype=np.int64),
        emotion=np.array([clip.emotion for clip, _ in meta]),
        split=np.array([clip.split for clip, _ in meta]),
        noisy=np.array([noisy for _, noisy in meta]),
    )
    return out_file


@dataclass
class ToneSplit:
    sequences: list[np.ndarray]
    tones: np.ndarray
    emotions: np.ndarray


def load_features(path: Path = FEATURES_FILE) -> dict[str, ToneSplit]:
    data = np.load(path)
    sequences = np.split(data["frames"], np.cumsum(data["lengths"])[:-1])
    result = {}
    for name in SPLIT_ACTORS:
        keep = np.flatnonzero(data["split"] == name)
        result[name] = ToneSplit([sequences[i] for i in keep], data["tone"][keep], data["emotion"][keep])
    return result


def sample_clips(dataset_dir: Path = DATASET_DIR, per_tone: int = 2, seed: int = 3) -> list[tuple[Clip, np.ndarray]]:
    """A few strong-intensity test-actor clips per tone (actors the model never heard in training)."""
    rng = np.random.default_rng(seed)
    test = [c for c in clips(dataset_dir) if c.split == "test" and c.intensity == "strong"]
    picked = []
    for tone in range(len(TONES)):
        pool = [c for c in test if c.tone == tone]
        for i in rng.choice(len(pool), size=per_tone, replace=False):
            picked.append((pool[i], load_audio(pool[i].path)))
    return picked
