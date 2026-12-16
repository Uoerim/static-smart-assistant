from __future__ import annotations

import sys
import tarfile
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .features import WINDOW_SAMPLES, window_features
from .paths import DATA_DIR

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DATASET_DIR = DATA_DIR / "speech_commands"
FEATURES_FILE = DATA_DIR / "features_v1.npz"
NOISE_DIR = "_background_noise_"

WAKE_WORD = "marvin"
LABELS = ("silence", "speech", "wake")
SILENCE, SPEECH, WAKE = range(3)
OTHER_WORD_KEEP_ONE_IN = 25
SILENCE_PER_SPLIT = {"train": 3000, "val": 400, "test": 400}
NOISE_SPLIT_BOUNDS = {"train": (0.0, 0.8), "val": (0.8, 0.9), "test": (0.9, 1.0)}


def _fetch_resumable(url: str, target: Path, retries: int = 20, timeout: float = 60.0) -> None:
    """Downloads to target.part, resuming with an HTTP Range request whenever the connection drops."""
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        done = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("ab") as out:
                if response.status != 206:
                    out.truncate(0)
                    done = 0
                total = done + int(response.headers.get("Content-Length", 0))
                last_print = 0.0
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if time.monotonic() - last_print > 2:
                        last_print = time.monotonic()
                        print(f"\r  downloaded {done / 1e6:6.0f} / {total / 1e6:.0f} MB ({100 * done / total:4.1f}%)",
                              end="", flush=True, file=sys.stderr)
            if done >= total:
                print(file=sys.stderr)
                partial.rename(target)
                return
        except urllib.error.HTTPError as error:
            if error.code == 416 and done > 0:
                partial.rename(target)
                return
            print(f"\n  server error {error.code}, retrying (attempt {attempt}/{retries})...", file=sys.stderr)
            time.sleep(min(30, 2 * attempt))
        except OSError as error:
            print(f"\n  connection problem ({error}), resuming (attempt {attempt}/{retries})...", file=sys.stderr)
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"Download failed after {retries} attempts; run again to resume from {partial}")


def _wanted(name: str) -> bool:
    if name in ("validation_list.txt", "testing_list.txt"):
        return True
    word = name.split("/", 1)[0]
    if word in (WAKE_WORD, NOISE_DIR):
        return True
    return name.endswith(".wav") and zlib.crc32(name.encode()) % OTHER_WORD_KEEP_ONE_IN == 0


def download(dataset_dir: Path = DATASET_DIR) -> Path:
    """Downloads the 2.3 GB archive (resumable), extracts only the subset we train on, then deletes it."""
    marker = dataset_dir / ".complete"
    if marker.exists():
        return dataset_dir
    dataset_dir.mkdir(parents=True, exist_ok=True)
    archive = dataset_dir.parent / Path(URL).name
    if not archive.exists():
        print(f"Downloading Speech Commands v0.02 from {URL}")
        _fetch_resumable(URL, archive)
    print("Extracting the subset we need...")
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if member.isfile() and _wanted(name):
                tar.extract(member, dataset_dir, filter="data")
    marker.touch()
    archive.unlink()
    return dataset_dir


def _read_list(dataset_dir: Path, filename: str) -> set[str]:
    return set((dataset_dir / filename).read_text().split())


def _split_of(relative: str, val: set[str], test: set[str]) -> str:
    return "test" if relative in test else "val" if relative in val else "train"


def _load(path: Path) -> np.ndarray:
    audio, _ = sf.read(path, dtype="float32")
    return audio


@dataclass
class Split:
    word_clips: list[tuple[np.ndarray, int]]
    noise: list[np.ndarray]


def load_splits(dataset_dir: Path = DATASET_DIR) -> dict[str, Split]:
    val, test = _read_list(dataset_dir, "validation_list.txt"), _read_list(dataset_dir, "testing_list.txt")
    splits = {name: Split([], []) for name in NOISE_SPLIT_BOUNDS}
    for path in sorted(dataset_dir.glob("*/*.wav")):
        word = path.parent.name
        if word == NOISE_DIR:
            continue
        relative = f"{word}/{path.name}"
        label = WAKE if word == WAKE_WORD else SPEECH
        splits[_split_of(relative, val, test)].word_clips.append((_load(path), label))
    for path in sorted((dataset_dir / NOISE_DIR).glob("*.wav")):
        audio = _load(path)
        for name, (lo, hi) in NOISE_SPLIT_BOUNDS.items():
            splits[name].noise.append(audio[int(lo * len(audio)):int(hi * len(audio))])
    return splits


def _random_slice(noise: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    source = noise[rng.integers(len(noise))]
    start = rng.integers(0, len(source) - WINDOW_SAMPLES)
    return source[start:start + WINDOW_SAMPLES]


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio ** 2)) + 1e-9)


def augment(audio: np.ndarray, noise: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Random loudness and, half the time, background noise at 5-30 dB SNR: closer to a real room mic."""
    audio = np.pad(audio, (0, max(0, WINDOW_SAMPLES - len(audio))))[:WINDOW_SAMPLES]
    audio = audio * 10 ** rng.uniform(-1.0, 0.3)
    if rng.random() < 0.5:
        clip = _random_slice(noise, rng)
        snr_db = rng.uniform(5, 30)
        audio = audio + clip * (_rms(audio) / _rms(clip)) / 10 ** (snr_db / 20)
    return np.clip(audio, -1.0, 1.0)


def silence_examples(noise: list[np.ndarray], count: int, rng: np.random.Generator) -> list[np.ndarray]:
    examples = []
    for i in range(count):
        if i % 5 == 0:
            examples.append(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        else:
            examples.append(_random_slice(noise, rng) * 10 ** rng.uniform(-3.0, 0.0))
    return examples


def build_features(dataset_dir: Path = DATASET_DIR, out_file: Path = FEATURES_FILE, seed: int = 0) -> Path:
    """Turns every clip into a (101, 39) MFCC sequence and saves X/y arrays per split."""
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, split in load_splits(dataset_dir).items():
        clips = [(augment(a, split.noise, rng) if name == "train" else a, label) for a, label in split.word_clips]
        clips += [(a, SILENCE) for a in silence_examples(split.noise, SILENCE_PER_SPLIT[name], rng)]
        print(f"  {name}: extracting MFCCs for {len(clips)} clips...")
        arrays[f"X_{name}"] = np.stack([window_features(a) for a, _ in clips])
        arrays[f"y_{name}"] = np.array([label for _, label in clips], dtype=np.int64)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, **arrays)
    return out_file


def load_features(path: Path = FEATURES_FILE) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    data = np.load(path)
    return {name: (data[f"X_{name}"], data[f"y_{name}"]) for name in NOISE_SPLIT_BOUNDS}


def sample_clips(dataset_dir: Path = DATASET_DIR, per_label: int = 2, seed: int = 1) -> list[tuple[str, np.ndarray]]:
    """A few untouched test-split clips per label, for demos."""
    rng = np.random.default_rng(seed)
    split = load_splits(dataset_dir)["test"]
    picked = []
    for label in (WAKE, SPEECH):
        pool = [a for a, lab in split.word_clips if lab == label]
        for i in rng.choice(len(pool), size=per_label, replace=False):
            picked.append((LABELS[label], pool[i]))
    for audio in silence_examples(split.noise, per_label + 1, rng)[1:]:
        picked.append(("silence", audio))
    return picked
