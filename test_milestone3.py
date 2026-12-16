from __future__ import annotations

import argparse
import msvcrt
import time
from collections import deque

import numpy as np

from assistant.audio_io import CHUNK_MS, SAMPLE_RATE, MicrophoneSource, record
from assistant.features import HOP_LENGTH, TONE_COLUMNS, prepare_phrase, tone_features
from assistant.models.gru_tone import ToneClassifier
from assistant.ravdess import DATASET_DIR, sample_clips
from assistant.voice_dsp import load_interruption_clip

RECORD_SECONDS = 3.0
CALIBRATE_SECONDS = 1.0
GATE_ABOVE_FLOOR_DB = 12.0
GATE_MIN_DB = -55.0
PRE_ROLL_CHUNKS = 10
END_SILENCE_CHUNKS = 35
MIN_PHRASE_SECONDS = 0.4
MAX_PHRASE_SECONDS = 6.0

MENU = f"""
  [1]  score sample clips (unseen RAVDESS actors + the Milestone 1 radio clip)
  [2]  record {RECORD_SECONDS:.0f} s and show the full analysis (probabilities, pitch/energy cues, GRU update gate)
  [3]  live microphone: speak phrases, each one is classified when you pause  (q to stop)
  [q]  quit
"""


def bar(p: float, width: int = 12) -> str:
    filled = round(p * width)
    return "#" * filled + "." * (width - filled)


def chunk_db(chunk: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(chunk ** 2)) + 1e-9))


class ToneAnalyzer:
    def __init__(self):
        self.gru = ToneClassifier.load()
        self.classify(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def classify(self, audio: np.ndarray) -> tuple[np.ndarray, dict[str, float], float]:
        start = time.perf_counter()
        features = tone_features(audio)
        probs = self.gru.predict(features)
        return features, probs, (time.perf_counter() - start) * 1000

    def probability_line(self, probs: dict[str, float]) -> str:
        best = max(probs, key=probs.get)
        cells = "  ".join(f"{label} {bar(p, 8)} {p:.2f}" for label, p in probs.items())
        return f"{best.upper():<10} {cells}"

    def one_line(self, name: str, audio: np.ndarray) -> None:
        _, probs, _ = self.classify(audio)
        print(f"  {name:<28} {self.probability_line(probs)}")

    def full(self, audio: np.ndarray) -> None:
        features, probs, elapsed = self.classify(audio)
        seconds = len(features) * HOP_LENGTH / SAMPLE_RATE
        print(f"\n  phrase after trimming silence: {seconds:.2f} s ({len(features)} frames), analysed in {elapsed:.0f} ms")
        print("\n  Predicted vocal tone:")
        for label, p in sorted(probs.items(), key=lambda item: -item[1]):
            print(f"    {label:<10} {bar(p, 30)} {p:6.1%}")

        voicing = features[:, TONE_COLUMNS["voicing"]]
        voiced = voicing > 0.5
        pitch = features[voiced, TONE_COLUMNS["pitch_st"]]
        energy = features[:, TONE_COLUMNS["energy_db"]]
        centroid = np.exp(features[:, TONE_COLUMNS["log_centroid"]]) - 1
        print("\n  The cues the GRU was given (per phrase summary; the GRU sees them frame by frame):")
        print(f"    voiced frames        {voiced.mean():5.0%}")
        if len(pitch) > 2:
            print(f"    pitch range          {np.percentile(pitch, 95) - np.percentile(pitch, 5):5.1f} semitones "
                  f"(5th-95th percentile, relative to your median pitch)")
            print(f"    pitch movement       {np.mean(np.abs(features[voiced, TONE_COLUMNS['d_pitch']])):5.2f} "
                  f"semitones per frame on average")
        print(f"    energy variation     {np.std(energy[energy > -40]):5.1f} dB std (louder bursts -> bigger)")
        print(f"    spectral centroid    {np.median(centroid[voiced]) if voiced.any() else 0:5.0f} Hz median "
              f"(brighter voice = more vocal effort)")

        z = self.gru.update_gate(features)
        print("\n  GRU layer-1 update gate z (1 = keep old memory, 0 = overwrite with new input), every 200 ms:")
        for frame in range(0, len(z), 20):
            row = z[frame]
            print(f"    t={frame * 10:5d} ms  mean z {row.mean():.2f}  {bar(row.mean(), 20)}  "
                  f"units holding (z>0.9): {np.mean(row > 0.9):4.0%}")


def run_samples(analyzer: ToneAnalyzer) -> None:
    if DATASET_DIR.exists():
        print("\nRAVDESS clips from test actors 22-24 (never heard in training):")
        for clip, audio in sample_clips():
            analyzer.one_line(f"[{clip.emotion}, actor {clip.actor}]", audio)
    print("\nMilestone 1 radio clip (Alastor's 'Hold your tongue, my dear!'):")
    analyzer.one_line("[radio interruption]", load_interruption_clip())


def countdown(prompt: str) -> None:
    print(f"  {prompt} in 3...", end="", flush=True)
    for n in (2, 1):
        time.sleep(0.6)
        print(f" {n}...", end="", flush=True)
    time.sleep(0.6)
    print(" go!")


def run_record(analyzer: ToneAnalyzer) -> None:
    countdown("say a short phrase calmly, excitedly or urgently")
    with MicrophoneSource() as mic:
        audio = record(mic, RECORD_SECONDS)
    if np.max(np.abs(prepare_phrase(audio))) == 0:
        print("  heard only silence; check the microphone")
        return
    analyzer.full(audio)


def run_live(analyzer: ToneAnalyzer) -> None:
    calibrate_chunks = int(CALIBRATE_SECONDS * 1000 / CHUNK_MS)
    max_chunks = int(MAX_PHRASE_SECONDS * 1000 / CHUNK_MS)
    min_chunks = int(MIN_PHRASE_SECONDS * 1000 / CHUNK_MS)
    with MicrophoneSource() as mic:
        print(f"  measuring room noise for {CALIBRATE_SECONDS:.0f} s, stay quiet...")
        floor = np.median([chunk_db(record(mic, CHUNK_MS / 1000)) for _ in range(calibrate_chunks)])
        gate = max(floor + GATE_ABOVE_FLOOR_DB, GATE_MIN_DB)
        print(f"  noise floor {floor:.0f} dBFS, speech gate {gate:.0f} dBFS. Talk; pause to get a verdict. q to stop.\n")
        pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_CHUNKS)
        phrase: list[np.ndarray] = []
        quiet = 0
        while not (msvcrt.kbhit() and msvcrt.getwch().lower() == "q"):
            chunk = mic.read_chunk(timeout=1.0)
            if chunk is None:
                continue
            loud = chunk_db(chunk) > gate
            if not phrase:
                pre_roll.append(chunk)
                if loud:
                    phrase, quiet = list(pre_roll), 0
                    print("\r  hearing you...", end="", flush=True)
                continue
            phrase.append(chunk)
            quiet = 0 if loud else quiet + 1
            if quiet < END_SILENCE_CHUNKS and len(phrase) < max_chunks:
                continue
            speech_chunks = len(phrase) - quiet - PRE_ROLL_CHUNKS
            if speech_chunks >= min_chunks:
                _, probs, elapsed = analyzer.classify(np.concatenate(phrase))
                print(f"\r  {speech_chunks * CHUNK_MS / 1000:4.1f} s phrase -> "
                      f"{analyzer.probability_line(probs)}   ({elapsed:.0f} ms)")
            else:
                print("\r" + " " * 20 + "\r", end="", flush=True)
            phrase, quiet = [], 0
            pre_roll.clear()
            mic.clear()
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the Milestone 3 GRU vocal tone classifier.")
    parser.add_argument("--samples", action="store_true", help="score sample clips and exit")
    args = parser.parse_args()

    analyzer = ToneAnalyzer()
    config = analyzer.gru.model.config
    print(f"Loaded GRU tone classifier: {config['num_layers']} layers x {config['hidden_size']} units, "
          f"{config['input_dim']} features per 10 ms frame, labels {analyzer.gru.labels}")
    if args.samples:
        run_samples(analyzer)
        return

    print(MENU)
    actions = {"1": run_samples, "2": run_record, "3": run_live}
    while True:
        key = msvcrt.getwch().lower()
        if key in ("q", "\x1b"):
            return
        if key in actions:
            actions[key](analyzer)
            print(MENU)


if __name__ == "__main__":
    main()
