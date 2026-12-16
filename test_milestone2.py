from __future__ import annotations

import argparse
import msvcrt
import time

import numpy as np

from assistant.audio_io import CHUNK_MS, SAMPLE_RATE, MicrophoneSource, record
from assistant.features import WINDOW_SAMPLES, sliding_windows, window_features
from assistant.models.hmm_state import HmmWakeModel, summarize_path
from assistant.models.rnn_vad import RnnClassifier
from assistant.speech_commands import DATASET_DIR, WAKE_WORD, sample_clips
from assistant.voice_dsp import load_interruption_clip

UPDATE_SECONDS = 0.25

MENU = f"""
  [1]  score sample clips (dataset test split + the Milestone 1 radio clip)
  [2]  record 1 s and show the full analysis (RNN belief over time + HMM Viterbi path)
  [3]  live microphone: rolling 1 s window, updated every {UPDATE_SECONDS * 1000:.0f} ms  (q to stop)
  [q]  quit
  Wake word: "{WAKE_WORD}"
"""


def bar(p: float, width: int = 10) -> str:
    filled = round(p * width)
    return "#" * filled + "." * (width - filled)


class Analyzer:
    def __init__(self):
        self.hmm = HmmWakeModel.load()
        self.rnn = RnnClassifier.load()
        self.scores(np.zeros(WINDOW_SAMPLES, dtype=np.float32))

    def scores(self, audio: np.ndarray) -> tuple[np.ndarray, dict[str, float], float]:
        features = window_features(audio)
        return features, self.rnn.predict(features), self.hmm.score(features)

    def one_line(self, name: str, audio: np.ndarray) -> None:
        _, probs, llr = self.scores(audio)
        best = max(probs, key=probs.get)
        rnn_text = "  ".join(f"{label} {p:.2f}" for label, p in probs.items())
        hmm_text = "WAKE" if llr > self.hmm.threshold else "-"
        print(f"  {name:<22} RNN: {best:<8} ({rnn_text})   HMM LLR {llr:+6.2f} {hmm_text}")

    def full(self, audio: np.ndarray) -> None:
        features, probs, llr = self.scores(audio)
        print("\n  RNN belief after each 100 ms (it reads the window left to right, one 10 ms frame at a time):")
        for frame, row in enumerate(self.rnn.frame_probabilities(features)):
            if frame % 10 == 0 or frame == len(features) - 1:
                cells = "  ".join(f"{label} {bar(p)} {p:.2f}" for label, p in zip(self.rnn.labels, row))
                print(f"    t={frame * 10:4d} ms  {cells}")
        wake_ll, background_ll = self.hmm.log_likelihood(features)
        _, states = self.hmm.decode(features)
        print(f"\n  HMM log-likelihood: wake {wake_ll:.0f}, background {background_ll:.0f}")
        print(f"  per-frame ratio {llr:+.3f} vs threshold {self.hmm.threshold:+.3f} -> "
              f"{'WAKE WORD' if llr > self.hmm.threshold else 'not the wake word'}")
        print(f"  Viterbi state path: {summarize_path(states)}")


def run_samples(analyzer: Analyzer) -> None:
    if DATASET_DIR.exists():
        print("\nDataset test clips (never seen in training):")
        for name, audio in sample_clips():
            analyzer.one_line(f"[{name}]", audio)
    print("\nMilestone 1 radio clip, 1 s windows every 0.5 s:")
    clip = load_interruption_clip()
    for start, window in sliding_windows(clip):
        analyzer.one_line(f"t={start:.1f}s", window)


def run_record(analyzer: Analyzer) -> None:
    print(f"  say '{WAKE_WORD}' (or anything) in 3...", end="", flush=True)
    for n in (2, 1):
        time.sleep(0.6)
        print(f" {n}...", end="", flush=True)
    time.sleep(0.6)
    print(" go!")
    with MicrophoneSource() as mic:
        audio = record(mic, 1.0)
    analyzer.full(audio)


def run_live(analyzer: Analyzer) -> None:
    chunks_per_update = int(UPDATE_SECONDS * 1000 / CHUNK_MS)
    window = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    print("  listening... press q to stop\n")
    with MicrophoneSource() as mic:
        received = 0
        while not (msvcrt.kbhit() and msvcrt.getwch().lower() == "q"):
            chunk = mic.read_chunk(timeout=1.0)
            if chunk is None:
                continue
            window = np.concatenate([window[len(chunk):], chunk])
            received += 1
            if received % chunks_per_update or received * len(chunk) < WINDOW_SAMPLES:
                continue
            start = time.perf_counter()
            _, probs, llr = analyzer.scores(window)
            elapsed = (time.perf_counter() - start) * 1000
            best = max(probs, key=probs.get)
            cells = "  ".join(f"{label[:4]} {bar(p, 8)}" for label, p in probs.items())
            hmm_wake = llr > analyzer.hmm.threshold
            print(f"\r  {best:<8} {cells}   HMM {llr:+6.2f}{' WAKE' if hmm_wake else '     '}   {elapsed:4.0f} ms",
                  end="", flush=True)
            if best == "wake" or hmm_wake:
                print(f"\n  >>> wake word? RNN says {best} ({probs['wake']:.2f}), HMM says {'yes' if hmm_wake else 'no'}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the Milestone 2 HMM and RNN models.")
    parser.add_argument("--samples", action="store_true", help="score sample clips and exit")
    args = parser.parse_args()

    analyzer = Analyzer()
    print(f"Loaded HMM (threshold {analyzer.hmm.threshold:+.3f}) and RNN ({analyzer.rnn.labels}), "
          f"{SAMPLE_RATE} Hz, {WINDOW_SAMPLES / SAMPLE_RATE:.0f} s windows")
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
