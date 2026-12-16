from __future__ import annotations

import argparse
import time

import numpy as np

from assistant.features import Normalizer
from assistant.models.hmm_state import HMM_PATH, evaluate_hmm, train_hmm
from assistant.models.rnn_vad import RNN_PATH, confusion_matrix, train_rnn
from assistant.speech_commands import FEATURES_FILE, LABELS, WAKE, build_features, download, load_features


def print_confusion(matrix: np.ndarray) -> None:
    width = max(len(label) for label in LABELS) + 2
    print(" " * width + "predicted ->  " + "".join(f"{label:>10}" for label in LABELS))
    for label, row in zip(LABELS, matrix):
        print(f"{label:>{width}}  actual      " + "".join(f"{n:>10}" for n in row))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Milestone 2 HMM and vanilla RNN.")
    parser.add_argument("--only", choices=["hmm", "rnn"], help="train just one model")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden", type=int, default=64, help="RNN hidden size")
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()

    download()
    if args.rebuild_features or not FEATURES_FILE.exists():
        print("Extracting features (one-time)...")
        build_features()
    data = load_features()
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    X_test, y_test = data["test"]
    for name, (X, y) in data.items():
        counts = ", ".join(f"{label}={n}" for label, n in zip(LABELS, np.bincount(y, minlength=len(LABELS))))
        print(f"{name:>5}: {X.shape}  {counts}")

    normalizer = Normalizer.fit(X_train)

    if args.only in (None, "hmm"):
        print("\n== HMM wake-word model ==")
        start = time.perf_counter()
        hmm = train_hmm(X_train, y_train, X_val, y_val, normalizer, wake_label=WAKE)
        hmm.save()
        metrics = evaluate_hmm(hmm, X_test, y_test, wake_label=WAKE)
        print(f"  threshold {hmm.threshold:+.3f}  trained in {time.perf_counter() - start:.0f}s")
        print("  test: " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        print(f"  saved {HMM_PATH}")

    if args.only in (None, "rnn"):
        print("\n== Vanilla RNN classifier ==")
        rnn = train_rnn(X_train, y_train, X_val, y_val, normalizer, LABELS, epochs=args.epochs, hidden_size=args.hidden)
        rnn.save()
        matrix = confusion_matrix(rnn, X_test, y_test)
        print(f"  test accuracy {np.trace(matrix) / matrix.sum():.3f}")
        print_confusion(matrix)
        print(f"  saved {RNN_PATH}")


if __name__ == "__main__":
    main()
