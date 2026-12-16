from __future__ import annotations

import argparse
import time

import numpy as np

from assistant.models.gru_tone import GRU_PATH, balanced_accuracy, confusion_matrix, train_gru
from assistant.ravdess import EMOTIONS, FEATURES_FILE, SPLIT_ACTORS, TONES, build_features, download, load_features


def print_confusion(matrix: np.ndarray) -> None:
    width = max(len(label) for label in TONES) + 2
    print(" " * width + "predicted ->  " + "".join(f"{label:>11}" for label in TONES))
    for label, row in zip(TONES, matrix):
        print(f"{label:>{width}}  actual      " + "".join(f"{n:>11}" for n in row))


def print_by_emotion(predicted: np.ndarray, emotions: np.ndarray) -> None:
    print("  where each original RAVDESS emotion ended up:")
    for emotion in EMOTIONS.values():
        picked = predicted[emotions == emotion]
        if len(picked):
            shares = "  ".join(f"{TONES[t]} {np.mean(picked == t):4.0%}" for t in range(len(TONES)))
            print(f"    {emotion:>9} ({len(picked):3d})  {shares}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Milestone 3 GRU tone classifier on RAVDESS.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--ablation", action="store_true",
                        help="also train an MFCC-only GRU to measure what energy/centroid/pitch add")
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()

    download()
    if args.rebuild_features or not FEATURES_FILE.exists():
        start = time.perf_counter()
        print("Extracting features (one-time)...")
        build_features()
        print(f"  done in {time.perf_counter() - start:.0f}s")
    data = load_features()
    for name, split in data.items():
        counts = ", ".join(f"{label}={n}" for label, n in zip(TONES, np.bincount(split.tones, minlength=len(TONES))))
        frames = [len(s) for s in split.sequences]
        actors = SPLIT_ACTORS[name]
        print(f"{name:>5}: {len(frames)} phrases (actors {actors.start}-{actors.stop - 1}), "
              f"{min(frames)}-{max(frames)} frames, {counts}")

    train, val, test = data["train"], data["val"], data["test"]
    feature_sets = ["full", "mfcc"] if args.ablation else ["full"]
    for feature_set in feature_sets:
        print(f"\n== GRU tone classifier, features: {feature_set} ==")
        start = time.perf_counter()
        classifier = train_gru(train.sequences, train.tones, val.sequences, val.tones, TONES,
                               feature_set=feature_set, epochs=args.epochs, hidden_size=args.hidden,
                               num_layers=args.layers)
        predicted = classifier.probabilities(test.sequences).argmax(axis=1)
        matrix = confusion_matrix(predicted, test.tones, len(TONES))
        print(f"  trained in {time.perf_counter() - start:.0f}s")
        print(f"  test accuracy {np.trace(matrix) / matrix.sum():.3f}   "
              f"balanced accuracy {balanced_accuracy(predicted, test.tones, len(TONES)):.3f}")
        print_confusion(matrix)
        print_by_emotion(predicted, test.emotions)
        if feature_set == "full":
            classifier.save()
            print(f"  saved {GRU_PATH}")


if __name__ == "__main__":
    main()
