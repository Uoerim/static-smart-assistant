from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np

from assistant.models.bilstm_gate import GATE_PATH, evaluate, train_gate
from assistant.nlp_data import INTENTS, build_dataset

KINDS = ("command", "true", "false", "absurd", "negated", "hypothetical", "question", "prefix")


def describe(name: str, examples) -> None:
    complete = [e for e in examples if e.kind != "prefix"]
    prefixes = [e for e in examples if e.kind == "prefix"]
    kinds = Counter(e.kind for e in complete)
    print(f"{name:>5}: {len(complete)} sentences ({', '.join(f'{k} {kinds[k]}' for k in KINDS if kinds[k])}), "
          f"{len(prefixes)} prefixes ({sum(e.interrupt for e in prefixes)} of them interruptions)")


def report(classifier, examples) -> None:
    metrics = evaluate(classifier, examples)
    print(f"  test intent: accuracy {metrics['intent_acc']:.3f}  macro-F1 {metrics['intent_f1']:.3f}   "
          f"(complete sentences)")
    print(f"  test gate:   accuracy {metrics['gate_acc']:.3f}  macro-F1 {metrics['gate_f1']:.3f}   "
          f"(sentences + prefixes, threshold {classifier.threshold:.2f})")

    intent_probs, scores = classifier.score([e.text for e in examples])
    fired = scores >= classifier.threshold
    complete = np.array([e.kind != "prefix" for e in examples])
    predicted = intent_probs.argmax(axis=1)[complete]
    actual = np.array([e.intent for e in examples])[complete]
    cells = []
    for c, name in enumerate(INTENTS):
        tp = np.sum((predicted == c) & (actual == c))
        f1 = 2 * tp / max(1, np.sum(predicted == c) + np.sum(actual == c))
        cells.append(f"{name} {f1:.2f}")
    print("  per-intent F1: " + "  ".join(cells))

    print("  interruption behaviour by kind (should fire? -> how often it did):")
    for kind in KINDS:
        for label in (1, 0):
            index = [i for i, e in enumerate(examples) if e.kind == kind and e.interrupt == label]
            if index:
                rate = np.mean(fired[index])
                wanted = "should interrupt    " if label else "should stay silent  "
                print(f"    {kind:>12}  {wanted} {len(index):4d}  fired {rate:6.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Milestone 4 Bi-LSTM intent + interruption gate.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = build_dataset(seed=args.seed)
    for name, examples in data.items():
        describe(name, examples)

    print("\n== Bi-LSTM intent classifier + interruption gate ==")
    start = time.perf_counter()
    classifier = train_gate(data["train"], data["val"], INTENTS, epochs=args.epochs, hidden_size=args.hidden,
                            seed=args.seed)
    print(f"  trained in {time.perf_counter() - start:.0f}s")
    report(classifier, data["test"])
    classifier.save()
    print(f"  saved {GATE_PATH}")


if __name__ == "__main__":
    main()
