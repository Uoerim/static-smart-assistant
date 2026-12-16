from __future__ import annotations

import argparse
import math
import random
import time

import numpy as np
import torch
from torch import nn

from assistant.dialogue_data import MODES, TONES, Vocab, build_turns, detokenize, make_pairs, oversample, tokenize
from assistant.models.bilstm_gate import BiLstmGate, evaluate, train_gate
from assistant.models.transformer_dialogue import (DIALOGUE_PATH, TransformerGate, encoder_stack, evaluate_replies,
                                                   reply_latency_ms, teacher_forced_metrics, train_dialogue)
from assistant.nlp_data import INTENTS, build_dataset

ARCHITECTURES = {
    "Vanilla RNN": (lambda v, i, p: BiLstmGate(v, i, pad_id=p, cell="rnn", bidirectional=False), 2e-3),
    "GRU": (lambda v, i, p: BiLstmGate(v, i, pad_id=p, cell="gru", bidirectional=False), 2e-3),
    "Bi-LSTM": (lambda v, i, p: BiLstmGate(v, i, pad_id=p), 2e-3),
    "Transformer encoder": (lambda v, i, p: TransformerGate(v, i, pad_id=p), 1e-3),
}


def train_and_test_dialogue(epochs: int) -> None:
    turns = build_turns()
    for name, split in turns.items():
        print(f"{name:>5}: {len(split)} user turns")
    train_turns = oversample(turns["train"], random.Random(0))
    vocab = Vocab.build([tokenize(t.utterance) for t in train_turns]
                        + [tokenize(r) for t in train_turns for m in MODES for tone in TONES for r in t.replies(m, tone)])
    val_pairs = make_pairs(turns["val"], random.Random(1))
    test_pairs = make_pairs(turns["test"], random.Random(2))

    print("\n== Seq2seq Transformer: Normal + Alastor replies ==")
    start = time.perf_counter()
    dialogue = train_dialogue(train_turns, val_pairs, vocab, epochs=epochs)
    print(f"  trained in {time.perf_counter() - start:.0f}s")
    dialogue.save()

    loss, accuracy = teacher_forced_metrics(dialogue, test_pairs)
    results = evaluate_replies(dialogue, test_pairs)
    print(f"\n  test ({len(test_pairs)} replies, unseen phrasings/compositions): loss {loss:.3f}, "
          f"perplexity {math.exp(loss):.2f}, next-token accuracy {accuracy:.3f}")
    print(f"  greedy replies exactly valid {results['valid']:.3f} | right style for the mode {results['style']:.3f} | "
          f"correct fact in corrections {results['fix']:.3f} | slots copied (time/task/city) {results['slots']:.3f}")
    print(f"  latency: {reply_latency_ms(dialogue, test_pairs):.0f} ms per greedy reply (median, batch of 1)")
    print("  valid replies by category: " + ", ".join(
        f"{name} {rate:.2f} ({n})" for name, (rate, n) in results["by_category"].items()))
    print("  a few test replies:")
    for pair, reply in random.Random(4).sample(results["samples"], 8):
        print(f"    [{pair.mode}/{pair.tone}] {pair.turn.utterance!r}{' (interrupted)' if pair.turn.interrupted else ''}"
              f"\n        -> {detokenize(reply, '3:15 pm')}")
    print(f"  saved {DIALOGUE_PATH}")


def latency_ms(classifier, texts: list[str]) -> float:
    times = []
    for text in texts:
        start = time.perf_counter()
        classifier.score([text])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def benchmark(epochs: int) -> None:
    data = build_dataset()
    sentences = [e.text for e in data["test"] if e.kind != "prefix"][:300]
    rows = []
    for name, (build_model, lr) in ARCHITECTURES.items():
        print(f"\n== Benchmark: {name} on the Milestone 4 intent + interruption data ({epochs} epochs) ==")
        start = time.perf_counter()
        classifier = train_gate(data["train"], data["val"], INTENTS, epochs=epochs, lr=lr, build_model=build_model)
        seconds = time.perf_counter() - start
        metrics = evaluate(classifier, data["test"])
        params = sum(p.numel() for p in classifier.model.parameters())
        rows.append((name, metrics, params, seconds / epochs, latency_ms(classifier, sentences)))

    print(f"\n| model ({epochs} epochs each) | intent acc | intent macro-F1 | gate acc | gate macro-F1 "
          f"| parameters | train s/epoch | latency ms/sentence |")
    print("|---|---|---|---|---|---|---|---|")
    for name, m, params, per_epoch, latency in rows:
        print(f"| {name} | {m['intent_acc']:.3f} | {m['intent_f1']:.3f} | {m['gate_acc']:.3f} | {m['gate_f1']:.3f} "
              f"| {params:,} | {per_epoch:.1f} | {latency:.2f} |")


def sequence_scaling(lengths: tuple[int, ...] = (16, 64, 256, 1024), batch: int = 16, d: int = 128) -> None:
    """Forward + backward time of one training step as sequences get longer, same width for every layer type.

    A recurrent layer must run its time steps one after another; self-attention handles all positions in a few
    big matrix multiplications (but its attention matrix grows with length squared).
    """
    layers = {
        "Vanilla RNN": nn.RNN(d, d, num_layers=2, batch_first=True),
        "GRU": nn.GRU(d, d, num_layers=2, batch_first=True),
        "LSTM": nn.LSTM(d, d, num_layers=2, batch_first=True),
        "Transformer encoder": encoder_stack(d, 4, 2, 2 * d, 0.0),
    }
    print(f"\n== Training-step time vs sequence length (batch {batch}, width {d}, 2 layers, CPU) ==")
    print("| layer | " + " | ".join(f"{n} tokens" for n in lengths) + " |")
    print("|---|" + "---|" * len(lengths))
    for name, layer in layers.items():
        cells = []
        for length in lengths:
            x = torch.randn(batch, length, d, requires_grad=True)
            times = []
            for _ in range(4):
                start = time.perf_counter()
                out = layer(x)
                (out[0] if isinstance(out, tuple) else out).sum().backward()
                times.append(time.perf_counter() - start)
            cells.append(f"{1000 * float(np.median(times[1:])):.0f} ms")
        print(f"| {name} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Milestone 5 dialogue Transformer and run the benchmark.")
    parser.add_argument("--epochs", type=int, default=20, help="dialogue Transformer epochs")
    parser.add_argument("--benchmark-epochs", type=int, default=12)
    parser.add_argument("--skip-dialogue", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--skip-scaling", action="store_true")
    args = parser.parse_args()

    if not args.skip_dialogue:
        train_and_test_dialogue(args.epochs)
    if not args.skip_benchmark:
        benchmark(args.benchmark_epochs)
    if not args.skip_scaling:
        sequence_scaling()


if __name__ == "__main__":
    main()
