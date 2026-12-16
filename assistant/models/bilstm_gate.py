from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..nlp_data import Example, Vocabulary, tokenize
from ..paths import CHECKPOINT_DIR

GATE_PATH = CHECKPOINT_DIR / "bilstm_gate.pt"


RECURRENT_CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class BiLstmGate(nn.Module):
    """Embeddings -> 2-layer bidirectional LSTM -> [last forward state, last backward state, max over time]
    -> two heads: intent logits and one interruption logit.

    `cell` and `bidirectional` swap in a vanilla RNN or GRU (or one direction) for the architecture benchmark.
    """

    def __init__(self, vocab_size: int, num_intents: int, embed_dim: int = 64, hidden_size: int = 96,
                 num_layers: int = 2, dropout: float = 0.3, pad_id: int = 0, cell: str = "lstm",
                 bidirectional: bool = True):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, num_intents=num_intents, embed_dim=embed_dim,
                           hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, pad_id=pad_id,
                           cell=cell, bidirectional=bidirectional)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = RECURRENT_CELLS[cell](embed_dim, hidden_size, num_layers=num_layers, batch_first=True,
                                          bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.directions = 2 if bidirectional else 1
        summary = 2 * self.directions * hidden_size
        self.intent_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(summary, hidden_size), nn.ReLU(),
                                         nn.Linear(hidden_size, num_intents))
        self.gate_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(summary, hidden_size), nn.ReLU(),
                                       nn.Linear(hidden_size, 1))

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens: (batch, max_words) padded ids -> intent logits (batch, intents), gate logits (batch,)."""
        x = self.embedding_dropout(self.embedding(tokens))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, h_n = self.lstm(packed)
        if isinstance(h_n, tuple):
            h_n = h_n[0]
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=tokens.size(1))
        mask = (torch.arange(tokens.size(1))[None, :] < lengths[:, None]).unsqueeze(-1)
        peak = outputs.masked_fill(~mask, float("-inf")).max(dim=1).values
        summary = torch.cat([*h_n[-self.directions:], peak], dim=-1)
        return self.intent_head(summary), self.gate_head(summary).squeeze(-1)


def pad_batch(sequences: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([max(1, len(s)) for s in sequences])
    batch = torch.full((len(sequences), int(lengths.max())), pad_id, dtype=torch.long)
    for i, s in enumerate(sequences):
        batch[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return batch, lengths


class GateClassifier:
    """Network + vocabulary + intent names + the interruption threshold chosen on validation data."""

    def __init__(self, model: BiLstmGate, vocab: Vocabulary, intents: tuple[str, ...], threshold: float = 0.5):
        self.model = model.eval()
        self.vocab = vocab
        self.intents = intents
        self.threshold = threshold

    @torch.no_grad()
    def score_ids(self, sequences: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        """-> intent probabilities (n, intents) and interruption scores (n,) in [0, 1]."""
        self.model.eval()
        tokens, lengths = pad_batch(sequences, self.vocab.pad_id)
        intent_logits, gate_logits = self.model(tokens, lengths)
        return torch.softmax(intent_logits, dim=-1).numpy(), torch.sigmoid(gate_logits).numpy()

    def score(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return self.score_ids([self.vocab.encode(t) for t in texts])

    def stream(self, text: str) -> list[tuple[str, dict[str, float], float]]:
        """Scores every word-by-word prefix, the way live speech arrives: [(word, intent probs, gate score)]."""
        words = tokenize(text)
        ids = self.vocab.encode(text)
        intents, gates = self.score_ids([ids[:n] for n in range(1, len(ids) + 1)])
        return [(word, dict(zip(self.intents, p.tolist())), float(g)) for word, p, g in zip(words, intents, gates)]

    def save(self, path: Path = GATE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.model.config,
            "state_dict": self.model.state_dict(),
            "vocab": self.vocab.tokens,
            "intents": list(self.intents),
            "threshold": self.threshold,
        }, path)

    @staticmethod
    def load(path: Path = GATE_PATH) -> GateClassifier:
        checkpoint = torch.load(path, weights_only=True)
        model = BiLstmGate(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return GateClassifier(model, Vocabulary(checkpoint["vocab"]), tuple(checkpoint["intents"]),
                              float(checkpoint["threshold"]))


def interruption_point(scores: list[float], threshold: float, confirm_words: int = 2,
                       finished: bool = True) -> int | None:
    """Number of words heard when the interruption fires, or None.

    One word over the threshold is not enough mid-sentence (an unknown word can cause a one-word spike):
    it takes `confirm_words` in a row, or the speaker finishing the sentence while over the threshold.
    """
    streak = 0
    for n, score in enumerate(scores, start=1):
        streak = streak + 1 if score >= threshold else 0
        if streak >= confirm_words:
            return n
    if finished and scores and scores[-1] >= threshold:
        return len(scores)
    return None


def macro_f1(predicted: np.ndarray, actual: np.ndarray, num_classes: int) -> float:
    """Average of per-class F1 = 2PR/(P+R), so a rare class counts as much as a common one."""
    scores = []
    for c in range(num_classes):
        if not np.any(actual == c):
            continue
        tp = np.sum((predicted == c) & (actual == c))
        precision = tp / max(1, np.sum(predicted == c))
        recall = tp / np.sum(actual == c)
        scores.append(0.0 if tp == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def evaluate(classifier: GateClassifier, examples: list[Example], threshold: float | None = None) -> dict[str, float]:
    """Intent metrics on complete sentences only; gate metrics on everything, prefixes included."""
    threshold = classifier.threshold if threshold is None else threshold
    intent_probs, gate_scores = classifier.score([e.text for e in examples])
    complete = np.array([e.kind != "prefix" for e in examples])
    intent_true = np.array([e.intent for e in examples])
    intent_pred = intent_probs.argmax(axis=1)
    gate_true = np.array([e.interrupt for e in examples])
    gate_pred = (gate_scores >= threshold).astype(int)
    return {
        "intent_acc": float(np.mean(intent_pred[complete] == intent_true[complete])),
        "intent_f1": macro_f1(intent_pred[complete], intent_true[complete], len(classifier.intents)),
        "gate_acc": float(np.mean(gate_pred == gate_true)),
        "gate_f1": macro_f1(gate_pred, gate_true, 2),
    }


def best_threshold(classifier: GateClassifier, examples: list[Example]) -> float:
    _, scores = classifier.score([e.text for e in examples])
    truth = np.array([e.interrupt for e in examples])
    candidates = np.linspace(0.05, 0.95, 91)
    return float(max(candidates, key=lambda t: macro_f1((scores >= t).astype(int), truth, 2)))


def word_dropout(ids: list[int], rng: np.random.Generator, unk_id: int, rate: float) -> list[int]:
    """Randomly swaps words for <unk>, so the model copes with words it has never seen (or ASR mistakes)."""
    return [unk_id if rng.random() < rate else i for i in ids]


def train_gate(train: list[Example], val: list[Example], intents: tuple[str, ...], epochs: int = 25,
               batch_size: int = 64, lr: float = 2e-3, embed_dim: int = 64, hidden_size: int = 96,
               dropout: float = 0.3, unk_rate: float = 0.1, clip_norm: float = 1.0, seed: int = 0,
               build_model: Callable[[int, int, int], nn.Module] | None = None) -> GateClassifier:
    """`build_model(vocab_size, num_intents, pad_id)` swaps in another architecture with the same interface."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vocab = Vocabulary.build([e.text for e in train])
    if build_model is None:
        model = BiLstmGate(len(vocab), len(intents), embed_dim, hidden_size, dropout=dropout, pad_id=vocab.pad_id)
    else:
        model = build_model(len(vocab), len(intents), vocab.pad_id)
    classifier = GateClassifier(model, vocab, intents)
    encoded = [vocab.encode(e.text) for e in train]
    intent_y = torch.tensor([e.intent for e in train])
    gate_y = torch.tensor([float(e.interrupt) for e in train])

    positives = float(gate_y.sum())
    gate_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(gate_y) - positives) / positives))
    intent_loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"  vocabulary {len(vocab)} words, {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(train)} training items ({int(positives)} interruptions)")

    best_score, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        start, total_loss, grad_norms = time.perf_counter(), 0.0, []
        order = rng.permutation(len(train))
        for first in range(0, len(order), batch_size):
            index = order[first:first + batch_size]
            tokens, lengths = pad_batch([word_dropout(encoded[i], rng, vocab.unk_id, unk_rate) for i in index],
                                        vocab.pad_id)
            intent_logits, gate_logits = model(tokens, lengths)
            loss = intent_loss_fn(intent_logits, intent_y[index]) + gate_loss_fn(gate_logits, gate_y[index])
            optimizer.zero_grad()
            loss.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip_norm)))
            optimizer.step()
            total_loss += loss.item() * len(index)

        metrics = evaluate(classifier, val, threshold=0.5)
        score = (metrics["intent_f1"] + metrics["gate_f1"]) / 2
        print(f"  epoch {epoch:2d}  loss {total_loss / len(train):.3f}  "
              f"val intent acc {metrics['intent_acc']:.3f} F1 {metrics['intent_f1']:.3f}  "
              f"gate acc {metrics['gate_acc']:.3f} F1 {metrics['gate_f1']:.3f}  "
              f"grad norm {np.median(grad_norms):.2f}  ({time.perf_counter() - start:.1f}s)", flush=True)
        if score > best_score:
            best_score, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    classifier.threshold = best_threshold(classifier, val)
    print(f"  kept the best epoch (mean of val macro-F1s {best_score:.3f}); "
          f"interruption threshold chosen on val: {classifier.threshold:.2f}")
    return classifier
