from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..features import FEATURE_DIM, TONE_FEATURE_DIM, Normalizer
from ..paths import CHECKPOINT_DIR

GRU_PATH = CHECKPOINT_DIR / "gru_tone.pt"
FEATURE_SETS = {"full": TONE_FEATURE_DIM, "mfcc": FEATURE_DIM}


class GruTone(nn.Module):
    """Stacked GRU over the whole phrase, then mean + max pooling over time and a small MLP head.

    Pooling looks at every frame's hidden state, so a burst of anger in the middle of a phrase counts
    as much as the last frame does.
    """

    def __init__(self, input_dim: int = TONE_FEATURE_DIM, hidden_size: int = 96, num_layers: int = 2,
                 num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden_size=hidden_size, num_layers=num_layers,
                           num_classes=num_classes, dropout=dropout)
        self.gru = nn.GRU(input_dim, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (batch, max_frames, features) zero-padded, lengths: (batch,) -> logits (batch, classes)."""
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, _ = self.gru(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=x.size(1))
        mask = (torch.arange(x.size(1))[None, :] < lengths[:, None]).unsqueeze(-1)
        mean = (outputs * mask).sum(dim=1) / lengths[:, None]
        peak = outputs.masked_fill(~mask, float("-inf")).max(dim=1).values
        return self.head(torch.cat([mean, peak], dim=-1))


def pad_batch(sequences: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(s) for s in sequences])
    batch = torch.zeros(len(sequences), int(lengths.max()), sequences[0].shape[1])
    for i, s in enumerate(sequences):
        batch[i, :len(s)] = torch.from_numpy(s)
    return batch, lengths


class ToneClassifier:
    """Bundles the network with its normalizer, labels and which feature columns it reads."""

    def __init__(self, model: GruTone, normalizer: Normalizer, labels: tuple[str, ...]):
        self.model = model.eval()
        self.normalizer = normalizer
        self.labels = labels
        self.input_dim = model.config["input_dim"]

    def prepare(self, features: np.ndarray) -> np.ndarray:
        return self.normalizer.transform(features[:, :self.input_dim])

    @torch.no_grad()
    def probabilities(self, sequences: list[np.ndarray]) -> np.ndarray:
        x, lengths = pad_batch([self.prepare(s) for s in sequences])
        return torch.softmax(self.model(x, lengths), dim=-1).numpy()

    def predict(self, features: np.ndarray) -> dict[str, float]:
        return dict(zip(self.labels, self.probabilities([features])[0].tolist()))

    @torch.no_grad()
    def update_gate(self, features: np.ndarray) -> np.ndarray:
        """Re-runs layer 1 by hand and returns z_t, (frames, hidden): how much of h_{t-1} each unit kept.

        PyTorch's GRU:  r = s(W_ir x + b_ir + W_hr h + b_hr)      reset gate
                        z = s(W_iz x + b_iz + W_hz h + b_hz)      update gate
                        n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
                        h = (1 - z) * n + z * h
        """
        gru = self.model.gru
        x = torch.from_numpy(self.prepare(features))
        gates_x = x @ gru.weight_ih_l0.T + gru.bias_ih_l0
        h = torch.zeros(gru.hidden_size)
        trace = []
        for gx in gates_x:
            gh = gru.weight_hh_l0 @ h + gru.bias_hh_l0
            xr, xz, xn = gx.chunk(3)
            hr, hz, hn = gh.chunk(3)
            r = torch.sigmoid(xr + hr)
            z = torch.sigmoid(xz + hz)
            n = torch.tanh(xn + r * hn)
            h = (1 - z) * n + z * h
            trace.append(z)
        return torch.stack(trace).numpy()

    def save(self, path: Path = GRU_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.model.config,
            "state_dict": self.model.state_dict(),
            "mean": torch.from_numpy(self.normalizer.mean),
            "std": torch.from_numpy(self.normalizer.std),
            "labels": list(self.labels),
        }, path)

    @staticmethod
    def load(path: Path = GRU_PATH) -> ToneClassifier:
        checkpoint = torch.load(path, weights_only=True)
        model = GruTone(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        normalizer = Normalizer(checkpoint["mean"].numpy(), checkpoint["std"].numpy())
        return ToneClassifier(model, normalizer, tuple(checkpoint["labels"]))


def random_crop(sequence: np.ndarray, rng: np.random.Generator, min_fraction: float = 0.6) -> np.ndarray:
    """Keeps a random contiguous 60-100% of the phrase, so the model can't rely on how phrases start or end."""
    keep = max(30, int(len(sequence) * rng.uniform(min_fraction, 1.0)))
    if keep >= len(sequence):
        return sequence
    start = rng.integers(0, len(sequence) - keep + 1)
    return sequence[start:start + keep]


def balanced_accuracy(predicted: np.ndarray, actual: np.ndarray, num_classes: int) -> float:
    """Mean of per-class recall: 'calm' being the biggest class can't inflate it."""
    recalls = [np.mean(predicted[actual == c] == c) for c in range(num_classes) if np.any(actual == c)]
    return float(np.mean(recalls))


def train_gru(train_seqs: list[np.ndarray], y_train: np.ndarray, val_seqs: list[np.ndarray], y_val: np.ndarray,
              labels: tuple[str, ...], feature_set: str = "full", epochs: int = 40, batch_size: int = 32,
              lr: float = 1e-3, hidden_size: int = 96, num_layers: int = 2, dropout: float = 0.3,
              clip_norm: float = 1.0, seed: int = 0, verbose: bool = True) -> ToneClassifier:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    input_dim = FEATURE_SETS[feature_set]
    normalizer = Normalizer.fit(np.concatenate(train_seqs)[:, :input_dim])
    model = GruTone(input_dim, hidden_size, num_layers, len(labels), dropout)
    classifier = ToneClassifier(model, normalizer, labels)
    train_seqs = [classifier.prepare(s) for s in train_seqs]

    counts = np.bincount(y_train, minlength=len(labels))
    class_weights = torch.tensor(counts.sum() / (len(labels) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        start, total_loss, grad_norms = time.perf_counter(), 0.0, []
        order = rng.permutation(len(train_seqs))
        for first in range(0, len(order), batch_size):
            index = order[first:first + batch_size]
            x, lengths = pad_batch([random_crop(train_seqs[i], rng) for i in index])
            y = torch.from_numpy(y_train[index])
            loss = loss_fn(model(x, lengths), y)
            optimizer.zero_grad()
            loss.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip_norm)))
            optimizer.step()
            total_loss += loss.item() * len(index)
        scheduler.step()

        model.eval()
        predicted = classifier.probabilities(val_seqs).argmax(axis=1)
        score = balanced_accuracy(predicted, y_val, len(labels))
        if verbose:
            print(f"  epoch {epoch:2d}  loss {total_loss / len(train_seqs):.3f}  val balanced acc {score:.3f}  "
                  f"grad norm {np.median(grad_norms):.2f}  ({time.perf_counter() - start:.1f}s)", flush=True)
        if score > best_score:
            best_score, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"  kept the epoch with the best val balanced accuracy: {best_score:.3f}")
    return classifier


def confusion_matrix(predicted: np.ndarray, actual: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    return matrix
