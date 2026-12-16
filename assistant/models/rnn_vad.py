from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..features import FEATURE_DIM, Normalizer
from ..paths import CHECKPOINT_DIR

RNN_PATH = CHECKPOINT_DIR / "rnn_vad.pt"


class RnnVad(nn.Module):
    """Vanilla (Elman) RNN: h_t = tanh(W_x x_t + W_h h_{t-1} + b), then a linear layer on the last h_t."""

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_size: int = 64, num_layers: int = 2,
                 num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden_size=hidden_size, num_layers=num_layers,
                           num_classes=num_classes, dropout=dropout)
        self.rnn = nn.RNN(input_dim, hidden_size, num_layers=num_layers, nonlinearity="tanh",
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, frames, features) -> per-frame logits (batch, frames, classes) and final hidden state."""
        outputs, h_n = self.rnn(x, h0)
        return self.head(outputs), h_n


class RnnClassifier:
    """Bundles the network with the exact normalizer and labels it was trained with."""

    def __init__(self, model: RnnVad, normalizer: Normalizer, labels: tuple[str, ...]):
        self.model = model.eval()
        self.normalizer = normalizer
        self.labels = labels

    @torch.no_grad()
    def frame_probabilities(self, features: np.ndarray) -> np.ndarray:
        """(frames, classes): what the RNN believes after hearing each successive 10 ms frame."""
        x = torch.from_numpy(self.normalizer.transform(features)).unsqueeze(0)
        logits, _ = self.model(x)
        return torch.softmax(logits[0], dim=-1).numpy()

    def predict(self, features: np.ndarray) -> dict[str, float]:
        return dict(zip(self.labels, self.frame_probabilities(features)[-1].tolist()))

    def save(self, path: Path = RNN_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.model.config,
            "state_dict": self.model.state_dict(),
            "mean": torch.from_numpy(self.normalizer.mean),
            "std": torch.from_numpy(self.normalizer.std),
            "labels": list(self.labels),
        }, path)

    @staticmethod
    def load(path: Path = RNN_PATH) -> RnnClassifier:
        checkpoint = torch.load(path, weights_only=True)
        model = RnnVad(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        normalizer = Normalizer(checkpoint["mean"].numpy(), checkpoint["std"].numpy())
        return RnnClassifier(model, normalizer, tuple(checkpoint["labels"]))


def _loader(X: np.ndarray, y: np.ndarray, normalizer: Normalizer, batch_size: int, shuffle: bool):
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(normalizer.transform(X)), torch.from_numpy(y))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_labels(model: RnnVad, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predicted, actual = [], []
    for x, y in loader:
        logits, _ = model(x)
        predicted.append(logits[:, -1].argmax(dim=-1))
        actual.append(y)
    return torch.cat(predicted).numpy(), torch.cat(actual).numpy()


def train_rnn(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
              normalizer: Normalizer, labels: tuple[str, ...], epochs: int = 15, batch_size: int = 64,
              lr: float = 1e-3, hidden_size: int = 64, clip_norm: float = 1.0, seed: int = 0) -> RnnClassifier:
    torch.manual_seed(seed)
    model = RnnVad(hidden_size=hidden_size, num_classes=len(labels))
    train_loader = _loader(X_train, y_train, normalizer, batch_size, shuffle=True)
    val_loader = _loader(X_val, y_val, normalizer, 256, shuffle=False)

    counts = np.bincount(y_train, minlength=len(labels))
    class_weights = torch.tensor(counts.sum() / (len(labels) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        start, total_loss, grad_norms = time.perf_counter(), 0.0, []
        for x, y in train_loader:
            logits, _ = model(x)
            loss = loss_fn(logits[:, -1], y)
            optimizer.zero_grad()
            loss.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip_norm)))
            optimizer.step()
            total_loss += loss.item() * len(y)

        predicted, actual = predict_labels(model, val_loader)
        val_acc = float((predicted == actual).mean())
        print(f"  epoch {epoch:2d}  loss {total_loss / len(train_loader.dataset):.3f}  "
              f"val acc {val_acc:.3f}  grad norm {np.median(grad_norms):.2f}  ({time.perf_counter() - start:.1f}s)")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return RnnClassifier(model, normalizer, labels)


def confusion_matrix(classifier: RnnClassifier, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    predicted, actual = predict_labels(classifier.model, _loader(X, y, classifier.normalizer, 256, shuffle=False))
    matrix = np.zeros((len(classifier.labels),) * 2, dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    return matrix
