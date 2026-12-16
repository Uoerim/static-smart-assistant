from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import joblib
import numpy as np
from hmmlearn.hmm import GaussianHMM

from ..features import Normalizer
from ..paths import CHECKPOINT_DIR

HMM_PATH = CHECKPOINT_DIR / "hmm_wake.joblib"
WAKE_STATES = 8
BACKGROUND_STATES = 8


def left_to_right_hmm(n_states: int, n_iter: int = 25, seed: int = 0) -> GaussianHMM:
    """Each state may only stay put or advance by one, like moving through the sounds of a word in order."""
    model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=n_iter,
                        random_state=seed, init_params="", params="tmc")
    model.startprob_ = np.eye(n_states)[0]
    transmat = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        transmat[i, i] = transmat[i, i + 1] = 0.5
    transmat[-1, -1] = 1.0
    model.transmat_ = transmat
    return model


def flat_start(model: GaussianHMM, sequences: np.ndarray) -> None:
    """Initialize state i from the i-th equal slice of every training sequence."""
    slices = np.array_split(np.arange(sequences.shape[1]), model.n_components)
    model.means_ = np.stack([sequences[:, idx].reshape(-1, sequences.shape[-1]).mean(axis=0) for idx in slices])
    model.covars_ = np.stack([sequences[:, idx].reshape(-1, sequences.shape[-1]).var(axis=0) + 1e-2 for idx in slices])


def ergodic_hmm(n_states: int, n_iter: int = 25, seed: int = 0) -> GaussianHMM:
    """Any state can follow any state: a generic model of 'all other sounds'."""
    return GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=n_iter, random_state=seed)


def _stack(sequences: np.ndarray) -> tuple[np.ndarray, list[int]]:
    return sequences.reshape(-1, sequences.shape[-1]), [sequences.shape[1]] * len(sequences)


@dataclass
class HmmWakeModel:
    """Wake-word detector: how much better does the wake HMM explain a window than the background HMM?"""

    wake: GaussianHMM
    background: GaussianHMM
    normalizer: Normalizer
    threshold: float = 0.0

    def log_likelihood(self, features: np.ndarray) -> tuple[float, float]:
        x = self.normalizer.transform(features)
        return self.wake.score(x), self.background.score(x)

    def score(self, features: np.ndarray) -> float:
        """Log-likelihood ratio per frame; > threshold means 'sounds like the wake word'."""
        wake_ll, background_ll = self.log_likelihood(features)
        return (wake_ll - background_ll) / len(features)

    def is_wake(self, features: np.ndarray) -> bool:
        return self.score(features) > self.threshold

    def decode(self, features: np.ndarray) -> tuple[float, np.ndarray]:
        """Viterbi: the single most likely sequence of wake-HMM states for these frames."""
        return self.wake.decode(self.normalizer.transform(features), algorithm="viterbi")

    def save(self, path: Path = HMM_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = HMM_PATH) -> HmmWakeModel:
        return joblib.load(path)


def summarize_path(states: np.ndarray, frame_ms: int = 10) -> str:
    return " -> ".join(f"s{state}({len(list(run)) * frame_ms}ms)" for state, run in groupby(states))


def best_threshold(scores: np.ndarray, is_wake: np.ndarray) -> float:
    """Threshold that maximizes balanced accuracy (average of wake recall and non-wake recall)."""
    candidates = np.unique(scores)
    best, best_acc = 0.0, -1.0
    for t in candidates:
        predicted = scores > t
        acc = 0.5 * (predicted[is_wake].mean() + (~predicted[~is_wake]).mean())
        if acc > best_acc:
            best, best_acc = t, acc
    return float(best)


def train_hmm(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
              normalizer: Normalizer, wake_label: int, background_limit: int = 2000, seed: int = 0) -> HmmWakeModel:
    rng = np.random.default_rng(seed)
    norm = normalizer.transform

    wake_seqs = norm(X_train[y_train == wake_label])
    background_seqs = norm(X_train[y_train != wake_label])
    background_seqs = background_seqs[rng.choice(len(background_seqs), min(background_limit, len(background_seqs)), replace=False)]

    wake = left_to_right_hmm(WAKE_STATES, seed=seed)
    flat_start(wake, wake_seqs)
    background = ergodic_hmm(BACKGROUND_STATES, seed=seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(f"  fitting wake HMM ({WAKE_STATES} states, left-to-right) on {len(wake_seqs)} sequences...")
        wake.fit(*_stack(wake_seqs))
        print(f"  fitting background HMM ({BACKGROUND_STATES} states, ergodic) on {len(background_seqs)} sequences...")
        background.fit(*_stack(background_seqs))

    model = HmmWakeModel(wake, background, normalizer)
    val_scores = np.array([model.score(x) for x in X_val])
    model.threshold = best_threshold(val_scores, y_val == wake_label)
    return model


def evaluate_hmm(model: HmmWakeModel, X: np.ndarray, y: np.ndarray, wake_label: int) -> dict[str, float]:
    predicted = np.array([model.is_wake(x) for x in X])
    actual = y == wake_label
    return {
        "accuracy": float((predicted == actual).mean()),
        "wake_recall": float(predicted[actual].mean()),
        "false_accept_rate": float(predicted[~actual].mean()),
    }
