from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class PositiveControlConfig:
    seed: int = 42
    spike_fraction: float = 0.05
    spike_magnitude_std: float = 5.0
    level_shift_fraction: float = 0.20
    level_shift_magnitude_std: float = 3.0


def _validate_windows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"Expected X with shape (n_windows, time, features); received {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0 or X.shape[2] == 0:
        raise ValueError("Positive-control windows cannot be empty")
    return X


def inject_spikes(
    X: np.ndarray,
    *,
    seed: int = 42,
    fraction: float = 0.05,
    magnitude_std: float = 5.0,
) -> np.ndarray:
    """Inject sparse spikes in standardized feature space.

    `fraction` is the fraction of time-feature cells perturbed per window. The
    magnitude is expressed in standard-deviation units because the pipeline
    operates on train-standardized features.
    """
    X = _validate_windows(X)
    out = X.copy()
    rng = np.random.default_rng(seed)
    n_cells = X.shape[1] * X.shape[2]
    n_change = max(1, int(round(float(fraction) * n_cells)))
    n_change = min(n_change, n_cells)
    for i in range(X.shape[0]):
        flat_idx = rng.choice(n_cells, size=n_change, replace=False)
        signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=n_change)
        jitter = rng.uniform(0.8, 1.2, size=n_change).astype(np.float32)
        flat = out[i].reshape(-1)
        flat[flat_idx] += signs * float(magnitude_std) * jitter
    return out


def inject_level_shifts(
    X: np.ndarray,
    *,
    seed: int = 42,
    feature_fraction: float = 0.20,
    magnitude_std: float = 3.0,
) -> np.ndarray:
    """Inject persistent level shifts in a subset of features within each window."""
    X = _validate_windows(X)
    out = X.copy()
    rng = np.random.default_rng(seed)
    n_features = X.shape[2]
    n_selected = max(1, int(round(float(feature_fraction) * n_features)))
    n_selected = min(n_selected, n_features)
    low = max(1, X.shape[1] // 4)
    high = max(low + 1, (3 * X.shape[1]) // 4)
    for i in range(X.shape[0]):
        features = rng.choice(n_features, size=n_selected, replace=False)
        start = int(rng.integers(low, high))
        signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=n_selected)
        jitter = rng.uniform(0.8, 1.2, size=n_selected).astype(np.float32)
        shifts = signs * float(magnitude_std) * jitter
        view = out[i, start:, :]
        view[:, features] += shifts
    return out


def inject_drift(X, *, seed=42, magnitude_std=3., feature_fraction=.20):
    X = _validate_windows(X); out = X.copy(); rng = np.random.default_rng(seed)
    for i in range(len(out)):
        cols = rng.choice(X.shape[2],max(1,int(round(feature_fraction*X.shape[2]))),replace=False)
        out[i][:,cols] += np.linspace(0,magnitude_std,X.shape[1])[:,None]*rng.choice([-1.,1.],len(cols))
    return out


def inject_correlation_break(X, *, seed=42, fraction=.20):
    """Circularly shift selected channels within each window, preserving marginals.
    This is a proxy for temporal misalignment, not a verified physical fault.
    """
    X = _validate_windows(X); out = X.copy(); rng = np.random.default_rng(seed)
    if X.shape[1] < 2 or X.shape[2] < 2:
        return out
    n = min(X.shape[2]-1,max(1,int(round(fraction*X.shape[2]))))
    for i in range(len(out)):
        for j in rng.choice(X.shape[2],n,replace=False):
            out[i,:,j] = np.roll(X[i,:,j],int(rng.integers(1,X.shape[1])))
    return out


@torch.no_grad()
def detector_scores_numpy(
    model: torch.nn.Module,
    X: np.ndarray,
    *,
    batch_size: int = 256,
    device: str = "auto",
) -> np.ndarray:
    """Compute the detector's native window score for an in-memory array."""
    X = _validate_windows(X)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    scores: list[np.ndarray] = []
    for start in range(0, len(X), int(batch_size)):
        batch = torch.as_tensor(X[start : start + int(batch_size)], dtype=torch.float32, device=device)
        if hasattr(model, "score_batch"):
            score = model.score_batch(batch)
        else:
            reconstructed = model(batch)
            score = torch.mean((batch - reconstructed) ** 2, dim=(1, 2))
        scores.append(score.detach().cpu().numpy())
    return np.concatenate(scores).astype(float) if scores else np.asarray([], dtype=float)


def positive_control_summary(
    original_scores: np.ndarray,
    perturbed_scores: np.ndarray,
    *,
    perturbation: str,
) -> dict[str, Any]:
    """Summarize whether a trained detector reacts to known synthetic deviations."""
    original_scores = np.asarray(original_scores, dtype=float)
    perturbed_scores = np.asarray(perturbed_scores, dtype=float)
    if len(original_scores) != len(perturbed_scores):
        raise ValueError("original_scores and perturbed_scores must be paired and have equal length")
    if len(original_scores) == 0:
        raise ValueError("Positive-control score arrays cannot be empty")

    y_true = np.concatenate([np.zeros(len(original_scores), dtype=int), np.ones(len(perturbed_scores), dtype=int)])
    scores = np.concatenate([original_scores, perturbed_scores])
    delta = perturbed_scores - original_scores
    return {
        "perturbation": perturbation,
        "n_pairs": int(len(original_scores)),
        "original_mean_score": float(np.mean(original_scores)),
        "original_median_score": float(np.median(original_scores)),
        "perturbed_mean_score": float(np.mean(perturbed_scores)),
        "perturbed_median_score": float(np.median(perturbed_scores)),
        "median_paired_delta": float(np.median(delta)),
        "mean_paired_delta": float(np.mean(delta)),
        "proportion_score_increased": float(np.mean(delta > 0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
    }
