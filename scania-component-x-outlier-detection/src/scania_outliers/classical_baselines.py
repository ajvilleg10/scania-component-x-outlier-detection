from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .model_evaluation import binary_classification_metrics
from .outlier_detection import best_f1_threshold
from .vehicle_level import aggregate_vehicle_scores, classify_vehicle_scores

CLASSICAL_MODEL_NAMES = ("isolation_forest",)


def _get_pyarrow_dataset(parquet_dir: str | Path):
    """Local copy of ``datasets._get_pyarrow_dataset``, robust to empty parts.

    Duplicated on purpose: ``datasets.py`` imports torch at module level for
    the PyTorch-facing loaders it also defines, which this purely
    scikit-learn-based module has no other reason to depend on.

    Spark can legitimately write zero-byte partition files when a
    repartition leaves some partitions empty (independent of any transfer
    issue), and ``pyarrow.dataset.dataset`` refuses to open a directory that
    contains one. Passing an explicit file list, filtered to non-empty
    files, sidesteps that without silently masking a directory that is
    empty or missing altogether.
    """
    try:
        import pyarrow.dataset as ds
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "pyarrow is required to stream Parquet windows. Install requirements.txt."
        ) from exc
    parquet_dir = Path(parquet_dir)
    files = sorted(str(p) for p in parquet_dir.glob("*.parquet") if p.stat().st_size > 0)
    if not files:
        raise FileNotFoundError(f"No non-empty .parquet files found in {parquet_dir}")
    return ds.dataset(files, format="parquet")


def extract_window_features(parquet_dir: str | Path, batch_size: int = 512):
    """Stream Parquet windows and reduce each to per-feature mean/std over time.

    Isolation Forest expects a flat feature vector per sample, not the
    (time_step, feature) sequence the autoencoders consume directly.
    Summarizing each window as the mean and standard deviation of every
    operational variable across its 30 time steps keeps the same 105
    variables used by the deep models, at a dimensionality (210 features)
    a classical method can handle directly, while still keeping some
    within-window variability (the std half of the vector) instead of
    collapsing it away entirely. Streams in batches, like
    ``datasets.score_parquet_windows``, so memory stays bounded regardless
    of split size.
    """
    dataset = _get_pyarrow_dataset(parquet_dir)
    feats: list[np.ndarray] = []
    vehicle_ids: list[Any] = []
    y_true: list[int] = []
    window_ids: list[Any] = []
    columns = ["window_id", "vehicle_id", "y_true", "X"]

    for batch in dataset.to_batches(columns=columns, batch_size=batch_size):
        x_list = batch.column("X").to_pylist()
        if not x_list:
            continue
        arr = np.asarray(x_list, dtype=np.float32)  # (batch, window_size, n_features)
        feats.append(np.concatenate([arr.mean(axis=1), arr.std(axis=1)], axis=1))
        vehicle_ids.extend(batch.column("vehicle_id").to_pylist())
        labels = batch.column("y_true").to_pylist()
        y_true.extend(int(v) if v is not None else -1 for v in labels)
        window_ids.extend(batch.column("window_id").to_pylist())

    X = np.concatenate(feats, axis=0) if feats else np.empty((0, 0), dtype=np.float32)
    return X, vehicle_ids, y_true, window_ids


def fit_classical_baselines(X_train: np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Fit Isolation Forest on normal-only train window features.

    Isolation Forest was kept as the single classical baseline: it is the
    standard default reference in the outlier-detection literature, needs no
    distance metric (unlike Local Outlier Factor) or kernel/gamma tuning
    (unlike One-Class SVM), and scales to the full training population
    without the subsampling a kernel-SVM baseline would require.
    """
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)

    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
    iso.fit(X_train_s)

    return {"scaler": scaler, "models": {"isolation_forest": iso}}


def score_windows(model_name: str, model, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    """Return a per-window anomaly score where higher = more anomalous.

    Kept consistent with the sign convention used for the reconstruction-error
    scores of the deep models (``datasets.score_parquet_windows``).
    """
    if model_name != "isolation_forest":
        raise ValueError(f"Unknown classical baseline: {model_name}")
    X_s = scaler.transform(X)
    return -model.score_samples(X_s)


def evaluate_classical_baselines(
    train_dir: str | Path,
    validation_dir: str | Path,
    test_dir: str | Path,
    seed: int = 42,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Train and evaluate the Isolation Forest baseline end to end.

    Mirrors the evaluation design used for the deep models throughout this
    project: threshold chosen on validation via the full Precision-Recall
    curve (``outlier_detection.best_f1_threshold``), applied unchanged to
    test, aggregation to vehicle level via ``p95_score``
    (``vehicle_level.aggregate_vehicle_scores``). Existing evaluation
    utilities are reused as-is so the comparison is apples-to-apples with
    ``experiments/runs/full``.
    """
    X_train, _, _, _ = extract_window_features(train_dir, batch_size=batch_size)
    X_val, vid_val, y_val, _ = extract_window_features(validation_dir, batch_size=batch_size)
    X_test, vid_test, y_test, _ = extract_window_features(test_dir, batch_size=batch_size)

    fit = fit_classical_baselines(X_train, seed=seed)
    scaler, models = fit["scaler"], fit["models"]

    results: dict[str, Any] = {}
    for name, model in models.items():
        val_scores = score_windows(name, model, scaler, X_val)
        test_scores = score_windows(name, model, scaler, X_test)

        val_rows = [
            {"vehicle_id": vid_val[i], "outlier_score": float(val_scores[i]), "y_true": int(y_val[i])}
            for i in range(len(vid_val))
        ]
        test_rows = [
            {"vehicle_id": vid_test[i], "outlier_score": float(test_scores[i]), "y_true": int(y_test[i])}
            for i in range(len(vid_test))
        ]
        val_vehicles = aggregate_vehicle_scores(val_rows)
        test_vehicles = aggregate_vehicle_scores(test_rows)

        val_y = np.array([v["y_true"] for v in val_vehicles])
        val_p95 = np.array([v["p95_score"] for v in val_vehicles])
        threshold = best_f1_threshold(val_y, val_p95)

        test_classified = classify_vehicle_scores(test_vehicles, threshold, score_col="p95_score")
        test_y_true = np.array([v["y_true"] for v in test_classified])
        test_y_pred = np.array([v["is_outlier"] for v in test_classified])
        test_p95 = np.array([v["p95_score"] for v in test_classified])

        metrics = binary_classification_metrics(test_y_true, test_y_pred, scores=test_p95)
        metrics["threshold"] = float(threshold)

        results[name] = {
            "metrics": metrics,
            "test_vehicles": test_classified,
            "val_vehicles": val_vehicles,
        }

    return results
