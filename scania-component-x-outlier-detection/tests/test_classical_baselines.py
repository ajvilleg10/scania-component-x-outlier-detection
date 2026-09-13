"""Tests for classical_baselines.py.

These do not claim anything about the real SCANIA Component X results,
which require the actual dataset and a full Colab run; they only prove the
feature extraction, fitting and scoring mechanics behave as intended on a
small synthetic example, mirroring the style of test_calibrated_scoring.py.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scania_outliers.classical_baselines import (
    evaluate_classical_baselines,
    extract_window_features,
    fit_classical_baselines,
    score_windows,
)

N_TIME = 10
N_FEATURES = 4


def _write_windows_parquet(path, X: np.ndarray, y_true: np.ndarray):
    table = pa.table(
        {
            "window_id": list(range(len(X))),
            "vehicle_id": [f"veh_{i}" for i in range(len(X))],
            "start_time_step": [0] * len(X),
            "end_time_step": [N_TIME] * len(X),
            "y_true": y_true.tolist(),
            "X": [w.tolist() for w in X],
        }
    )
    pq.write_table(table, str(path))


def _make_windows(rng, n_normal: int, n_outlier: int):
    normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, N_TIME, N_FEATURES))
    # Outliers get a large, consistent shift on every feature, so a distance-based
    # classical detector should have no trouble flagging them -- this test is
    # about the plumbing, not about how hard real SCANIA outliers are to find.
    outlier = rng.normal(loc=6.0, scale=1.0, size=(n_outlier, N_TIME, N_FEATURES))
    X = np.concatenate([normal, outlier], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n_normal), np.ones(n_outlier)]).astype(int)
    return X, y


def test_extract_window_features_shape(tmp_path):
    rng = np.random.default_rng(0)
    X, y = _make_windows(rng, n_normal=6, n_outlier=2)
    _write_windows_parquet(tmp_path / "part.parquet", X, y)

    feats, vehicle_ids, y_true, window_ids = extract_window_features(tmp_path, batch_size=4)

    assert feats.shape == (8, 2 * N_FEATURES)  # mean + std per feature
    assert len(vehicle_ids) == 8
    assert sorted(y_true) == [0] * 6 + [1] * 2
    assert len(set(window_ids)) == 8


def test_fit_classical_baselines_returns_isolation_forest_only():
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(500, 6)).astype(np.float32)

    fit = fit_classical_baselines(X_train, seed=42)

    assert set(fit["models"].keys()) == {"isolation_forest"}


def test_score_windows_ranks_synthetic_outliers_higher():
    rng = np.random.default_rng(2)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(300, 4)).astype(np.float32)
    fit = fit_classical_baselines(X_train, seed=42)

    X_eval = np.concatenate(
        [
            rng.normal(loc=0.0, scale=1.0, size=(20, 4)),
            rng.normal(loc=8.0, scale=1.0, size=(5, 4)),
        ]
    ).astype(np.float32)
    y_eval = np.concatenate([np.zeros(20), np.ones(5)]).astype(int)

    for name, model in fit["models"].items():
        scores = score_windows(name, model, fit["scaler"], X_eval)
        assert scores[y_eval == 1].mean() > scores[y_eval == 0].mean(), name


def test_evaluate_classical_baselines_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "validation"
    test_dir = tmp_path / "test"
    for d in (train_dir, val_dir, test_dir):
        d.mkdir()

    X_train, _ = _make_windows(rng, n_normal=40, n_outlier=0)
    _write_windows_parquet(train_dir / "part.parquet", X_train, np.zeros(len(X_train), dtype=int))

    X_val, y_val = _make_windows(rng, n_normal=15, n_outlier=5)
    _write_windows_parquet(val_dir / "part.parquet", X_val, y_val)

    X_test, y_test = _make_windows(rng, n_normal=15, n_outlier=5)
    _write_windows_parquet(test_dir / "part.parquet", X_test, y_test)

    results = evaluate_classical_baselines(
        train_dir=train_dir, validation_dir=val_dir, test_dir=test_dir, seed=42,
    )

    assert set(results.keys()) == {"isolation_forest"}
    for name, payload in results.items():
        metrics = payload["metrics"]
        assert metrics["n_samples"] == 20  # 20 distinct synthetic vehicles in test
        assert metrics["n_outliers"] == 5
        # A clearly-shifted synthetic outlier is an easy separation problem, so the
        # ranking (ROC-AUC) should be strong even if the specific F1-optimal
        # threshold picked from just 5 validation positives makes recall noisy.
        assert metrics["roc_auc"] >= 0.8, name
