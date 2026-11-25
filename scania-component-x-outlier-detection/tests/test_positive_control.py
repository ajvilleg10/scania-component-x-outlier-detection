import numpy as np

from scania_outliers.evaluation.positive_control import inject_level_shifts, inject_spikes, positive_control_summary


def test_synthetic_perturbations_are_deterministic_and_change_windows():
    X = np.zeros((4, 10, 6), dtype=np.float32)
    spikes_a = inject_spikes(X, seed=7, fraction=0.1, magnitude_std=5.0)
    spikes_b = inject_spikes(X, seed=7, fraction=0.1, magnitude_std=5.0)
    shifts = inject_level_shifts(X, seed=9, feature_fraction=0.3, magnitude_std=3.0)
    assert np.array_equal(spikes_a, spikes_b)
    assert np.any(spikes_a != X)
    assert np.any(shifts != X)
    assert spikes_a.shape == X.shape == shifts.shape


def test_positive_control_summary_detects_separable_scores():
    original = np.asarray([0.1, 0.2, 0.3, 0.4])
    perturbed = np.asarray([1.1, 1.2, 1.3, 1.4])
    row = positive_control_summary(original, perturbed, perturbation="spike")
    assert row["roc_auc"] == 1.0
    assert row["average_precision"] == 1.0
    assert row["proportion_score_increased"] == 1.0
