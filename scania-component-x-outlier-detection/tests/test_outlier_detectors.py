import numpy as np
import torch

from scania_outliers.modeling.models.outlier_detectors import AnomalyTransformer, USAD
from scania_outliers.modeling.training.detector_trainers import build_trainer
from scania_outliers.modeling.training.trainer import TrainingConfig
from scania_outliers.modeling.datasets import WindowDataset
from torch.utils.data import DataLoader


def test_usad_native_score_is_finite():
    model = USAD(n_features=3, window_size=5, hidden_dim=16, latent_dim=4)
    x = torch.randn(4, 5, 3)
    score = model.score_batch(x)
    assert score.shape == (4,)
    assert torch.isfinite(score).all()


def test_anomaly_transformer_native_score_is_finite():
    model = AnomalyTransformer(n_features=3, window_size=5, d_model=8, n_heads=2, num_layers=1, dim_feedforward=16)
    x = torch.randn(4, 5, 3)
    recon, series, prior = model.forward_with_associations(x)
    score = model.score_batch(x)
    assert recon.shape == x.shape
    assert len(series) == len(prior) == 1
    assert score.shape == (4,)
    assert torch.isfinite(score).all()


def test_specialized_trainers_run_on_small_synthetic_data():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(12, 5, 3)).astype("float32")
    loader = DataLoader(WindowDataset(X), batch_size=4)
    cfg = TrainingConfig(epochs=1, learning_rate=1e-3, batch_size=4, patience=2, device="cpu")

    usad = USAD(n_features=3, window_size=5, hidden_dim=16, latent_dim=4)
    h1 = build_trainer("usad", usad, cfg).fit(loader, loader)
    assert len(h1["train_loss"]) == 1

    at = AnomalyTransformer(n_features=3, window_size=5, d_model=8, n_heads=2, num_layers=1, dim_feedforward=16)
    h2 = build_trainer("anomaly_transformer", at, cfg).fit(loader, loader)
    assert len(h2["train_loss"]) == 1
