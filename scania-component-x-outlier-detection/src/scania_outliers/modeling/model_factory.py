from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

from scania_outliers.modeling.models.autoencoders import (
    LSTMAutoencoder,
)
from scania_outliers.modeling.models.outlier_detectors import AnomalyTransformer, USAD


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    role: str = "primary"


class ModelFactory:
    """Factory for the neural detectors."""

    SUPPORTED = {
        "lstm_autoencoder": ModelSpec("lstm_autoencoder", "Recurrent reconstruction baseline."),
        "usad": ModelSpec("usad", "USAD adversarial reconstruction detector."),
        "anomaly_transformer": ModelSpec("anomaly_transformer", "Association-discrepancy Transformer detector."),
    }
    PRIMARY = ("lstm_autoencoder", "usad", "anomaly_transformer")

    @classmethod
    def canonical_name(cls, model_name: str) -> str:
        return model_name

    @classmethod
    def create(cls, model_name: str, n_features: int, window_size: int, config: dict[str, Any]) -> nn.Module:
        model_name = cls.canonical_name(model_name)
        if model_name not in cls.SUPPORTED:
            raise ValueError(f"Unsupported model '{model_name}'. Valid: {list(cls.SUPPORTED)}")

        modeling = config.get("modeling", {})
        hidden_dim = int(modeling.get("hidden_dim", 128))
        latent_dim = int(modeling.get("latent_dim", 64))

        if model_name == "lstm_autoencoder":
            cfg = modeling.get("lstm_autoencoder", {})
            return LSTMAutoencoder(
                n_features=n_features,
                hidden_dim=int(cfg.get("hidden_dim", hidden_dim)),
                latent_dim=int(cfg.get("latent_dim", latent_dim)),
                num_layers=int(cfg.get("num_layers", 1)),
                dropout=float(cfg.get("dropout", modeling.get("dropout", 0.0))),
            )

        if model_name == "usad":
            cfg = modeling.get("usad", {})
            return USAD(
                n_features=n_features,
                window_size=window_size,
                hidden_dim=int(cfg.get("hidden_dim", 256)),
                latent_dim=int(cfg.get("latent_dim", latent_dim)),
                dropout=float(cfg.get("dropout", 0.1)),
                alpha=float(cfg.get("alpha", 0.5)),
            )

        if model_name == "anomaly_transformer":
            cfg = modeling.get("anomaly_transformer", {})
            return AnomalyTransformer(
                n_features=n_features,
                window_size=window_size,
                d_model=int(cfg.get("d_model", 64)),
                n_heads=int(cfg.get("n_heads", 4)),
                num_layers=int(cfg.get("num_layers", 2)),
                dim_feedforward=int(cfg.get("dim_feedforward", 128)),
                dropout=float(cfg.get("dropout", 0.1)),
                association_lambda=float(cfg.get("association_lambda", 3.0)),
            )

        raise ValueError(model_name)

    @classmethod
    def resolve_requested_models(cls, requested: str, config: dict[str, Any]) -> list[str]:
        requested = cls.canonical_name(requested)
        if requested == "all":
            configured = config.get("modeling", {}).get("models", list(cls.PRIMARY))
            resolved: list[str] = []
            for model_name in configured:
                canonical = cls.canonical_name(model_name)
                if canonical in cls.SUPPORTED and canonical not in resolved:
                    resolved.append(canonical)
            return resolved
        if requested not in cls.SUPPORTED:
            raise ValueError(f"Unsupported model '{requested}'. Valid: all or {list(cls.SUPPORTED)}")
        return [requested]
