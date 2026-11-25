from scania_outliers.modeling.model_factory import ModelFactory


def test_model_factory_resolves_primary_v4_models():
    cfg = {"modeling": {"models": ["lstm_autoencoder", "usad", "anomaly_transformer"]}}
    assert ModelFactory.resolve_requested_models("all", cfg) == [
        "lstm_autoencoder",
        "usad",
        "anomaly_transformer",
    ]


def test_reject_retired_models():
    import pytest
    with pytest.raises(ValueError): ModelFactory.resolve_requested_models('cnn_lstm_autoencoder',{})


def test_model_factory_creates_primary_models():
    cfg = {
        "modeling": {
            "hidden_dim": 8,
            "latent_dim": 4,
            "usad": {"hidden_dim": 16, "latent_dim": 4},
            "anomaly_transformer": {"d_model": 8, "n_heads": 2, "num_layers": 1, "dim_feedforward": 16},
        }
    }
    for name in ["lstm_autoencoder", "usad", "anomaly_transformer"]:
        model = ModelFactory.create(name, n_features=3, window_size=5, config=cfg)
        assert model is not None
