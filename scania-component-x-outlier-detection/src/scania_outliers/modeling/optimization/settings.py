"""Shared experimental constants; independent of execution infrastructure."""
from scania_outliers.modeling.optimization.search_space import WINDOWS, STRIDES
MODELS = ('lstm_autoencoder','usad','anomaly_transformer','isolation_forest')
AGG = ('mean_score','median_score','max_score','p90_score','p95_score','p99_score','last_window_score','last_k_mean_score','recent_weighted_score','score_trend')
PRIMARY = 'last_window_score'
AGG_PRIMARY = PRIMARY
SEEDS = (42,123,2026)
