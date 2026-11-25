from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class USAD(nn.Module):
    """USAD-style unsupervised detector for fixed-length multivariate windows.

    The window is flattened only inside the model; temporal order is preserved by
    the deterministic flattening layout. Training uses the two-decoder adversarial
    reconstruction objective from Audibert et al. (2020).
    """

    training_strategy = "usad"
    scoring_strategy = "usad"

    def __init__(
        self,
        n_features: int,
        window_size: int,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        dropout: float = 0.1,
        alpha: float = 0.5,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.window_size = int(window_size)
        self.input_dim = self.n_features * self.window_size
        self.alpha = float(alpha)

        hidden_2 = max(latent_dim * 2, hidden_dim // 2)
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, latent_dim),
        )
        self.decoder1 = nn.Sequential(
            nn.Linear(latent_dim, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.input_dim),
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(latent_dim, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.input_dim),
        )

    def _flat(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), -1)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), self.window_size, self.n_features)

    def components(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = self._flat(x)
        z = self.encoder(flat)
        w1_flat = self.decoder1(z)
        w2_flat = self.decoder2(z)
        z_w1 = self.encoder(w1_flat)
        w3_flat = self.decoder2(z_w1)
        return self._reshape(w1_flat), self._reshape(w2_flat), self._reshape(w3_flat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1, _, _ = self.components(x)
        return w1

    @torch.no_grad()
    def score_batch(self, x: torch.Tensor) -> torch.Tensor:
        w1, _, w3 = self.components(x)
        e1 = torch.mean((x - w1) ** 2, dim=(1, 2))
        e3 = torch.mean((x - w3) ** 2, dim=(1, 2))
        return self.alpha * e1 + (1.0 - self.alpha) * e3


class AnomalyAttention(nn.Module):
    """Anomaly-Attention block exposing series and Gaussian prior associations."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        return x.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _ = x.shape
        q = self._split(self.q_proj(x))
        k = self._split(self.k_proj(x))
        v = self._split(self.v_proj(x))

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        series = torch.softmax(logits, dim=-1)
        series_drop = self.dropout(series)

        positions = torch.arange(l, device=x.device, dtype=x.dtype)
        distance = (positions[None, :] - positions[:, None]).abs().view(1, 1, l, l)
        sigma = F.softplus(self.sigma_proj(x)).transpose(1, 2).unsqueeze(-1) + 1e-4
        prior = torch.exp(-(distance ** 2) / (2.0 * sigma ** 2)) / (math.sqrt(2.0 * math.pi) * sigma)
        prior = prior / (prior.sum(dim=-1, keepdim=True) + 1e-8)

        context = torch.matmul(series_drop, v)
        context = context.transpose(1, 2).contiguous().view(b, l, self.d_model)
        return self.out_proj(context), series, prior


class AnomalyTransformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.attn = AnomalyAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, series, prior = self.attn(x)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x, series, prior


class AnomalyTransformer(nn.Module):
    """Resource-conscious Anomaly Transformer for SCANIA windows.

    It preserves the method's defining elements: series association, Gaussian prior
    association, association discrepancy, minimax training and discrepancy-weighted
    reconstruction scoring. The evaluation remains window/vehicle level to respect the
    SCANIA label granularity rather than applying point-adjustment heuristics.
    """

    training_strategy = "anomaly_transformer"
    scoring_strategy = "anomaly_transformer"

    def __init__(
        self,
        n_features: int,
        window_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        association_lambda: float = 3.0,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.association_lambda = float(association_lambda)
        self.input_projection = nn.Linear(n_features, d_model)
        from scania_outliers.modeling.models.autoencoders import PositionalEncoding
        self.position = PositionalEncoding(d_model, max_len=window_size)
        self.layers = nn.ModuleList(
            [AnomalyTransformerLayer(d_model, n_heads, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.output_projection = nn.Linear(d_model, n_features)

    def forward_with_associations(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        z = self.position(self.input_projection(x))
        series_list: list[torch.Tensor] = []
        prior_list: list[torch.Tensor] = []
        for layer in self.layers:
            z, series, prior = layer(z)
            series_list.append(series)
            prior_list.append(prior)
        return self.output_projection(z), series_list, prior_list

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recon, _, _ = self.forward_with_associations(x)
        return recon

    @staticmethod
    def _sym_kl_per_position(series: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        s = series.clamp_min(eps)
        p = prior.clamp_min(eps)
        kl_sp = torch.sum(s * (torch.log(s) - torch.log(p)), dim=-1)
        kl_ps = torch.sum(p * (torch.log(p) - torch.log(s)), dim=-1)
        return (kl_sp + kl_ps).mean(dim=1)  # batch, time

    def association_discrepancy(
        self, series_list: list[torch.Tensor], prior_list: list[torch.Tensor]
    ) -> torch.Tensor:
        terms = [self._sym_kl_per_position(s, p) for s, p in zip(series_list, prior_list)]
        return torch.stack(terms, dim=0).mean(dim=0)

    @torch.no_grad()
    def score_batch(self, x: torch.Tensor) -> torch.Tensor:
        recon, series_list, prior_list = self.forward_with_associations(x)
        rec_per_t = torch.mean((x - recon) ** 2, dim=-1)
        discrepancy = self.association_discrepancy(series_list, prior_list)
        weights = torch.softmax(-discrepancy, dim=-1)
        return torch.sum(weights * rec_per_t, dim=-1)
