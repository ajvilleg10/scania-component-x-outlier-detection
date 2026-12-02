from __future__ import annotations

import torch
from scania_outliers.modeling.training.numerics import safe_clip_gradients, NumericalTrialError
from torch import nn
from torch.utils.data import DataLoader

from scania_outliers.modeling.training.trainer import TrainingConfig, BaseNeuralTrainer


class USADTrainer(BaseNeuralTrainer):
    strategy_name = 'usad'

    @torch.no_grad()
    def evaluate_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        n = 0
        for x, _ in loader:
            x = x.to(self.device)
            loss = self.model.score_batch(x)
            total += float(loss.sum().item())
            n += x.size(0)
        if n == 0:
            raise ValueError("Empty validation reference")
        return total / n

    def build_optimizers(self):
        enc_dec1=list(self.model.encoder.parameters())+list(self.model.decoder1.parameters())
        enc_dec2=list(self.model.encoder.parameters())+list(self.model.decoder2.parameters())
        return [torch.optim.Adam(enc_dec1,lr=self.config.learning_rate),torch.optim.Adam(enc_dec2,lr=self.config.learning_rate)]

    def train_epoch(self, train_loader, epoch, optimizers, history):
        opt1,opt2=optimizers
        enc_dec1=list(self.model.encoder.parameters())+list(self.model.decoder1.parameters())
        enc_dec2=list(self.model.encoder.parameters())+list(self.model.decoder2.parameters())
        mse=nn.MSELoss()
        epoch_loss = 0.0
        n_samples = 0
        inv_epoch = 1.0 / float(epoch)
        adv_weight = 1.0 - inv_epoch
        for x, _ in train_loader:
            x = x.to(self.device)

            opt1.zero_grad()
            w1, _, w3 = self.model.components(x)
            loss1 = inv_epoch * mse(w1, x) + adv_weight * mse(w3, x)
            if not torch.isfinite(loss1): raise NumericalTrialError("Nonfinite USAD loss1")
            loss1.backward()
            safe_clip_gradients(enc_dec1, 5.0)
            opt1.step()
            history["optimizer_steps"] += 1

            opt2.zero_grad()
            _, w2, w3 = self.model.components(x)
            loss2 = inv_epoch * mse(w2, x) - adv_weight * mse(w3, x)
            if not torch.isfinite(loss2): raise NumericalTrialError("Nonfinite USAD loss2")
            loss2.backward()
            safe_clip_gradients(enc_dec2, 5.0)
            opt2.step()
            history["optimizer_steps"] += 1

            batch_loss = 0.5 * (float(loss1.detach().item()) + float(loss2.detach().item()))
            epoch_loss += batch_loss * x.size(0)
            n_samples += x.size(0)

        if n_samples == 0:
            raise ValueError("Empty training reference")
        train_loss = epoch_loss / n_samples
        return train_loss

def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return torch.sum(p * (torch.log(p) - torch.log(q)), dim=-1)


def _association_losses(series_list, prior_list) -> tuple[torch.Tensor, torch.Tensor]:
    series_loss = 0.0
    prior_loss = 0.0
    for series, prior in zip(series_list, prior_list):
        prior = prior / (prior.sum(dim=-1, keepdim=True) + 1e-8)
        series_loss = series_loss + torch.mean(_kl(series, prior.detach()) + _kl(prior.detach(), series))
        prior_loss = prior_loss + torch.mean(_kl(prior, series.detach()) + _kl(series.detach(), prior))
    n_layers = max(len(series_list), 1)
    return series_loss / n_layers, prior_loss / n_layers


class AnomalyTransformerTrainer(BaseNeuralTrainer):
    strategy_name = 'anomaly_transformer'

    @torch.no_grad()
    def evaluate_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        n = 0
        for x, _ in loader:
            x = x.to(self.device)
            per_sample = self.model.score_batch(x)
            total += float(per_sample.sum().item())
            n += x.size(0)
        if n == 0:
            raise ValueError("Empty validation reference")
        return total / n

    def build_optimizers(self):
        return [torch.optim.Adam(self.model.parameters(),lr=self.config.learning_rate)]

    def train_epoch(self, train_loader, epoch, optimizers, history):
        optimizer,=optimizers
        mse=nn.MSELoss()
        lam=float(getattr(self.model,'association_lambda',3.0))
        epoch_loss = 0.0
        n_samples = 0
        for x, _ in train_loader:
            x = x.to(self.device)
            optimizer.zero_grad()
            recon, series_list, prior_list = self.model.forward_with_associations(x)
            rec_loss = mse(recon, x)
            series_loss, prior_loss = _association_losses(series_list, prior_list)
            loss_min = rec_loss - lam * series_loss
            loss_max = rec_loss + lam * prior_loss
            if not (torch.isfinite(loss_min) and torch.isfinite(loss_max)): raise NumericalTrialError("Nonfinite minimax loss")
            loss_min.backward(retain_graph=True)
            loss_max.backward()
            safe_clip_gradients(self.model.parameters(), 5.0)
            optimizer.step()
            history["optimizer_steps"] += 1
            epoch_loss += float(rec_loss.detach().item()) * x.size(0)
            n_samples += x.size(0)

        if n_samples == 0:
            raise ValueError("Empty training reference")
        train_loss = epoch_loss / n_samples
        return train_loss

def build_trainer(model_name: str, model: nn.Module, config: TrainingConfig):
    strategy = getattr(model, "training_strategy", "autoencoder")
    if strategy == "usad":
        return USADTrainer(model, config)
    if strategy == "anomaly_transformer":
        return AnomalyTransformerTrainer(model, config)
    from scania_outliers.modeling.training.trainer import AutoencoderTrainer
    return AutoencoderTrainer(model, config)
