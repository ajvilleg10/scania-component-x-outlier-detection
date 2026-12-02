from __future__ import annotations

from abc import ABC, abstractmethod
import math
import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
from scania_outliers.modeling.training.numerics import safe_clip_gradients, NumericalTrialError
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from scania_outliers.modeling.training import checkpoint


@dataclass
class TrainingConfig:
    epochs: int = 50
    learning_rate: float = 1e-3
    batch_size: int = 128
    patience: int = 5
    min_delta: float = 0.0
    restore_best_weights: bool = True
    device: str = "auto"
    checkpoint_path: str | None = None
    checkpoint_identity: str | None = None
    loss: str = "mse"
    epoch_callback: Callable[[int, float], None] | None = None


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BaseNeuralTrainer(ABC):
    """Template method: subclasses implement the algorithm, not the lifecycle."""
    strategy_name = None

    def __init__(self, model: nn.Module, config: TrainingConfig):
        self.model = model
        self.config = config
        self.device = resolve_device(config.device)
        self.model.to(self.device)

    @abstractmethod
    def build_optimizers(self): ...

    @abstractmethod
    def train_epoch(self, train_loader, epoch, optimizers, history): ...

    @abstractmethod
    def evaluate_loss(self, loader): ...

    def fit(self, train_loader, val_loader=None):
        optimizers = self.build_optimizers()
        history = dict(train_loss=[], val_loss=[], training_time_seconds=0.0,
                       best_epoch=None, stopped_epoch=None, best_val_loss=None,
                       early_stopping_triggered=False, optimizer_steps=0)
        if self.strategy_name is not None:
            history['strategy'] = self.strategy_name
        best_state = copy.deepcopy(self.model.state_dict())
        start = time.time()
        first,history,best_val,best_state,patience_counter,elapsed = checkpoint.restore(
            self.config,self.model,optimizers,train_loader,val_loader,history,best_state)
        for epoch in range(first,self.config.epochs+1):
            self.model.train()
            train_loss=self.train_epoch(train_loader,epoch,optimizers,history)
            if not math.isfinite(train_loss): raise NumericalTrialError('Nonfinite epoch loss')
            if any(not torch.isfinite(param).all().item() for param in self.model.parameters()): raise NumericalTrialError('Nonfinite model parameters')
            history['train_loss'].append(train_loss)
            if val_loader is not None:
                val_loss = self.evaluate_loss(val_loader)
                if not math.isfinite(val_loss): raise NumericalTrialError('Nonfinite validation loss')
                if self.config.epoch_callback is not None:
                    self.config.epoch_callback(epoch,val_loss)
                history['val_loss'].append(val_loss)
                if val_loss < best_val - float(self.config.min_delta):
                    best_val=val_loss; best_state=copy.deepcopy(self.model.state_dict())
                    history['best_epoch']=epoch; history['best_val_loss']=val_loss
                    patience_counter=0
                else:
                    patience_counter+=1
                if patience_counter>=self.config.patience:
                    history['early_stopping_triggered']=True; history['stopped_epoch']=epoch
            checkpoint.save(self.config,self.model,optimizers,train_loader,val_loader,epoch,history,best_val,best_state,patience_counter,elapsed+time.time()-start)
            if history['early_stopping_triggered']: break
            message=f"Epoch {epoch:03d} | train_loss={history['train_loss'][-1]:.6f}"
            if val_loader is not None: message+=f" | val_loss={history['val_loss'][-1]:.6f}"
            print(message)
        if history['stopped_epoch'] is None: history['stopped_epoch']=len(history['train_loss'])
        history['training_time_seconds']=round(elapsed+time.time()-start,3)
        if val_loader is not None and self.config.restore_best_weights:
            self.model.load_state_dict(best_state)
        return history

    def save(self, path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(self.model.state_dict(),path)


class AutoencoderTrainer(BaseNeuralTrainer):
    """Reconstruction trainer; MSE or Huber loss."""
    def build_optimizers(self):
        return [torch.optim.Adam(self.model.parameters(),lr=self.config.learning_rate)]

    def train_epoch(self, train_loader, epoch, optimizers, history):
        optimizer,=optimizers
        criterion=nn.HuberLoss(delta=1.) if self.config.loss=='huber' else nn.MSELoss()
        train_loss = 0.0

        for x, target in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            x = x.to(self.device)
            target = target.to(self.device)

            optimizer.zero_grad()
            reconstructed = self.model(x)
            loss = criterion(reconstructed, target)
            if not torch.isfinite(loss): raise NumericalTrialError("Nonfinite training loss")
            loss.backward()
            safe_clip_gradients(self.model.parameters(), 5.0, recover_overflow=False)
            optimizer.step()
            history["optimizer_steps"] += 1

            train_loss += loss.item() * x.size(0)

        if len(train_loader.dataset) == 0:
            raise ValueError("Empty training reference")
        train_loss /= len(train_loader.dataset)
        return train_loss

    @torch.no_grad()
    def evaluate_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        criterion = nn.HuberLoss(delta=1.,reduction="sum") if self.config.loss=="huber" else nn.MSELoss(reduction="sum")
        total = 0.0
        n = 0

        for x, target in loader:
            x = x.to(self.device)
            target = target.to(self.device)
            reconstructed = self.model(x)
            total += criterion(reconstructed, target).item()
            n += x.numel()

        if n == 0:
            raise ValueError("Empty validation reference")
        return total / n

