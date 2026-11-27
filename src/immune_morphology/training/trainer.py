"""Device-agnostic minibatch training for arbitrary PyTorch modules."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset, TensorDataset

from immune_morphology.core.entities import FloatArray

logger = logging.getLogger(__name__)

OptimizerFactory = Callable[[Iterable[nn.Parameter]], Optimizer]


@dataclass(frozen=True)
class TorchTrainingConfig:
    """Configuration for one PyTorch model fit."""

    batch_size: int = 256
    prediction_batch_size: int = 1024
    max_epochs: int = 100
    patience: int = 10
    min_delta: float = 1e-4
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.prediction_batch_size <= 0:
            raise ValueError("Training and prediction batch sizes must be positive")
        if self.max_epochs <= 0 or self.patience <= 0:
            raise ValueError("max_epochs and patience must be positive")
        if self.min_delta < 0:
            raise ValueError("min_delta must not be negative")
        if self.num_workers < 0:
            raise ValueError("num_workers must not be negative")


@dataclass(frozen=True)
class TrainingHistory:
    """Loss trajectory and selected epoch for one model fit."""

    train_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    selected_epoch: int

    @property
    def epochs_ran(self) -> int:
        return len(self.train_losses)

    @property
    def final_training_loss(self) -> float:
        return self.train_losses[-1]

    @property
    def best_validation_loss(self) -> float | None:
        if not self.validation_losses:
            return None
        return self.validation_losses[self.selected_epoch - 1]


def seed_torch(seed: int) -> None:
    """Seed model initialization and minibatch ordering."""

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TorchTrainer:
    """Train an injected module with an injected optimizer and loss function."""

    def __init__(
        self,
        config: TorchTrainingConfig,
        device: torch.device,
        optimizer_factory: OptimizerFactory,
        loss_function: nn.Module,
    ) -> None:
        self._config = config
        self._device = device
        self._optimizer_factory = optimizer_factory
        self._loss_function = loss_function

    def train(
        self,
        model: nn.Module,
        features: FloatArray,
        targets: FloatArray,
        *,
        seed: int,
        validation_features: FloatArray | None = None,
        validation_targets: FloatArray | None = None,
    ) -> TrainingHistory:
        """Fit a module and restore its best validation epoch when provided."""

        has_validation = validation_features is not None
        if has_validation != (validation_targets is not None):
            raise ValueError(
                "Validation features and targets must be supplied together"
            )
        seed_torch(seed)
        model.to(self._device)
        optimizer = self._optimizer_factory(model.parameters())
        training_loader = self._loader(features, targets, shuffle=True, seed=seed)
        validation_loader = (
            self._loader(
                validation_features,
                validation_targets,
                shuffle=False,
                seed=seed,
            )
            if validation_features is not None and validation_targets is not None
            else None
        )

        train_losses: list[float] = []
        validation_losses: list[float] = []
        best_validation_loss = float("inf")
        best_epoch = self._config.max_epochs
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        for epoch_index in range(self._config.max_epochs):
            train_loss = self._run_training_epoch(model, training_loader, optimizer)
            train_losses.append(train_loss)
            if validation_loader is None:
                logger.info(
                    "Epoch %d/%d: train_loss=%.6f",
                    epoch_index + 1,
                    self._config.max_epochs,
                    train_loss,
                )
                continue

            validation_loss = self._run_evaluation_epoch(model, validation_loader)
            validation_losses.append(validation_loss)
            logger.info(
                "Epoch %d/%d: train_loss=%.6f validation_loss=%.6f",
                epoch_index + 1,
                self._config.max_epochs,
                train_loss,
                validation_loss,
            )
            if validation_loss < best_validation_loss - self._config.min_delta:
                best_validation_loss = validation_loss
                best_epoch = epoch_index + 1
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self._config.patience:
                    logger.info("Early stopping after %d epochs", epoch_index + 1)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        elif validation_loader is not None:
            raise RuntimeError("Validation training did not produce a model state")
        else:
            best_epoch = len(train_losses)
        return TrainingHistory(
            train_losses=tuple(train_losses),
            validation_losses=tuple(validation_losses),
            selected_epoch=best_epoch,
        )

    def _loader(
        self,
        features: FloatArray,
        targets: FloatArray,
        *,
        shuffle: bool,
        seed: int,
    ) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        dataset = cast(
            Dataset[tuple[torch.Tensor, torch.Tensor]],
            TensorDataset(
                torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(targets, dtype=np.float32)),
            ),
        )
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=self._config.batch_size,
            shuffle=shuffle,
            num_workers=self._config.num_workers,
            generator=generator,
            drop_last=False,
        )

    def _run_training_epoch(
        self,
        model: nn.Module,
        loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        optimizer: Optimizer,
    ) -> float:
        model.train()
        loss_sum = 0.0
        observation_count = 0
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(self._device)
            target_batch = target_batch.to(self._device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(feature_batch)
            loss = self._loss_function(predictions, target_batch)
            loss.backward()
            optimizer.step()
            batch_size = len(feature_batch)
            loss_sum += float(loss.detach().cpu()) * batch_size
            observation_count += batch_size
        return loss_sum / observation_count

    def _run_evaluation_epoch(
        self,
        model: nn.Module,
        loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    ) -> float:
        model.eval()
        loss_sum = 0.0
        observation_count = 0
        with torch.inference_mode():
            for feature_batch, target_batch in loader:
                feature_batch = feature_batch.to(self._device)
                target_batch = target_batch.to(self._device)
                loss = self._loss_function(model(feature_batch), target_batch)
                batch_size = len(feature_batch)
                loss_sum += float(loss.detach().cpu()) * batch_size
                observation_count += batch_size
        return loss_sum / observation_count
