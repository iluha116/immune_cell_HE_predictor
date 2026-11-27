"""Framework adapter for training arbitrary PyTorch regression modules."""

import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from immune_morphology.core.entities import FloatArray
from immune_morphology.training.trainer import (
    TorchTrainer,
    TorchTrainingConfig,
    TrainingHistory,
    seed_torch,
)

ModuleFactory = Callable[[], nn.Module]


class TorchRegressor:
    """Standardized minibatch regression for an injected PyTorch module."""

    def __init__(
        self,
        module_factory: ModuleFactory,
        training_config: TorchTrainingConfig,
        device: torch.device,
        *,
        learning_rate: float,
        weight_decay: float,
        seed: int,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay must not be negative")
        self._module_factory = module_factory
        self._training_config = training_config
        self._device = device
        self._learning_rate = learning_rate
        self._weight_decay = weight_decay
        self._seed = seed
        self._model: nn.Module | None = None
        self._history: TrainingHistory | None = None
        self._feature_mean: FloatArray | None = None
        self._feature_scale: FloatArray | None = None
        self._target_mean: FloatArray | None = None
        self._target_scale: FloatArray | None = None

    @property
    def selected_epoch(self) -> int:
        return self._require_history().selected_epoch

    @property
    def epochs_ran(self) -> int:
        return self._require_history().epochs_ran

    @property
    def final_training_loss(self) -> float:
        return self._require_history().final_training_loss

    @property
    def best_validation_loss(self) -> float | None:
        return self._require_history().best_validation_loss

    def fit(self, features: FloatArray, targets: FloatArray) -> None:
        """Fit for the configured number of epochs using all supplied rows."""

        self._validate_arrays(features, targets)
        scaled_features, scaled_targets = self._fit_scalers(features, targets)
        self._initialize_model()
        self._history = self._trainer().train(
            self._require_model(),
            scaled_features,
            scaled_targets,
            seed=self._seed,
        )

    def fit_with_validation(
        self,
        features: FloatArray,
        targets: FloatArray,
        validation_features: FloatArray,
        validation_targets: FloatArray,
    ) -> None:
        """Fit with early stopping using explicitly supplied validation rows."""

        self._validate_arrays(features, targets)
        self._validate_arrays(validation_features, validation_targets)
        if features.shape[1] != validation_features.shape[1]:
            raise ValueError("Training and validation feature dimensions differ")
        if targets.shape[1] != validation_targets.shape[1]:
            raise ValueError("Training and validation target dimensions differ")
        scaled_features, scaled_targets = self._fit_scalers(features, targets)
        scaled_validation_features = self._scale_features(validation_features)
        scaled_validation_targets = self._scale_targets(validation_targets)
        self._initialize_model()
        self._history = self._trainer().train(
            self._require_model(),
            scaled_features,
            scaled_targets,
            seed=self._seed,
            validation_features=scaled_validation_features,
            validation_targets=scaled_validation_targets,
        )

    def predict(self, features: FloatArray) -> FloatArray:
        """Predict in bounded batches and return values in original target units."""

        model = self._require_model()
        if features.ndim != 2 or not np.isfinite(features).all():
            raise ValueError(
                "Prediction features must be a finite two-dimensional array"
            )
        scaled_features = self._scale_features(features)
        predictions: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for start in range(
                0,
                len(scaled_features),
                self._training_config.prediction_batch_size,
            ):
                end = start + self._training_config.prediction_batch_size
                tensor = torch.from_numpy(
                    np.ascontiguousarray(scaled_features[start:end], dtype=np.float32)
                ).to(self._device)
                predictions.append(model(tensor).detach().cpu().numpy())
        if not predictions:
            raise ValueError("Cannot predict an empty feature matrix")
        scaled_predictions = np.concatenate(predictions, axis=0)
        target_mean, target_scale = self._require_target_scaler()
        return np.asarray(
            scaled_predictions * target_scale + target_mean,
            dtype=np.float32,
        )

    def save_checkpoint(
        self,
        path: Path,
        metadata: Mapping[str, object],
    ) -> None:
        """Atomically save model weights, scalers, and experiment metadata."""

        model = self._require_model()
        feature_mean, feature_scale = self._require_feature_scaler()
        target_mean, target_scale = self._require_target_scaler()
        history = self._require_history()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "feature_mean": feature_mean,
            "feature_scale": feature_scale,
            "target_mean": target_mean,
            "target_scale": target_scale,
            "training_config": asdict(self._training_config),
            "selected_epoch": history.selected_epoch,
            "seed": self._seed,
            "metadata": dict(metadata),
        }
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    def _trainer(self) -> TorchTrainer:
        return TorchTrainer(
            config=self._training_config,
            device=self._device,
            optimizer_factory=lambda parameters: AdamW(
                parameters,
                lr=self._learning_rate,
                weight_decay=self._weight_decay,
            ),
            loss_function=nn.MSELoss(),
        )

    def _initialize_model(self) -> None:
        seed_torch(self._seed)
        self._model = self._module_factory()

    def _fit_scalers(
        self,
        features: FloatArray,
        targets: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        self._feature_mean = np.asarray(features.mean(axis=0), dtype=np.float32)
        self._feature_scale = self._safe_scale(features)
        self._target_mean = np.asarray(targets.mean(axis=0), dtype=np.float32)
        self._target_scale = self._safe_scale(targets)
        return self._scale_features(features), self._scale_targets(targets)

    @staticmethod
    def _safe_scale(values: FloatArray) -> FloatArray:
        scale = np.asarray(values.std(axis=0), dtype=np.float32)
        scale[scale < 1e-8] = 1.0
        return scale

    def _scale_features(self, features: FloatArray) -> FloatArray:
        mean, scale = self._require_feature_scaler()
        if features.shape[1] != len(mean):
            raise ValueError("Feature dimension differs from fitted model")
        return np.asarray((features - mean) / scale, dtype=np.float32)

    def _scale_targets(self, targets: FloatArray) -> FloatArray:
        mean, scale = self._require_target_scaler()
        return np.asarray((targets - mean) / scale, dtype=np.float32)

    @staticmethod
    def _validate_arrays(features: FloatArray, targets: FloatArray) -> None:
        if features.ndim != 2 or targets.ndim != 2:
            raise ValueError("Features and targets must be two-dimensional")
        if len(features) == 0 or len(features) != len(targets):
            raise ValueError("Features and targets must contain corresponding rows")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("Features and targets must contain finite values")

    def _require_model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("Regressor has not been fitted")
        return self._model

    def _require_history(self) -> TrainingHistory:
        if self._history is None:
            raise RuntimeError("Regressor has not been fitted")
        return self._history

    def _require_feature_scaler(self) -> tuple[FloatArray, FloatArray]:
        if self._feature_mean is None or self._feature_scale is None:
            raise RuntimeError("Feature scaler has not been fitted")
        return self._feature_mean, self._feature_scale

    def _require_target_scaler(self) -> tuple[FloatArray, FloatArray]:
        if self._target_mean is None or self._target_scale is None:
            raise RuntimeError("Target scaler has not been fitted")
        return self._target_mean, self._target_scale


class TorchRegressorFactory:
    """Create independent TorchRegressor instances for grouped evaluation."""

    def __init__(
        self,
        module_factory: ModuleFactory,
        training_config: TorchTrainingConfig,
        device: torch.device,
        *,
        learning_rate: float,
        weight_decay: float,
    ) -> None:
        self._module_factory = module_factory
        self._training_config = training_config
        self._device = device
        self._learning_rate = learning_rate
        self._weight_decay = weight_decay

    def create(
        self,
        *,
        seed: int,
        max_epochs: int | None = None,
    ) -> TorchRegressor:
        config = (
            replace(self._training_config, max_epochs=max_epochs)
            if max_epochs is not None
            else self._training_config
        )
        return TorchRegressor(
            module_factory=self._module_factory,
            training_config=config,
            device=self._device,
            learning_rate=self._learning_rate,
            weight_decay=self._weight_decay,
            seed=seed,
        )
