from pathlib import Path

import numpy as np
import torch
from torch import nn

from immune_morphology.models.torch_regressor import TorchRegressorFactory
from immune_morphology.training.trainer import TorchTrainingConfig


def test_torch_regressor_trains_predicts_and_saves_checkpoint(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(96, 3)).astype(np.float32)
    weights = np.asarray(
        [[0.5, -0.2], [0.3, 0.7], [-0.4, 0.1]],
        dtype=np.float32,
    )
    targets = np.asarray(features @ weights + [0.2, -0.1], dtype=np.float32)
    factory = TorchRegressorFactory(
        module_factory=lambda: nn.Sequential(
            nn.Linear(3, 12),
            nn.GELU(),
            nn.Linear(12, 2),
        ),
        training_config=TorchTrainingConfig(
            batch_size=16,
            prediction_batch_size=32,
            max_epochs=30,
            patience=5,
            min_delta=1e-5,
        ),
        device=torch.device("cpu"),
        learning_rate=0.01,
        weight_decay=0.0,
    )
    regressor = factory.create(seed=11)

    regressor.fit_with_validation(
        features[:72],
        targets[:72],
        features[72:],
        targets[72:],
    )
    predictions = regressor.predict(features[72:])
    checkpoint_path = tmp_path / "fold.pt"
    regressor.save_checkpoint(checkpoint_path, {"fold": "test"})

    assert predictions.shape == (24, 2)
    assert np.isfinite(predictions).all()
    assert np.mean((predictions - targets[72:]) ** 2) < 0.1
    assert 1 <= regressor.selected_epoch <= 30
    assert regressor.best_validation_loss is not None
    assert checkpoint_path.is_file()


def test_torch_regressor_refits_for_selected_epoch_count() -> None:
    features = np.arange(24, dtype=np.float32).reshape(8, 3)
    targets = np.arange(16, dtype=np.float32).reshape(8, 2)
    factory = TorchRegressorFactory(
        module_factory=lambda: nn.Linear(3, 2),
        training_config=TorchTrainingConfig(max_epochs=10, patience=2),
        device=torch.device("cpu"),
        learning_rate=0.001,
        weight_decay=0.0,
    )
    regressor = factory.create(seed=3, max_epochs=2)

    regressor.fit(features, targets)

    assert regressor.selected_epoch == 2
    assert regressor.epochs_ran == 2
