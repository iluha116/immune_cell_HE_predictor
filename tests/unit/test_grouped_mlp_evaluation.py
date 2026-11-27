from collections.abc import Mapping
from pathlib import Path

import numpy as np

from immune_morphology.core.entities import (
    FloatArray,
    SpotIdentifier,
    SupervisedDataset,
)
from immune_morphology.pipelines.evaluate_mlp import GroupedNeuralEvaluator


class FakeNeuralRegressor:
    def __init__(self, max_epochs: int | None) -> None:
        self._max_epochs = max_epochs
        self._mean: FloatArray | None = None
        self.validation_rows = 0
        self.training_rows = 0

    @property
    def selected_epoch(self) -> int:
        return self._max_epochs or 2

    @property
    def epochs_ran(self) -> int:
        return self._max_epochs or 3

    @property
    def final_training_loss(self) -> float:
        return 0.5

    @property
    def best_validation_loss(self) -> float | None:
        return 0.75 if self.validation_rows else None

    def fit(self, features: FloatArray, targets: FloatArray) -> None:
        self.training_rows = len(features)
        self._mean = np.asarray(targets.mean(axis=0), dtype=np.float32)

    def fit_with_validation(
        self,
        features: FloatArray,
        targets: FloatArray,
        validation_features: FloatArray,
        validation_targets: FloatArray,
    ) -> None:
        self.fit(features, targets)
        self.validation_rows = len(validation_features)

    def predict(self, features: FloatArray) -> FloatArray:
        if self._mean is None:
            raise RuntimeError("not fitted")
        return np.repeat(self._mean[None, :], len(features), axis=0)

    def save_checkpoint(
        self,
        path: Path,
        metadata: Mapping[str, object],
    ) -> None:
        raise AssertionError("No checkpoint directory was configured")


class FakeNeuralFactory:
    def __init__(self) -> None:
        self.instances: list[FakeNeuralRegressor] = []

    def create(
        self,
        *,
        seed: int,
        max_epochs: int | None = None,
    ) -> FakeNeuralRegressor:
        regressor = FakeNeuralRegressor(max_epochs)
        self.instances.append(regressor)
        return regressor


def test_grouped_neural_evaluator_uses_nested_groups_and_refits() -> None:
    features = np.arange(24, dtype=np.float32).reshape(8, 3)
    targets = np.column_stack((features[:, 0], features[:, 1])).astype(np.float32)
    groups = ("g1",) * 2 + ("g2",) * 2 + ("g3",) * 2 + ("g4",) * 2
    dataset = SupervisedDataset(
        spot_ids=tuple(
            SpotIdentifier(f"sample-{index // 2}", f"barcode-{index}")
            for index in range(8)
        ),
        group_ids=groups,
        target_names=("one", "two"),
        features=features,
        targets=targets,
        array_coordinates=np.arange(16, dtype=np.int64).reshape(8, 2),
        pixel_coordinates=np.arange(16, dtype=np.float32).reshape(8, 2),
    )
    factory = FakeNeuralFactory()

    result = GroupedNeuralEvaluator(factory, seed=42).evaluate(dataset)

    assert len(factory.instances) == 8
    assert len(result.folds) == 4
    assert all(record.outer_training_observations == 6 for record in result.folds)
    assert all(record.selection_training_observations == 4 for record in result.folds)
    assert all(record.validation_observations == 2 for record in result.folds)
    assert all(record.test_observations == 2 for record in result.folds)
    assert np.isfinite(result.predictions).all()
    assert set(result.fold_groups) == {"g1", "g2", "g3", "g4"}
