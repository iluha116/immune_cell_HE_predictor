"""Nested group-aware evaluation for trainable neural regressors."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

from immune_morphology.core.entities import FloatArray, SupervisedDataset
from immune_morphology.core.interfaces import EpochSelectingRegressorFactory
from immune_morphology.pipelines.evaluate_regression import (
    MetricRecord,
    metric_records,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NeuralFoldRecord:
    """Training and split audit information for one outer fold."""

    held_out_group: str
    validation_group: str
    seed: int
    outer_training_observations: int
    selection_training_observations: int
    validation_observations: int
    test_observations: int
    selected_epoch: int
    selection_epochs_ran: int
    selection_training_loss: float
    selection_validation_loss: float
    final_training_loss: float


@dataclass(frozen=True)
class GroupedNeuralEvaluationResult:
    """Out-of-group neural predictions and training diagnostics."""

    fold_groups: tuple[str, ...]
    predictions: FloatArray
    mean_predictions: FloatArray
    metrics: tuple[MetricRecord, ...]
    folds: tuple[NeuralFoldRecord, ...]


class GroupedNeuralEvaluator:
    """Select epochs on an inner group and refit on every outer-training group."""

    def __init__(
        self,
        regressor_factory: EpochSelectingRegressorFactory,
        *,
        seed: int,
        model_name: str = "mlp",
        checkpoint_dir: Path | None = None,
        checkpoint_metadata: Mapping[str, object] | None = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must not be empty")
        self._regressor_factory = regressor_factory
        self._seed = seed
        self._model_name = model_name
        self._checkpoint_dir = checkpoint_dir
        self._checkpoint_metadata = dict(checkpoint_metadata or {})

    def evaluate(self, dataset: SupervisedDataset) -> GroupedNeuralEvaluationResult:
        """Generate one prediction per spot without outer-group leakage."""

        unique_groups = tuple(dict.fromkeys(dataset.group_ids))
        if len(unique_groups) < 3:
            raise ValueError("Nested grouped evaluation requires at least three groups")
        group_array = np.asarray(dataset.group_ids, dtype=object)
        predictions = np.empty_like(dataset.targets, dtype=np.float32)
        mean_predictions = np.empty_like(dataset.targets, dtype=np.float32)
        fold_groups = [""] * len(dataset.spot_ids)
        fold_records: list[NeuralFoldRecord] = []

        for fold_index, held_out_group in enumerate(unique_groups):
            outer_training_groups = tuple(
                group for group in unique_groups if group != held_out_group
            )
            validation_group = outer_training_groups[
                fold_index % len(outer_training_groups)
            ]
            test_mask = group_array == held_out_group
            outer_training_mask = ~test_mask
            validation_mask = group_array == validation_group
            selection_training_mask = outer_training_mask & ~validation_mask
            fold_seed = self._seed + fold_index
            logger.info(
                "Fold %d/%d: held_out=%s validation=%s outer_train=%d test=%d",
                fold_index + 1,
                len(unique_groups),
                held_out_group,
                validation_group,
                int(np.sum(outer_training_mask)),
                int(np.sum(test_mask)),
            )

            selection_regressor = self._regressor_factory.create(seed=fold_seed)
            selection_regressor.fit_with_validation(
                dataset.features[selection_training_mask],
                dataset.targets[selection_training_mask],
                dataset.features[validation_mask],
                dataset.targets[validation_mask],
            )
            selected_epoch = selection_regressor.selected_epoch
            validation_loss = selection_regressor.best_validation_loss
            if validation_loss is None:
                raise RuntimeError("Epoch-selection fit did not report validation loss")

            final_regressor = self._regressor_factory.create(
                seed=fold_seed,
                max_epochs=selected_epoch,
            )
            final_regressor.fit(
                dataset.features[outer_training_mask],
                dataset.targets[outer_training_mask],
            )
            predictions[test_mask] = final_regressor.predict(
                dataset.features[test_mask]
            )
            training_mean = dataset.targets[outer_training_mask].mean(
                axis=0,
                dtype=np.float64,
            )
            mean_predictions[test_mask] = np.asarray(
                training_mean,
                dtype=np.float32,
            )
            for row_index in np.flatnonzero(test_mask):
                fold_groups[int(row_index)] = held_out_group

            if self._checkpoint_dir is not None:
                checkpoint_name = quote(held_out_group, safe="-_.")
                final_regressor.save_checkpoint(
                    self._checkpoint_dir / f"held_out_{checkpoint_name}.pt",
                    {
                        **self._checkpoint_metadata,
                        "held_out_group": held_out_group,
                        "validation_group": validation_group,
                        "target_names": dataset.target_names,
                    },
                )
            fold_records.append(
                NeuralFoldRecord(
                    held_out_group=held_out_group,
                    validation_group=validation_group,
                    seed=fold_seed,
                    outer_training_observations=int(np.sum(outer_training_mask)),
                    selection_training_observations=int(
                        np.sum(selection_training_mask)
                    ),
                    validation_observations=int(np.sum(validation_mask)),
                    test_observations=int(np.sum(test_mask)),
                    selected_epoch=selected_epoch,
                    selection_epochs_ran=selection_regressor.epochs_ran,
                    selection_training_loss=selection_regressor.final_training_loss,
                    selection_validation_loss=validation_loss,
                    final_training_loss=final_regressor.final_training_loss,
                )
            )

        fold_group_tuple = tuple(fold_groups)
        return GroupedNeuralEvaluationResult(
            fold_groups=fold_group_tuple,
            predictions=predictions,
            mean_predictions=mean_predictions,
            metrics=metric_records(
                dataset,
                fold_group_tuple,
                predictions,
                mean_predictions,
                self._model_name,
            ),
            folds=tuple(fold_records),
        )
