"""Leakage-safe leave-one-group-out regression evaluation."""

from dataclasses import dataclass

import numpy as np

from immune_morphology.core.entities import FloatArray, SupervisedDataset
from immune_morphology.core.interfaces import RegressorFactory
from immune_morphology.evaluation.metrics import regression_metrics


@dataclass(frozen=True)
class MetricRecord:
    """One model/target metric record for one held-out spatial sample."""

    fold_group: str
    sample_id: str
    model: str
    target_name: str
    observation_count: int
    pearson: float
    spearman: float
    r2: float
    rmse: float


@dataclass(frozen=True)
class GroupedEvaluationResult:
    """Out-of-group predictions and within-slide metric records."""

    fold_groups: tuple[str, ...]
    predictions: FloatArray
    mean_predictions: FloatArray
    metrics: tuple[MetricRecord, ...]


class GroupedRegressionEvaluator:
    """Evaluate fresh models with leave-one-biological-group-out folds."""

    def __init__(
        self,
        regressor_factory: RegressorFactory,
        model_name: str = "ridge",
    ) -> None:
        if not model_name:
            raise ValueError("model_name must not be empty")
        self._regressor_factory = regressor_factory
        self._model_name = model_name

    def evaluate(self, dataset: SupervisedDataset) -> GroupedEvaluationResult:
        """Fit all transforms on outer-training groups and predict each held-out group."""

        unique_groups = tuple(dict.fromkeys(dataset.group_ids))
        if len(unique_groups) < 3:
            raise ValueError("Grouped evaluation requires at least three groups")
        group_array = np.asarray(dataset.group_ids, dtype=object)
        predictions = np.empty_like(dataset.targets, dtype=np.float32)
        mean_predictions = np.empty_like(dataset.targets, dtype=np.float32)
        fold_groups = [""] * len(dataset.spot_ids)

        for held_out_group in unique_groups:
            test_mask = group_array == held_out_group
            train_mask = ~test_mask
            if not np.any(test_mask) or not np.any(train_mask):
                raise ValueError(f"Invalid split for held-out group {held_out_group}")

            training_targets = dataset.targets[train_mask]
            target_mean = training_targets.mean(axis=0, dtype=np.float64)
            target_scale = training_targets.std(axis=0, dtype=np.float64)
            target_scale[target_scale == 0] = 1.0
            scaled_training_targets = np.asarray(
                (training_targets - target_mean) / target_scale,
                dtype=np.float32,
            )

            regressor = self._regressor_factory.create()
            regressor.fit(dataset.features[train_mask], scaled_training_targets)
            scaled_predictions = regressor.predict(dataset.features[test_mask])
            predictions[test_mask] = np.asarray(
                scaled_predictions * target_scale + target_mean,
                dtype=np.float32,
            )
            mean_predictions[test_mask] = np.asarray(target_mean, dtype=np.float32)
            for row_index in np.flatnonzero(test_mask):
                fold_groups[int(row_index)] = held_out_group

        records = metric_records(
            dataset,
            tuple(fold_groups),
            predictions,
            mean_predictions,
            self._model_name,
        )
        return GroupedEvaluationResult(
            fold_groups=tuple(fold_groups),
            predictions=predictions,
            mean_predictions=mean_predictions,
            metrics=records,
        )


def metric_records(
    dataset: SupervisedDataset,
    fold_groups: tuple[str, ...],
    predictions: FloatArray,
    mean_predictions: FloatArray,
    model_name: str,
) -> tuple[MetricRecord, ...]:
    """Calculate within-slide metrics for predictions from grouped evaluation."""

    if len(fold_groups) != len(dataset.spot_ids):
        raise ValueError("Fold-group count does not match dataset rows")
    if predictions.shape != dataset.targets.shape:
        raise ValueError("Prediction shape does not match targets")
    if mean_predictions.shape != dataset.targets.shape:
        raise ValueError("Mean-baseline shape does not match targets")
    records: list[MetricRecord] = []
    sample_ids = tuple(dict.fromkeys(spot_id.sample_id for spot_id in dataset.spot_ids))
    spot_sample_array = np.asarray(
        [spot_id.sample_id for spot_id in dataset.spot_ids],
        dtype=object,
    )
    fold_group_array = np.asarray(fold_groups, dtype=object)
    for sample_id in sample_ids:
        sample_mask = spot_sample_array == sample_id
        sample_fold_groups = set(fold_group_array[sample_mask])
        if len(sample_fold_groups) != 1:
            raise ValueError(f"Sample {sample_id} spans multiple evaluation folds")
        fold_group = str(next(iter(sample_fold_groups)))
        for target_index, target_name in enumerate(dataset.target_names):
            truth = dataset.targets[sample_mask, target_index]
            for evaluated_model_name, evaluated_predictions in (
                (model_name, predictions),
                ("train_mean", mean_predictions),
            ):
                values = regression_metrics(
                    truth,
                    evaluated_predictions[sample_mask, target_index],
                )
                records.append(
                    MetricRecord(
                        fold_group=fold_group,
                        sample_id=sample_id,
                        model=evaluated_model_name,
                        target_name=target_name,
                        observation_count=int(np.sum(sample_mask)),
                        pearson=values.pearson,
                        spearman=values.spearman,
                        r2=values.r2,
                        rmse=values.rmse,
                    )
                )
    return tuple(records)
