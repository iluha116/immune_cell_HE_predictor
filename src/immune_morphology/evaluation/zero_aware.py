"""Zero-aware evaluation of held-out immune-signature predictions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from immune_morphology.evaluation.metrics import regression_metrics
from immune_morphology.evaluation.statistical_tests import bootstrap_group_mean


@dataclass(frozen=True)
class ZeroAwareRecord:
    """Detection and positive-intensity metrics for one held-out group."""

    group_id: str
    sample_ids: str
    model: str
    target_name: str
    observation_count: int
    positive_count: int
    prevalence: float
    roc_auc: float
    average_precision: float
    average_precision_gain: float
    positive_pearson: float
    positive_spearman: float
    positive_rmse: float
    positive_prediction_slope: float
    positive_prediction_intercept: float


def calculate_zero_aware_records(
    comparison: pd.DataFrame,
    target_names: tuple[str, ...],
    *,
    minimum_positive_count: int,
) -> tuple[ZeroAwareRecord, ...]:
    """Decompose held-out prediction into detection and positive intensity."""

    if minimum_positive_count < 2:
        raise ValueError("minimum_positive_count must be at least two")
    required = {"sample_id", "group_id", "fold_group"}
    for target_name in target_names:
        required.update(
            {
                f"measured_{target_name}",
                f"ridge_{target_name}",
                f"mlp_{target_name}",
            }
        )
    missing = sorted(required - set(comparison.columns))
    if missing:
        raise ValueError(f"Prediction comparison is missing columns: {missing}")

    records: list[ZeroAwareRecord] = []
    for group_id, group_frame in comparison.groupby("group_id", sort=False):
        fold_groups = set(group_frame["fold_group"].astype(str))
        if fold_groups != {str(group_id)}:
            raise ValueError(
                f"Held-out fold labels disagree for group {group_id!r}: "
                f"{sorted(fold_groups)}"
            )
        sample_ids = ";".join(sorted(group_frame["sample_id"].astype(str).unique()))
        for target_name in target_names:
            measured = group_frame[f"measured_{target_name}"].to_numpy(dtype=np.float64)
            detected = measured > 0
            positive_count = int(np.sum(detected))
            prevalence = float(np.mean(detected))
            for model_name in ("ridge", "mlp"):
                predicted = group_frame[f"{model_name}_{target_name}"].to_numpy(
                    dtype=np.float64
                )
                roc_auc, average_precision, precision_gain = _detection_metrics(
                    detected,
                    predicted,
                )
                (
                    positive_pearson,
                    positive_spearman,
                    positive_rmse,
                    positive_slope,
                    positive_intercept,
                ) = _positive_metrics(
                    measured[detected],
                    predicted[detected],
                    minimum_positive_count=minimum_positive_count,
                )
                records.append(
                    ZeroAwareRecord(
                        group_id=str(group_id),
                        sample_ids=sample_ids,
                        model=model_name,
                        target_name=target_name,
                        observation_count=len(group_frame),
                        positive_count=positive_count,
                        prevalence=prevalence,
                        roc_auc=roc_auc,
                        average_precision=average_precision,
                        average_precision_gain=precision_gain,
                        positive_pearson=positive_pearson,
                        positive_spearman=positive_spearman,
                        positive_rmse=positive_rmse,
                        positive_prediction_slope=positive_slope,
                        positive_prediction_intercept=positive_intercept,
                    )
                )
    return tuple(records)


def summarize_zero_aware_metrics(
    records: pd.DataFrame,
    *,
    bootstrap_replicates: int,
    confidence_level: float,
    seed: int,
) -> pd.DataFrame:
    """Summarize metrics by resampling biological groups, not spots."""

    metric_names = (
        "roc_auc",
        "average_precision",
        "average_precision_gain",
        "positive_pearson",
        "positive_spearman",
        "positive_rmse",
        "positive_prediction_slope",
    )
    rows: list[dict[str, object]] = []
    for (model_name, target_name), subset in records.groupby(
        ["model", "target_name"],
        sort=False,
    ):
        for metric_index, metric_name in enumerate(metric_names):
            values = {
                str(row.group_id): float(getattr(row, metric_name))
                for row in subset.itertuples(index=False)
            }
            interval = bootstrap_group_mean(
                values,
                replicates=bootstrap_replicates,
                confidence_level=confidence_level,
                seed=seed + metric_index,
            )
            finite = np.asarray(
                [value for value in values.values() if np.isfinite(value)],
                dtype=np.float64,
            )
            rows.append(
                {
                    "model": model_name,
                    "target_name": target_name,
                    "metric": metric_name,
                    "mean": interval.mean,
                    "median": (
                        float(np.median(finite)) if len(finite) else float("nan")
                    ),
                    "lower": interval.lower,
                    "upper": interval.upper,
                    "group_count": interval.group_count,
                }
            )
    return pd.DataFrame(rows)


def _detection_metrics(
    detected: np.ndarray,
    predicted: np.ndarray,
) -> tuple[float, float, float]:
    prevalence = float(np.mean(detected))
    if prevalence == 0 or prevalence == 1:
        return float("nan"), float("nan"), float("nan")
    labels = np.asarray(detected, dtype=np.int64)
    roc_auc = float(roc_auc_score(labels, predicted))
    average_precision = float(average_precision_score(labels, predicted))
    precision_gain = (average_precision - prevalence) / (1.0 - prevalence)
    return roc_auc, average_precision, float(precision_gain)


def _positive_metrics(
    measured: np.ndarray,
    predicted: np.ndarray,
    *,
    minimum_positive_count: int,
) -> tuple[float, float, float, float, float]:
    if len(measured) < minimum_positive_count or np.std(measured) == 0:
        return (float("nan"),) * 5
    metrics = regression_metrics(
        np.asarray(measured, dtype=np.float32),
        np.asarray(predicted, dtype=np.float32),
    )
    design = np.column_stack((measured, np.ones_like(measured)))
    coefficients, _, _, _ = np.linalg.lstsq(design, predicted, rcond=None)
    return (
        metrics.pearson,
        metrics.spearman,
        metrics.rmse,
        float(coefficients[0]),
        float(coefficients[1]),
    )
