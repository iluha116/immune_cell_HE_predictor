"""Numerically explicit regression metrics."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from immune_morphology.core.entities import FloatArray


@dataclass(frozen=True)
class RegressionMetrics:
    """Metrics for one target on one held-out spatial sample."""

    pearson: float
    spearman: float
    r2: float
    rmse: float


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    centered_first = first - first.mean()
    centered_second = second - second.mean()
    denominator = np.sqrt(np.sum(centered_first**2) * np.sum(centered_second**2))
    if denominator == 0:
        return float("nan")
    return float(np.sum(centered_first * centered_second) / denominator)


def regression_metrics(
    ground_truth: FloatArray,
    predictions: FloatArray,
) -> RegressionMetrics:
    """Calculate Pearson, Spearman, R², and RMSE for one target."""

    truth = np.asarray(ground_truth, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if truth.shape != predicted.shape or truth.size < 2:
        raise ValueError("Metrics require corresponding vectors with at least two rows")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite values")
    residual_sum = float(np.sum((truth - predicted) ** 2))
    total_sum = float(np.sum((truth - truth.mean()) ** 2))
    return RegressionMetrics(
        pearson=_correlation(truth, predicted),
        spearman=_correlation(rankdata(truth), rankdata(predicted)),
        r2=float("nan") if total_sum == 0 else 1.0 - residual_sum / total_sum,
        rmse=float(np.sqrt(residual_sum / truth.size)),
    )
