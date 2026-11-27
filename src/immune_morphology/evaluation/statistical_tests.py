"""Group-aware statistical summaries."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapInterval:
    """Mean and percentile confidence interval across biological groups."""

    mean: float
    lower: float
    upper: float
    group_count: int


def bootstrap_group_mean(
    values_by_group: Mapping[str, float],
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
) -> BootstrapInterval:
    """Bootstrap a mean by resampling biological groups, not spatial spots."""

    if replicates <= 0:
        raise ValueError("Bootstrap replicates must be positive")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")
    values = np.asarray(
        [value for value in values_by_group.values() if np.isfinite(value)],
        dtype=np.float64,
    )
    if values.size == 0:
        return BootstrapInterval(
            mean=float("nan"),
            lower=float("nan"),
            upper=float("nan"),
            group_count=0,
        )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    bootstrap_means = values[indices].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    return BootstrapInterval(
        mean=float(values.mean()),
        lower=float(np.quantile(bootstrap_means, alpha)),
        upper=float(np.quantile(bootstrap_means, 1.0 - alpha)),
        group_count=int(values.size),
    )
