"""Scikit-learn ridge-regression adapter."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from immune_morphology.core.entities import FloatArray


class RidgeRegressor:
    """Standardized multi-output ridge regression."""

    def __init__(self, alpha: float = 1.0) -> None:
        self._model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, features: FloatArray, targets: FloatArray) -> None:
        self._model.fit(features, targets)

    def predict(self, features: FloatArray) -> FloatArray:
        return np.asarray(self._model.predict(features), dtype=np.float32)


class RidgeRegressorFactory:
    """Create a fresh standardized ridge model for each fold."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError("Ridge alpha must not be negative")
        self._alpha = alpha

    def create(self) -> RidgeRegressor:
        return RidgeRegressor(alpha=self._alpha)
