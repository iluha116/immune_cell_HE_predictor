"""Framework-independent regression experiment workflow."""

from dataclasses import dataclass

from immune_morphology.core.entities import FloatArray, SupervisedDataset
from immune_morphology.core.interfaces import Regressor


@dataclass(frozen=True)
class ExperimentResult:
    """Ground truth and predictions returned by an experiment."""

    ground_truth: FloatArray
    predictions: FloatArray


class RegressionExperiment:
    """Fit any injected regressor and evaluate it on held-out data."""

    def __init__(self, regressor: Regressor) -> None:
        self._regressor = regressor

    def run(
        self,
        train: SupervisedDataset,
        test: SupervisedDataset,
    ) -> ExperimentResult:
        self._regressor.fit(train.features, train.targets)
        predictions = self._regressor.predict(test.features)
        return ExperimentResult(ground_truth=test.targets, predictions=predictions)
