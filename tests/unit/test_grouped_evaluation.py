import numpy as np

from immune_morphology.core.entities import SpotIdentifier, SupervisedDataset
from immune_morphology.models.ridge import RidgeRegressorFactory
from immune_morphology.pipelines.evaluate_regression import GroupedRegressionEvaluator


def test_grouped_evaluation_predicts_every_row_with_fresh_fold_models() -> None:
    feature_values = np.arange(18, dtype=np.float32).reshape(9, 2)
    targets = np.column_stack(
        (feature_values[:, 0] * 0.5 + 1.0, feature_values[:, 1] * -0.25)
    ).astype(np.float32)
    groups = ("g1",) * 3 + ("g2",) * 3 + ("g3",) * 3
    dataset = SupervisedDataset(
        spot_ids=tuple(
            SpotIdentifier(f"sample-{index // 3}", f"barcode-{index}")
            for index in range(9)
        ),
        group_ids=groups,
        target_names=("one", "two"),
        features=feature_values,
        targets=targets,
        array_coordinates=np.arange(18, dtype=np.int64).reshape(9, 2),
        pixel_coordinates=np.arange(18, dtype=np.float32).reshape(9, 2),
    )

    result = GroupedRegressionEvaluator(RidgeRegressorFactory(alpha=0.001)).evaluate(
        dataset
    )

    assert set(result.fold_groups) == {"g1", "g2", "g3"}
    assert np.isfinite(result.predictions).all()
    assert result.predictions.shape == targets.shape
    assert len(result.metrics) == 3 * 2 * 2
    ridge_records = [record for record in result.metrics if record.model == "ridge"]
    assert all(record.pearson > 0.99 for record in ridge_records)
