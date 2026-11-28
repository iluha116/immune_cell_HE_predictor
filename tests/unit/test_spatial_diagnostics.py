from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from immune_morphology.evaluation.spatial_diagnostics import (
    calculate_calibration_records,
    load_prediction_comparison,
    morans_i,
)
from immune_morphology.evaluation.visualization import (
    SpatialPlotConfig,
    render_diagnostic_panel,
    render_spatial_panel,
)


def _prediction_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    common = {
        "sample_id": ["sample", "sample", "sample", "sample"],
        "barcode": ["A", "B", "C", "D"],
        "group_id": ["group"] * 4,
        "fold_group": ["group"] * 4,
        "array_row": [0, 0, 1, 1],
        "array_col": [0, 1, 0, 1],
        "pixel_row": [0.0, 0.0, 1.0, 1.0],
        "pixel_col": [0.0, 1.0, 0.0, 1.0],
        "measured_target": [0.0, 1.0, 2.0, 3.0],
        "train_mean_target": [1.5] * 4,
    }
    ridge = pd.DataFrame({**common, "ridge_target": [0.1, 0.9, 1.8, 2.8]})
    mlp = pd.DataFrame({**common, "mlp_target": [0.2, 1.1, 2.1, 2.9]})
    return ridge, mlp.iloc[::-1].reset_index(drop=True)


def test_prediction_comparison_aligns_by_identifier_and_calculates_records(
    tmp_path: Path,
) -> None:
    ridge, mlp = _prediction_frames()
    ridge_path = tmp_path / "ridge.csv"
    mlp_path = tmp_path / "mlp.csv"
    ridge.to_csv(ridge_path, index=False)
    mlp.to_csv(mlp_path, index=False)

    comparison = load_prediction_comparison(ridge_path, mlp_path, ("target",))
    records = calculate_calibration_records(comparison, ("target",))

    assert comparison["barcode"].tolist() == ["A", "B", "C", "D"]
    np.testing.assert_allclose(comparison["mlp_target"], [0.2, 1.1, 2.1, 2.9])
    assert {record.model for record in records} == {"ridge", "mlp"}
    assert all(record.pearson > 0.99 for record in records)


def test_prediction_comparison_rejects_disagreeing_measured_values(
    tmp_path: Path,
) -> None:
    ridge, mlp = _prediction_frames()
    mlp.loc[mlp["barcode"] == "A", "measured_target"] = 99.0
    ridge_path = tmp_path / "ridge.csv"
    mlp_path = tmp_path / "mlp.csv"
    ridge.to_csv(ridge_path, index=False)
    mlp.to_csv(mlp_path, index=False)

    with pytest.raises(ValueError, match="disagree for measured_target"):
        load_prediction_comparison(ridge_path, mlp_path, ("target",))


def test_morans_i_detects_local_structure() -> None:
    coordinates = np.column_stack(
        (np.arange(8, dtype=np.float64), np.zeros(8, dtype=np.float64))
    )
    structured_values = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)

    result = morans_i(coordinates, structured_values, neighbors=1)

    assert result > 0.5
    assert np.isnan(morans_i(coordinates, np.ones(8), neighbors=1))


def test_static_diagnostic_figures_render_from_synthetic_data(tmp_path: Path) -> None:
    ridge, mlp = _prediction_frames()
    frame = ridge.merge(
        mlp.loc[:, ["sample_id", "barcode", "mlp_target"]],
        on=["sample_id", "barcode"],
        validate="one_to_one",
    )
    plot_config = SpatialPlotConfig(dpi=60, point_size=10)
    map_path = tmp_path / "map.png"
    diagnostic_path = tmp_path / "diagnostic.png"

    render_spatial_panel(
        frame,
        "target",
        thumbnail_path=None,
        metadata_path=None,
        output_path=map_path,
        config=plot_config,
    )
    render_diagnostic_panel(
        frame,
        "target",
        output_path=diagnostic_path,
        config=plot_config,
    )

    assert map_path.stat().st_size > 0
    assert diagnostic_path.stat().st_size > 0
