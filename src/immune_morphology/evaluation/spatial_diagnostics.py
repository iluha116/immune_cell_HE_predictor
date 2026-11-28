"""Strict prediction alignment and quantitative spatial diagnostics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from immune_morphology.evaluation.metrics import regression_metrics

IDENTIFIER_COLUMNS = ("sample_id", "barcode")
CONTEXT_COLUMNS = (
    "group_id",
    "fold_group",
    "array_row",
    "array_col",
    "pixel_row",
    "pixel_col",
)


@dataclass(frozen=True)
class CalibrationRecord:
    """Held-out calibration and residual statistics for one sample and target."""

    sample_id: str
    group_id: str
    model: str
    target_name: str
    observation_count: int
    pearson: float
    spearman: float
    r2: float
    rmse: float
    measured_mean: float
    measured_std: float
    predicted_mean: float
    predicted_std: float
    prediction_bias: float
    prediction_slope: float
    prediction_intercept: float
    residual_morans_i: float


def load_prediction_comparison(
    ridge_path: Path,
    mlp_path: Path,
    target_names: tuple[str, ...],
) -> pd.DataFrame:
    """Join Ridge and MLP predictions strictly by sample ID and barcode."""

    if not target_names or len(target_names) != len(set(target_names)):
        raise ValueError("Target names must be non-empty and unique")
    ridge = pd.read_csv(ridge_path)
    mlp = pd.read_csv(mlp_path)
    ridge_required = set(IDENTIFIER_COLUMNS + CONTEXT_COLUMNS)
    mlp_required = set(IDENTIFIER_COLUMNS + CONTEXT_COLUMNS)
    for target_name in target_names:
        ridge_required.update(
            {
                f"measured_{target_name}",
                f"ridge_{target_name}",
                f"train_mean_{target_name}",
            }
        )
        mlp_required.update(
            {
                f"measured_{target_name}",
                f"mlp_{target_name}",
                f"train_mean_{target_name}",
            }
        )
    _require_columns(ridge, ridge_required, ridge_path)
    _require_columns(mlp, mlp_required, mlp_path)
    _require_unique_identifiers(ridge, ridge_path)
    _require_unique_identifiers(mlp, mlp_path)

    ridge = ridge.copy()
    ridge["_row_order"] = np.arange(len(ridge), dtype=np.int64)
    merged = ridge.merge(
        mlp,
        on=list(IDENTIFIER_COLUMNS),
        how="outer",
        suffixes=("_ridge_file", "_mlp_file"),
        indicator=True,
        validate="one_to_one",
    )
    unmatched = merged["_merge"] != "both"
    if unmatched.any():
        counts = merged.loc[unmatched, "_merge"].value_counts().to_dict()
        raise ValueError(f"Ridge and MLP observation identities differ: {counts}")
    merged = merged.sort_values("_row_order", kind="stable").reset_index(drop=True)

    comparison = merged.loc[:, list(IDENTIFIER_COLUMNS)].copy()
    for column in CONTEXT_COLUMNS:
        ridge_column = f"{column}_ridge_file"
        mlp_column = f"{column}_mlp_file"
        _require_matching_values(
            merged[ridge_column],
            merged[mlp_column],
            column,
        )
        comparison[column] = merged[ridge_column]

    for target_name in target_names:
        measured_ridge = f"measured_{target_name}_ridge_file"
        measured_mlp = f"measured_{target_name}_mlp_file"
        _require_matching_values(
            merged[measured_ridge],
            merged[measured_mlp],
            f"measured_{target_name}",
        )
        train_mean_ridge = f"train_mean_{target_name}_ridge_file"
        train_mean_mlp = f"train_mean_{target_name}_mlp_file"
        _require_matching_values(
            merged[train_mean_ridge],
            merged[train_mean_mlp],
            f"train_mean_{target_name}",
        )
        comparison[f"measured_{target_name}"] = merged[measured_ridge]
        comparison[f"ridge_{target_name}"] = merged[f"ridge_{target_name}"]
        comparison[f"mlp_{target_name}"] = merged[f"mlp_{target_name}"]
        comparison[f"train_mean_{target_name}"] = merged[train_mean_ridge]

    numeric_columns = [
        column
        for column in comparison.columns
        if column not in {"sample_id", "barcode", "group_id", "fold_group"}
    ]
    numeric_values = comparison.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Aligned prediction comparison contains non-finite values")
    return comparison


def calculate_calibration_records(
    comparison: pd.DataFrame,
    target_names: tuple[str, ...],
) -> tuple[CalibrationRecord, ...]:
    """Calculate held-out metrics and residual spatial autocorrelation."""

    records: list[CalibrationRecord] = []
    for sample_id, sample_frame in comparison.groupby("sample_id", sort=False):
        group_ids = sample_frame["group_id"].unique()
        if len(group_ids) != 1:
            raise ValueError(f"Sample {sample_id} belongs to multiple groups")
        coordinates = sample_frame.loc[:, ["pixel_col", "pixel_row"]].to_numpy(
            dtype=np.float64
        )
        for target_name in target_names:
            measured = sample_frame[f"measured_{target_name}"].to_numpy(
                dtype=np.float32
            )
            for model_name in ("ridge", "mlp"):
                predicted = sample_frame[f"{model_name}_{target_name}"].to_numpy(
                    dtype=np.float32
                )
                metrics = regression_metrics(measured, predicted)
                slope, intercept = _linear_fit(measured, predicted)
                residual = np.asarray(measured - predicted, dtype=np.float64)
                records.append(
                    CalibrationRecord(
                        sample_id=str(sample_id),
                        group_id=str(group_ids[0]),
                        model=model_name,
                        target_name=target_name,
                        observation_count=len(sample_frame),
                        pearson=metrics.pearson,
                        spearman=metrics.spearman,
                        r2=metrics.r2,
                        rmse=metrics.rmse,
                        measured_mean=float(np.mean(measured)),
                        measured_std=float(np.std(measured)),
                        predicted_mean=float(np.mean(predicted)),
                        predicted_std=float(np.std(predicted)),
                        prediction_bias=float(np.mean(predicted - measured)),
                        prediction_slope=slope,
                        prediction_intercept=intercept,
                        residual_morans_i=morans_i(coordinates, residual),
                    )
                )
    return tuple(records)


def summarize_metrics_by_group(records: pd.DataFrame) -> pd.DataFrame:
    """Average sample metrics within groups, then summarize across groups."""

    metric_names = (
        "pearson",
        "spearman",
        "r2",
        "rmse",
        "prediction_bias",
        "prediction_slope",
        "residual_morans_i",
    )
    group_metrics = (
        records.groupby(["group_id", "model", "target_name"], as_index=False)[
            list(metric_names)
        ]
        .mean()
        .reset_index(drop=True)
    )
    rows: list[dict[str, object]] = []
    for (model_name, target_name), subset in group_metrics.groupby(
        ["model", "target_name"],
        sort=False,
    ):
        for metric_name in metric_names:
            values = subset[metric_name].to_numpy(dtype=np.float64)
            finite_values = values[np.isfinite(values)]
            rows.append(
                {
                    "model": model_name,
                    "target_name": target_name,
                    "metric": metric_name,
                    "mean": (
                        float(np.mean(finite_values))
                        if len(finite_values)
                        else float("nan")
                    ),
                    "std": (
                        float(np.std(finite_values, ddof=1))
                        if len(finite_values) > 1
                        else float("nan")
                    ),
                    "group_count": len(finite_values),
                }
            )
    return pd.DataFrame(rows)


def morans_i(
    coordinates: np.ndarray,
    values: np.ndarray,
    *,
    neighbors: int = 6,
) -> float:
    """Calculate descriptive Moran's I using a directed k-nearest-neighbor graph."""

    coordinate_array = np.asarray(coordinates, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64).reshape(-1)
    if coordinate_array.shape != (len(value_array), 2):
        raise ValueError("Coordinates must have shape (N, 2) for Moran's I")
    if len(value_array) < 3 or neighbors <= 0:
        return float("nan")
    if not np.isfinite(coordinate_array).all() or not np.isfinite(value_array).all():
        raise ValueError("Moran's I requires finite coordinates and values")
    centered = value_array - value_array.mean()
    denominator = float(np.sum(centered**2))
    if denominator == 0:
        return float("nan")
    neighbor_count = min(neighbors, len(value_array) - 1)
    tree = cKDTree(coordinate_array)
    _, neighbor_indices = tree.query(coordinate_array, k=neighbor_count + 1)
    neighbor_indices = np.asarray(neighbor_indices)[:, 1:]
    numerator = float(
        np.sum(centered[:, None] * centered[neighbor_indices], dtype=np.float64)
    )
    return numerator / (neighbor_count * denominator)


def _linear_fit(measured: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    if np.std(measured) == 0:
        return float("nan"), float("nan")
    design = np.column_stack((measured, np.ones_like(measured)))
    coefficients, _, _, _ = np.linalg.lstsq(design, predicted, rcond=None)
    return float(coefficients[0]), float(coefficients[1])


def _require_columns(frame: pd.DataFrame, required: set[str], path: Path) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Prediction file {path} is missing columns: {missing}")


def _require_unique_identifiers(frame: pd.DataFrame, path: Path) -> None:
    duplicated = frame.duplicated(list(IDENTIFIER_COLUMNS), keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, list(IDENTIFIER_COLUMNS)].head(5)
        raise ValueError(
            f"Prediction file {path} contains duplicate observations: "
            f"{examples.to_dict(orient='records')}"
        )


def _require_matching_values(
    ridge_values: pd.Series,
    mlp_values: pd.Series,
    label: str,
) -> None:
    if pd.api.types.is_numeric_dtype(ridge_values) and pd.api.types.is_numeric_dtype(
        mlp_values
    ):
        matches = np.isclose(
            ridge_values.to_numpy(dtype=np.float64),
            mlp_values.to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-7,
        )
    else:
        matches = (
            ridge_values.astype(str).to_numpy() == mlp_values.astype(str).to_numpy()
        )
    if not np.all(matches):
        mismatch_count = int(np.sum(~matches))
        raise ValueError(
            f"Ridge and MLP files disagree for {label} in {mismatch_count} rows"
        )
