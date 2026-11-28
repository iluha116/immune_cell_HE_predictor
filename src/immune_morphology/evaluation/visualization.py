"""Static scientific figures for held-out spatial prediction diagnostics."""

import json
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from immune_morphology.evaluation.metrics import regression_metrics

_CACHE_ROOT = Path(tempfile.gettempdir()) / "immune_morphology_plot_cache"
(_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
(_CACHE_ROOT / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402


@dataclass(frozen=True)
class SpatialPlotConfig:
    """Rendering parameters for reproducible diagnostic figures."""

    dpi: int = 150
    point_size: float = 7.0
    point_alpha: float = 0.9
    background_alpha: float = 0.35
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99

    def __post_init__(self) -> None:
        if self.dpi <= 0 or self.point_size <= 0:
            raise ValueError("dpi and point_size must be positive")
        for name, value in (
            ("point_alpha", self.point_alpha),
            ("background_alpha", self.background_alpha),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one")
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Plot quantiles must be ordered within [0, 1]")


@dataclass(frozen=True)
class TissueBackground:
    """Downscaled H&E image with its original full-resolution coordinate extent."""

    image: np.ndarray
    fullres_width: float
    fullres_height: float


def render_spatial_panel(
    sample_frame: pd.DataFrame,
    target_name: str,
    *,
    thumbnail_path: Path | None,
    metadata_path: Path | None,
    output_path: Path,
    config: SpatialPlotConfig,
) -> None:
    """Render measured, predicted, and residual maps with shared scales."""

    sample_id = _single_value(sample_frame, "sample_id")
    measured = _values(sample_frame, f"measured_{target_name}")
    ridge = _values(sample_frame, f"ridge_{target_name}")
    mlp = _values(sample_frame, f"mlp_{target_name}")
    ridge_residual = measured - ridge
    mlp_residual = measured - mlp
    raw_vmin, raw_vmax = _robust_limits(
        np.concatenate((measured, ridge, mlp)),
        config.lower_quantile,
        config.upper_quantile,
    )
    residual_limit = _robust_symmetric_limit(
        np.concatenate((ridge_residual, mlp_residual)),
        config.upper_quantile,
    )
    background = _load_background(thumbnail_path, metadata_path)
    x = _values(sample_frame, "pixel_col")
    y = _values(sample_frame, "pixel_row")

    figure, axes = plt.subplots(1, 5, figsize=(21, 4.8), sharex=True, sharey=True)
    raw_specs = (
        ("Measured", measured),
        ("Ridge", ridge),
        ("MLP", mlp),
    )
    raw_artist = None
    for axis, (title, values) in zip(axes[:3], raw_specs, strict=True):
        _draw_background(axis, background, x, y, config.background_alpha)
        raw_artist = axis.scatter(
            x,
            y,
            c=values,
            s=config.point_size,
            alpha=config.point_alpha,
            cmap="viridis",
            vmin=raw_vmin,
            vmax=raw_vmax,
            linewidths=0,
            rasterized=True,
        )
        axis.set_title(title)
    residual_artist = None
    for axis, (title, values) in zip(
        axes[3:],
        (("Measured − Ridge", ridge_residual), ("Measured − MLP", mlp_residual)),
        strict=True,
    ):
        _draw_background(axis, background, x, y, config.background_alpha)
        residual_artist = axis.scatter(
            x,
            y,
            c=values,
            s=config.point_size,
            alpha=config.point_alpha,
            cmap="coolwarm",
            vmin=-residual_limit,
            vmax=residual_limit,
            linewidths=0,
            rasterized=True,
        )
        axis.set_title(title)
    if raw_artist is not None:
        figure.colorbar(
            raw_artist,
            ax=list(axes[:3]),
            label="signature score",
            shrink=0.82,
            pad=0.015,
        )
    if residual_artist is not None:
        figure.colorbar(
            residual_artist,
            ax=list(axes[3:]),
            label="residual score",
            shrink=0.82,
            pad=0.015,
        )
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(
        f"{sample_id} — {target_name.replace('_', ' ')} — held-out predictions",
        fontsize=14,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=config.dpi, bbox_inches="tight")
    plt.close(figure)


def render_diagnostic_panel(
    sample_frame: pd.DataFrame,
    target_name: str,
    *,
    output_path: Path,
    config: SpatialPlotConfig,
) -> None:
    """Render calibration scatter, score distributions, and residual distributions."""

    sample_id = _single_value(sample_frame, "sample_id")
    measured = _values(sample_frame, f"measured_{target_name}")
    ridge = _values(sample_frame, f"ridge_{target_name}")
    mlp = _values(sample_frame, f"mlp_{target_name}")
    plot_min, plot_max = _robust_limits(
        np.concatenate((measured, ridge, mlp)),
        0.005,
        0.995,
    )
    padding = max((plot_max - plot_min) * 0.05, 1e-6)
    limits = (plot_min - padding, plot_max + padding)

    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    for axis, (model_name, predicted) in zip(
        axes[0],
        (("Ridge", ridge), ("MLP", mlp)),
        strict=True,
    ):
        artist = axis.hexbin(
            measured,
            predicted,
            gridsize=42,
            mincnt=1,
            cmap="viridis",
            bins="log",
        )
        axis.plot(limits, limits, color="black", linestyle="--", linewidth=1)
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_xlabel("measured score")
        axis.set_ylabel("predicted score")
        axis.set_title(f"{model_name} calibration")
        metrics = regression_metrics(
            np.asarray(measured, dtype=np.float32),
            np.asarray(predicted, dtype=np.float32),
        )
        slope, intercept = _linear_fit(measured, predicted)
        axis.text(
            0.03,
            0.97,
            (
                f"Pearson={metrics.pearson:.3f}\n"
                f"R²={metrics.r2:.3f}\n"
                f"RMSE={metrics.rmse:.3f}\n"
                f"pred={slope:.2f}·meas{intercept:+.2f}"
            ),
            transform=axis.transAxes,
            va="top",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
        figure.colorbar(artist, ax=axis, label="log spot density")

    distribution_axis = axes[1, 0]
    bins = np.linspace(limits[0], limits[1], 45)
    distribution_axis.hist(
        measured,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="Measured",
        color="black",
    )
    distribution_axis.hist(
        ridge,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="Ridge",
        color="#1f77b4",
    )
    distribution_axis.hist(
        mlp,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="MLP",
        color="#d62728",
    )
    distribution_axis.set_xlabel("signature score")
    distribution_axis.set_ylabel("density")
    distribution_axis.set_title("Score distributions")
    distribution_axis.legend(frameon=False)

    residual_axis = axes[1, 1]
    ridge_residual = measured - ridge
    mlp_residual = measured - mlp
    residual_limit = _robust_symmetric_limit(
        np.concatenate((ridge_residual, mlp_residual)),
        0.995,
    )
    residual_bins = np.linspace(-residual_limit, residual_limit, 45)
    residual_axis.hist(
        ridge_residual,
        bins=residual_bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="Measured − Ridge",
        color="#1f77b4",
    )
    residual_axis.hist(
        mlp_residual,
        bins=residual_bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="Measured − MLP",
        color="#d62728",
    )
    residual_axis.axvline(0, color="black", linestyle="--", linewidth=1)
    residual_axis.set_xlabel("residual score")
    residual_axis.set_ylabel("density")
    residual_axis.set_title("Residual distributions")
    residual_axis.legend(frameon=False)

    figure.suptitle(
        f"{sample_id} — {target_name.replace('_', ' ')}",
        fontsize=14,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=config.dpi, bbox_inches="tight")
    plt.close(figure)


def render_metric_heatmaps(
    records: pd.DataFrame,
    *,
    sample_order: tuple[str, ...],
    target_names: tuple[str, ...],
    output_dir: Path,
    config: SpatialPlotConfig,
) -> tuple[Path, ...]:
    """Render paired Ridge/MLP heatmaps and model-difference summaries."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    metric_specs = {
        "pearson": ("coolwarm", -1.0, 1.0),
        "spearman": ("coolwarm", -1.0, 1.0),
        "r2": ("RdYlBu", -2.0, 1.0),
        "rmse": ("magma_r", 0.0, _finite_quantile(records["rmse"], 0.98)),
    }
    for metric_name, (color_map, value_min, value_max) in metric_specs.items():
        figure, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        for axis, model_name in zip(axes, ("ridge", "mlp"), strict=True):
            matrix = _metric_matrix(
                records,
                model_name,
                metric_name,
                sample_order,
                target_names,
            )
            artist = axis.imshow(
                matrix,
                aspect="auto",
                cmap=color_map,
                vmin=value_min,
                vmax=value_max,
            )
            _annotate_heatmap(axis, matrix)
            axis.set_title(model_name.upper())
            axis.set_xticks(
                range(len(target_names)), [_short_target(t) for t in target_names]
            )
            axis.tick_params(axis="x", rotation=45)
            axis.set_yticks(range(len(sample_order)), sample_order)
            figure.colorbar(artist, ax=axis, shrink=0.78)
        figure.suptitle(f"Held-out {metric_name.upper()} by tissue and target")
        figure.tight_layout()
        output_path = output_dir / f"{metric_name}_by_sample.png"
        figure.savefig(output_path, dpi=config.dpi, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(output_path)

    difference_specs = (
        ("pearson", 1.0, "MLP − Ridge Pearson"),
        ("spearman", 1.0, "MLP − Ridge Spearman"),
        ("r2", 1.0, "MLP − Ridge R²"),
        ("rmse", -1.0, "Ridge − MLP RMSE"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(15, 11), sharex=True, sharey=True)
    for axis, (metric_name, direction, title) in zip(
        axes.reshape(-1),
        difference_specs,
        strict=True,
    ):
        ridge_matrix = _metric_matrix(
            records,
            "ridge",
            metric_name,
            sample_order,
            target_names,
        )
        mlp_matrix = _metric_matrix(
            records,
            "mlp",
            metric_name,
            sample_order,
            target_names,
        )
        difference = (mlp_matrix - ridge_matrix) * direction
        limit = max(_finite_quantile(np.abs(difference), 0.98), 1e-6)
        artist = axis.imshow(
            difference,
            aspect="auto",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
        )
        _annotate_heatmap(axis, difference)
        axis.set_title(f"{title}\n(positive favors MLP)")
        axis.set_xticks(
            range(len(target_names)), [_short_target(t) for t in target_names]
        )
        axis.tick_params(axis="x", rotation=45)
        axis.set_yticks(range(len(sample_order)), sample_order)
        figure.colorbar(artist, ax=axis, shrink=0.78)
    figure.suptitle("Per-tissue MLP improvement over Ridge")
    figure.tight_layout()
    difference_path = output_dir / "mlp_minus_ridge.png"
    figure.savefig(difference_path, dpi=config.dpi, bbox_inches="tight")
    plt.close(figure)
    output_paths.append(difference_path)
    return tuple(output_paths)


def _metric_matrix(
    records: pd.DataFrame,
    model_name: str,
    metric_name: str,
    sample_order: tuple[str, ...],
    target_names: tuple[str, ...],
) -> np.ndarray:
    subset = records[records["model"] == model_name]
    matrix = subset.pivot(
        index="sample_id",
        columns="target_name",
        values=metric_name,
    ).reindex(index=sample_order, columns=target_names)
    values = matrix.to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError(f"Missing {metric_name} values for {model_name} heatmap")
    return values


def _draw_background(
    axis: Axes,
    background: TissueBackground | None,
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> None:
    if background is not None:
        axis.imshow(
            background.image,
            extent=(0, background.fullres_width, background.fullres_height, 0),
            alpha=alpha,
        )
        axis.set_xlim(0, background.fullres_width)
        axis.set_ylim(background.fullres_height, 0)
        return
    x_padding = max(float(np.ptp(x)) * 0.03, 1.0)
    y_padding = max(float(np.ptp(y)) * 0.03, 1.0)
    axis.set_xlim(float(np.min(x) - x_padding), float(np.max(x) + x_padding))
    axis.set_ylim(float(np.max(y) + y_padding), float(np.min(y) - y_padding))


@lru_cache(maxsize=16)
def _load_background(
    thumbnail_path: Path | None,
    metadata_path: Path | None,
) -> TissueBackground | None:
    if (
        thumbnail_path is None
        or metadata_path is None
        or not thumbnail_path.exists()
        or not metadata_path.exists()
    ):
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    width = float(metadata.get("fullres_px_width", metadata.get("fullres_width", 0)))
    height = float(metadata.get("fullres_px_height", metadata.get("fullres_height", 0)))
    if width <= 0 or height <= 0:
        return None
    with Image.open(thumbnail_path) as image:
        rgb_image = np.asarray(image.convert("RGB"))
    return TissueBackground(
        image=rgb_image,
        fullres_width=width,
        fullres_height=height,
    )


def _values(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"Missing plotting column {column}")
    values = frame[column].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Plotting column {column} contains non-finite values")
    return values


def _single_value(frame: pd.DataFrame, column: str) -> str:
    values = frame[column].unique()
    if len(values) != 1:
        raise ValueError(f"Expected one {column} value per plotting frame")
    return str(values[0])


def _robust_limits(
    values: np.ndarray, lower: float, upper: float
) -> tuple[float, float]:
    value_min = float(np.quantile(values, lower))
    value_max = float(np.quantile(values, upper))
    if value_min == value_max:
        padding = max(abs(value_min) * 0.05, 1e-6)
        return value_min - padding, value_max + padding
    return value_min, value_max


def _robust_symmetric_limit(values: np.ndarray, quantile: float) -> float:
    return max(float(np.quantile(np.abs(values), quantile)), 1e-6)


def _linear_fit(measured: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    if np.std(measured) == 0:
        return float("nan"), float("nan")
    design = np.column_stack((measured, np.ones_like(measured)))
    coefficients, _, _, _ = np.linalg.lstsq(design, predicted, rcond=None)
    return float(coefficients[0]), float(coefficients[1])


def _finite_quantile(values: object, quantile: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return 1.0
    return float(np.quantile(finite, quantile))


def _annotate_heatmap(axis: Axes, matrix: np.ndarray) -> None:
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )


def _short_target(target_name: str) -> str:
    replacements = {
        "interferon_response": "IFN response",
        "macrophages": "Macrophage",
        "cytotoxicity": "Cytotoxicity",
        "exhaustion": "Exhaustion",
        "t_cells": "T cells",
        "b_cells": "B cells",
    }
    return replacements.get(target_name, target_name.replace("_", " "))
