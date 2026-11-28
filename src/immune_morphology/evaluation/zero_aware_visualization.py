"""Static figures for zero-aware held-out prediction evaluation."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_CACHE_ROOT = Path(tempfile.gettempdir()) / "immune_morphology_plot_cache"
(_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
(_CACHE_ROOT / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def render_zero_aware_figures(
    records: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    group_order: tuple[str, ...],
    group_labels: dict[str, str],
    target_order: tuple[str, ...],
    output_dir: Path,
    dpi: int,
) -> tuple[Path, ...]:
    """Render prevalence, detection, intensity, and model-comparison figures."""

    if dpi <= 0:
        raise ValueError("dpi must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        output_dir / "detection_prevalence.png",
        output_dir / "detection_performance.png",
        output_dir / "positive_intensity_performance.png",
        output_dir / "mlp_minus_ridge.png",
        output_dir / "performance_vs_prevalence.png",
    )
    labels = tuple(group_labels[group_id] for group_id in group_order)
    prevalence = records.loc[records["model"] == "ridge"].pivot(
        index="target_name",
        columns="group_id",
        values="prevalence",
    )
    prevalence = prevalence.reindex(index=target_order, columns=group_order)
    figure, axis = plt.subplots(figsize=(11, 6.5))
    _draw_heatmap(
        figure,
        axis,
        prevalence,
        target_order,
        labels,
        title="Measured detection prevalence by held-out group",
        colorbar_label="fraction with score > 0",
        cmap="viridis",
        lower=0.0,
        upper=1.0,
    )
    _save(figure, paths[0], dpi)

    _render_model_metric_grid(
        records,
        group_order=group_order,
        group_labels=labels,
        target_order=target_order,
        specifications=(
            ("ridge", "roc_auc", "Ridge AUROC", "viridis", 0.0, 1.0),
            ("mlp", "roc_auc", "MLP AUROC", "viridis", 0.0, 1.0),
            (
                "ridge",
                "average_precision_gain",
                "Ridge normalized AP gain",
                "coolwarm",
                -1.0,
                1.0,
            ),
            (
                "mlp",
                "average_precision_gain",
                "MLP normalized AP gain",
                "coolwarm",
                -1.0,
                1.0,
            ),
        ),
        output_path=paths[1],
        dpi=dpi,
    )
    _render_model_metric_grid(
        records,
        group_order=group_order,
        group_labels=labels,
        target_order=target_order,
        specifications=(
            (
                "ridge",
                "positive_spearman",
                "Ridge positive-only Spearman",
                "coolwarm",
                -1.0,
                1.0,
            ),
            (
                "mlp",
                "positive_spearman",
                "MLP positive-only Spearman",
                "coolwarm",
                -1.0,
                1.0,
            ),
            (
                "ridge",
                "positive_prediction_slope",
                "Ridge positive-only slope",
                "magma",
                0.0,
                1.0,
            ),
            (
                "mlp",
                "positive_prediction_slope",
                "MLP positive-only slope",
                "magma",
                0.0,
                1.0,
            ),
        ),
        output_path=paths[2],
        dpi=dpi,
    )
    _render_model_differences(summary, target_order, paths[3], dpi)
    _render_prevalence_relationship(records, paths[4], dpi)
    return paths


def _render_model_metric_grid(
    records: pd.DataFrame,
    *,
    group_order: tuple[str, ...],
    group_labels: tuple[str, ...],
    target_order: tuple[str, ...],
    specifications: tuple[tuple[str, str, str, str, float, float], ...],
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(17, 12), constrained_layout=True)
    for axis, specification in zip(
        np.asarray(axes).reshape(-1),
        specifications,
        strict=True,
    ):
        model, metric, title, cmap, lower, upper = specification
        subset = records.loc[records["model"] == model]
        matrix = subset.pivot(
            index="target_name",
            columns="group_id",
            values=metric,
        ).reindex(index=target_order, columns=group_order)
        _draw_heatmap(
            figure,
            axis,
            matrix,
            target_order,
            group_labels,
            title=title,
            colorbar_label=metric.replace("_", " "),
            cmap=cmap,
            lower=lower,
            upper=upper,
        )
    _save(figure, output_path, dpi)


def _render_model_differences(
    summary: pd.DataFrame,
    target_order: tuple[str, ...],
    output_path: Path,
    dpi: int,
) -> None:
    metrics = (
        "roc_auc",
        "average_precision_gain",
        "positive_spearman",
        "positive_prediction_slope",
    )
    differences = np.empty((len(target_order), len(metrics)), dtype=np.float64)
    for target_index, target_name in enumerate(target_order):
        for metric_index, metric in enumerate(metrics):
            rows = summary.loc[
                (summary["target_name"] == target_name) & (summary["metric"] == metric)
            ].set_index("model")
            mean_by_model = dict(
                zip(
                    rows.index.astype(str),
                    rows["mean"].to_numpy(dtype=np.float64),
                    strict=True,
                )
            )
            differences[target_index, metric_index] = (
                mean_by_model["mlp"] - mean_by_model["ridge"]
            )
    limit = max(float(np.nanmax(np.abs(differences))), 0.05)
    figure, axis = plt.subplots(figsize=(10, 6.5))
    matrix = pd.DataFrame(differences, index=target_order, columns=metrics)
    _draw_heatmap(
        figure,
        axis,
        matrix,
        target_order,
        tuple(metric.replace("_", " ") for metric in metrics),
        title="Group-mean MLP minus Ridge",
        colorbar_label="metric difference",
        cmap="coolwarm",
        lower=-limit,
        upper=limit,
    )
    _save(figure, output_path, dpi)


def _render_prevalence_relationship(
    records: pd.DataFrame,
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    colors = {"ridge": "#4C78A8", "mlp": "#F58518"}
    for axis, metric, title in (
        (axes[0], "roc_auc", "Detection AUROC vs prevalence"),
        (axes[1], "positive_spearman", "Positive-only Spearman vs prevalence"),
    ):
        for model in ("ridge", "mlp"):
            subset = records.loc[records["model"] == model]
            axis.scatter(
                subset["prevalence"],
                subset[metric],
                s=38,
                alpha=0.75,
                label=model.upper(),
                color=colors[model],
                edgecolors="none",
            )
        if metric == "roc_auc":
            axis.axhline(0.5, color="black", linewidth=1, linestyle="--")
        else:
            axis.axhline(0.0, color="black", linewidth=1, linestyle="--")
        axis.set_xlim(-0.02, 1.02)
        axis.set_xlabel("measured prevalence")
        axis.set_ylabel(metric.replace("_", " "))
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    _save(figure, output_path, dpi)


def _draw_heatmap(
    figure: Figure,
    axis: Axes,
    matrix: pd.DataFrame,
    row_labels: tuple[str, ...],
    column_labels: tuple[str, ...],
    *,
    title: str,
    colorbar_label: str,
    cmap: str,
    lower: float,
    upper: float,
) -> None:
    values = matrix.to_numpy(dtype=np.float64)
    artist = axis.imshow(
        values,
        aspect="auto",
        cmap=cmap,
        vmin=lower,
        vmax=upper,
    )
    axis.set_xticks(
        np.arange(len(column_labels)),
        labels=column_labels,
        rotation=40,
        ha="right",
    )
    axis.set_yticks(np.arange(len(row_labels)))
    axis.set_yticklabels(row_labels, color="black")
    axis.tick_params(axis="y", labelleft=True)
    axis.set_title(title)
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            label = "-" if not np.isfinite(value) else f"{value:.2f}"
            rgba = artist.cmap(artist.norm(value)) if np.isfinite(value) else None
            luminance = (
                0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                if rgba is not None
                else 1.0
            )
            axis.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if luminance < 0.48 else "black",
            )
    figure.colorbar(artist, ax=axis, label=colorbar_label, shrink=0.78)


def _save(figure: Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
