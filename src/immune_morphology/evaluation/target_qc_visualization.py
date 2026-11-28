"""Static cohort and target-quality-control figures."""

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


def render_target_qc_figures(
    sample_frame: pd.DataFrame,
    gene_frame: pd.DataFrame,
    signature_frame: pd.DataFrame,
    spot_frame: pd.DataFrame,
    *,
    sample_order: tuple[str, ...],
    target_order: tuple[str, ...],
    output_dir: Path,
    dpi: int,
) -> tuple[Path, ...]:
    """Render the complete configured target-QC figure set."""

    if dpi <= 0:
        raise ValueError("dpi must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        output_dir / "gene_detection.png",
        output_dir / "gene_contributions.png",
        output_dir / "signature_sparsity_and_coherence.png",
        output_dir / "target_distributions.png",
        output_dir / "target_levels.png",
        output_dir / "technical_depth.png",
        output_dir / "target_technical_associations.png",
    )
    gene_order = tuple(
        dict.fromkeys(
            f"{row.signature_name} | {row.gene}"
            for row in gene_frame.itertuples(index=False)
        )
    )
    genes = gene_frame.copy()
    genes["signature_gene"] = (
        genes["signature_name"].astype(str) + " | " + genes["gene"].astype(str)
    )
    _render_single_heatmap(
        genes,
        row="signature_gene",
        column="sample_id",
        value="detection_fraction",
        row_order=gene_order,
        column_order=sample_order,
        title="Fraction of spots detecting each signature gene",
        colorbar_label="detection fraction",
        output_path=paths[0],
        dpi=dpi,
        value_range=(0.0, 1.0),
    )
    _render_single_heatmap(
        genes,
        row="signature_gene",
        column="sample_id",
        value="contribution_fraction",
        row_order=gene_order,
        column_order=sample_order,
        title="Gene contribution to each mean signature score",
        colorbar_label="fraction of mean normalized expression",
        output_path=paths[1],
        dpi=dpi,
        value_range=(0.0, 1.0),
    )
    _render_signature_summary(
        signature_frame,
        sample_order,
        target_order,
        paths[2],
        dpi,
    )
    _render_target_distributions(
        spot_frame,
        sample_order,
        target_order,
        paths[3],
        dpi,
    )
    _render_target_levels(
        signature_frame,
        sample_order,
        target_order,
        paths[4],
        dpi,
    )
    _render_technical_depth(sample_frame, sample_order, paths[5], dpi)
    _render_technical_associations(
        signature_frame,
        sample_order,
        target_order,
        paths[6],
        dpi,
    )
    return paths


def _render_single_heatmap(
    frame: pd.DataFrame,
    *,
    row: str,
    column: str,
    value: str,
    row_order: tuple[str, ...],
    column_order: tuple[str, ...],
    title: str,
    colorbar_label: str,
    output_path: Path,
    dpi: int,
    value_range: tuple[float, float] | None = None,
) -> None:
    matrix = frame.pivot(index=row, columns=column, values=value).reindex(
        index=row_order,
        columns=column_order,
    )
    figure_height = max(5.0, 0.3 * len(row_order) + 1.8)
    figure, axis = plt.subplots(figsize=(10.5, figure_height))
    limits = value_range or (None, None)
    artist = axis.imshow(
        matrix.to_numpy(dtype=np.float64),
        aspect="auto",
        cmap="viridis",
        vmin=limits[0],
        vmax=limits[1],
    )
    _label_heatmap(axis, row_order, column_order)
    axis.set_title(title)
    figure.colorbar(artist, ax=axis, label=colorbar_label, shrink=0.8)
    _save(figure, output_path, dpi)


def _render_signature_summary(
    frame: pd.DataFrame,
    sample_order: tuple[str, ...],
    target_order: tuple[str, ...],
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    specifications = (
        (
            "all_genes_zero_fraction",
            "Spots with all signature genes zero",
            "fraction",
            "magma_r",
            0.0,
            1.0,
        ),
        (
            "mean_pairwise_gene_correlation",
            "Mean within-signature Pearson correlation",
            "correlation",
            "coolwarm",
            -1.0,
            1.0,
        ),
    )
    for axis, specification in zip(axes, specifications, strict=True):
        value, title, label, cmap, lower, upper = specification
        matrix = frame.pivot(
            index="signature_name",
            columns="sample_id",
            values=value,
        ).reindex(index=target_order, columns=sample_order)
        artist = axis.imshow(
            matrix.to_numpy(dtype=np.float64),
            aspect="auto",
            cmap=cmap,
            vmin=lower,
            vmax=upper,
        )
        _label_heatmap(axis, target_order, sample_order)
        axis.set_title(title)
        figure.colorbar(artist, ax=axis, label=label, shrink=0.75)
    _save(figure, output_path, dpi)


def _render_target_distributions(
    frame: pd.DataFrame,
    sample_order: tuple[str, ...],
    target_order: tuple[str, ...],
    output_path: Path,
    dpi: int,
) -> None:
    columns = 3
    rows = int(np.ceil(len(target_order) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(17, 4.5 * rows),
        constrained_layout=True,
    )
    flat_axes = np.asarray(axes).reshape(-1)
    for axis, target_name in zip(flat_axes, target_order, strict=False):
        values: list[np.ndarray] = []
        labels: list[str] = []
        for sample_id in sample_order:
            all_values = frame.loc[
                frame["sample_id"] == sample_id,
                target_name,
            ].to_numpy(dtype=np.float64)
            nonzero_values = all_values[all_values > 0]
            values.append(
                nonzero_values
                if len(nonzero_values)
                else np.asarray([np.nan], dtype=np.float64)
            )
            zero_fraction = float(np.mean(all_values == 0))
            labels.append(f"{sample_id}\n{zero_fraction:.0%} zero")
        boxes = axis.boxplot(
            values,
            tick_labels=labels,
            showfliers=False,
            patch_artist=True,
        )
        for box in boxes["boxes"]:
            box.set_facecolor("#4C78A8")
            box.set_alpha(0.75)
        axis.set_title(target_name.replace("_", " "))
        axis.set_ylabel("nonzero signature score")
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", alpha=0.25)
    for axis in flat_axes[len(target_order) :]:
        axis.set_visible(False)
    figure.suptitle(
        "Nonzero per-spot target distributions; labels show zero fraction",
        fontsize=15,
    )
    _save(figure, output_path, dpi)


def _render_target_levels(
    frame: pd.DataFrame,
    sample_order: tuple[str, ...],
    target_order: tuple[str, ...],
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    for axis, (value, title) in zip(
        axes,
        (("target_mean", "Target mean"), ("target_std", "Within-tissue target SD")),
        strict=True,
    ):
        matrix = frame.pivot(
            index="signature_name",
            columns="sample_id",
            values=value,
        ).reindex(index=target_order, columns=sample_order)
        artist = axis.imshow(
            matrix.to_numpy(dtype=np.float64),
            aspect="auto",
            cmap="viridis",
        )
        _label_heatmap(axis, target_order, sample_order)
        axis.set_title(title)
        figure.colorbar(artist, ax=axis, label="signature-score units", shrink=0.75)
    _save(figure, output_path, dpi)


def _render_technical_depth(
    frame: pd.DataFrame,
    sample_order: tuple[str, ...],
    output_path: Path,
    dpi: int,
) -> None:
    ordered = frame.set_index("sample_id").reindex(sample_order)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    specifications = (
        ("median_library_size", "Median library size", "raw counts per spot"),
        ("median_detected_genes", "Median detected genes", "genes per spot"),
    )
    for axis, (column, title, label) in zip(axes, specifications, strict=True):
        axis.bar(sample_order, ordered[column], color="#4C78A8")
        axis.set_title(title)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", alpha=0.25)
    _save(figure, output_path, dpi)


def _render_technical_associations(
    frame: pd.DataFrame,
    sample_order: tuple[str, ...],
    target_order: tuple[str, ...],
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    specifications = (
        ("spearman_log_library_size", "Target vs log library size"),
        ("spearman_detected_genes", "Target vs detected genes"),
    )
    for axis, (value, title) in zip(axes, specifications, strict=True):
        matrix = frame.pivot(
            index="signature_name",
            columns="sample_id",
            values=value,
        ).reindex(index=target_order, columns=sample_order)
        artist = axis.imshow(
            matrix.to_numpy(dtype=np.float64),
            aspect="auto",
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
        )
        _label_heatmap(axis, target_order, sample_order)
        axis.set_title(title)
        figure.colorbar(artist, ax=axis, label="Spearman correlation", shrink=0.75)
    _save(figure, output_path, dpi)


def _label_heatmap(
    axis: Axes,
    row_labels: tuple[str, ...],
    column_labels: tuple[str, ...],
) -> None:
    axis.set_xticks(np.arange(len(column_labels)), labels=column_labels, rotation=45)
    axis.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    axis.tick_params(axis="both", labelsize=8)


def _save(figure: Figure, output_path: Path, dpi: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
