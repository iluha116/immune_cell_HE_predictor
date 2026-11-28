"""Render held-out Ridge and MLP spatial diagnostic figures."""

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from immune_morphology.biology.signatures import load_signature_set
from immune_morphology.data.cohort import load_cohort_manifest
from immune_morphology.evaluation.spatial_diagnostics import (
    calculate_calibration_records,
    load_prediction_comparison,
    summarize_metrics_by_group,
)
from immune_morphology.evaluation.visualization import (
    SpatialPlotConfig,
    render_diagnostic_panel,
    render_metric_heatmaps,
    render_spatial_panel,
)

logger = logging.getLogger(__name__)


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping for {context}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render spatial maps and calibration diagnostics.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/spatial_diagnostics.yaml"),
    )
    parser.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="Output folder name in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override the dated output directory.",
    )
    args = parser.parse_args()
    try:
        date.fromisoformat(args.date)
    except ValueError as error:
        raise ValueError("--date must use YYYY-MM-DD format") from error
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    raw_config = _mapping(yaml.safe_load(args.config.read_text()), "config")
    input_config = _mapping(raw_config.get("inputs"), "inputs")
    data_config = _mapping(raw_config.get("data"), "data")
    output_config = _mapping(raw_config.get("output"), "output")
    plot_config = _mapping(raw_config.get("plot"), "plot")
    output_dir = args.output_dir or (
        Path(output_config["root"]) / args.date / "spatial_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_cohort_manifest(Path(data_config["manifest"]))
    signatures = load_signature_set(Path(data_config["signatures"]))
    target_names = signatures.target_names
    sample_order = tuple(sample.sample_id for sample in manifest.samples)
    hest_dir = Path(data_config["hest_dir"])
    ridge_path = Path(input_config["ridge_predictions"])
    mlp_path = Path(input_config["mlp_predictions"])
    rendering = SpatialPlotConfig(
        dpi=int(plot_config["dpi"]),
        point_size=float(plot_config["point_size"]),
        point_alpha=float(plot_config["point_alpha"]),
        background_alpha=float(plot_config["background_alpha"]),
        lower_quantile=float(plot_config["lower_quantile"]),
        upper_quantile=float(plot_config["upper_quantile"]),
    )

    logger.info("Aligning held-out Ridge and MLP predictions")
    comparison = load_prediction_comparison(ridge_path, mlp_path, target_names)
    if set(comparison["sample_id"].unique()) != set(sample_order):
        raise ValueError("Prediction samples differ from the cohort manifest")
    calibration_records = calculate_calibration_records(comparison, target_names)
    calibration_frame = pd.DataFrame([asdict(record) for record in calibration_records])
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    calibration_frame.to_csv(tables_dir / "calibration_by_sample.csv", index=False)
    summarize_metrics_by_group(calibration_frame).to_csv(
        tables_dir / "metrics_by_group_summary.csv",
        index=False,
    )

    figure_records: list[dict[str, str]] = []
    for sample_id in sample_order:
        sample_frame = comparison[comparison["sample_id"] == sample_id]
        if sample_frame.empty:
            raise ValueError(f"No aligned predictions for {sample_id}")
        logger.info("Rendering %s (%d spots)", sample_id, len(sample_frame))
        thumbnail_path = (
            hest_dir / "thumbnails" / f"{sample_id}_downscaled_fullres.jpeg"
        )
        metadata_path = hest_dir / "metadata" / f"{sample_id}.json"
        for target_name in target_names:
            file_stem = f"{sample_id}__{target_name}"
            map_path = output_dir / "spatial_maps" / f"{file_stem}.png"
            diagnostic_path = output_dir / "diagnostics" / f"{file_stem}.png"
            render_spatial_panel(
                sample_frame,
                target_name,
                thumbnail_path=thumbnail_path,
                metadata_path=metadata_path,
                output_path=map_path,
                config=rendering,
            )
            render_diagnostic_panel(
                sample_frame,
                target_name,
                output_path=diagnostic_path,
                config=rendering,
            )
            figure_records.extend(
                (
                    {
                        "category": "spatial_map",
                        "sample_id": sample_id,
                        "target_name": target_name,
                        "path": str(map_path.relative_to(output_dir)),
                    },
                    {
                        "category": "diagnostic",
                        "sample_id": sample_id,
                        "target_name": target_name,
                        "path": str(diagnostic_path.relative_to(output_dir)),
                    },
                )
            )

    summary_paths = render_metric_heatmaps(
        calibration_frame,
        sample_order=sample_order,
        target_names=target_names,
        output_dir=output_dir / "summary",
        config=rendering,
    )
    for summary_path in summary_paths:
        figure_records.append(
            {
                "category": "summary",
                "sample_id": "",
                "target_name": "",
                "path": str(summary_path.relative_to(output_dir)),
            }
        )
    pd.DataFrame(figure_records).to_csv(
        tables_dir / "figure_manifest.csv",
        index=False,
    )

    metadata = {
        "analysis_date": args.date,
        "config_path": str(args.config),
        "config": raw_config,
        "plot_config": asdict(rendering),
        "ridge_predictions": {
            "path": str(ridge_path),
            "sha256": _sha256(ridge_path),
        },
        "mlp_predictions": {
            "path": str(mlp_path),
            "sha256": _sha256(mlp_path),
        },
        "observation_count": len(comparison),
        "sample_order": sample_order,
        "target_names": target_names,
        "figure_count": len(figure_records),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    _write_report(
        output_dir / "README.md",
        analysis_date=args.date,
        observation_count=len(comparison),
        sample_order=sample_order,
        target_names=target_names,
        figure_count=len(figure_records),
    )
    logger.info("Saved %d figures to %s", len(figure_records), output_dir)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(
    path: Path,
    *,
    analysis_date: str,
    observation_count: int,
    sample_order: tuple[str, ...],
    target_names: tuple[str, ...],
    figure_count: int,
) -> None:
    sample_text = ", ".join(sample_order)
    target_text = ", ".join(target_names)
    path.write_text(
        f"""# Spatial prediction diagnostics — {analysis_date}

This directory contains evaluation-only visualizations from held-out Ridge and
MLP predictions. No model was refit and no HEST asset was downloaded.

- Aligned observations: {observation_count:,}
- Samples: {sample_text}
- Targets: {target_text}
- Figures: {figure_count}

## Directory contents

- `spatial_maps/`: measured, Ridge, MLP, and residual maps on local H&E thumbnails.
- `diagnostics/`: calibration, score-distribution, and residual-distribution plots.
- `summary/`: per-sample metric heatmaps and MLP-versus-Ridge differences.
- `tables/calibration_by_sample.csv`: calibration and descriptive residual Moran's I.
- `tables/metrics_by_group_summary.csv`: group-level descriptive summaries.
- `tables/figure_manifest.csv`: complete figure index.
- `run_metadata.json`: source checksums and exact rendering configuration.

Spatial residual autocorrelation is descriptive and does not use spot-level
independence assumptions. These figures diagnose model behavior; they do not by
themselves establish biological mechanisms.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
