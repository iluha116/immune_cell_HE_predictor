"""Evaluate held-out immune predictions as detection plus positive intensity."""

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
from immune_morphology.data.hest_metadata import load_hest_sample_metadata
from immune_morphology.evaluation.spatial_diagnostics import (
    load_prediction_comparison,
)
from immune_morphology.evaluation.zero_aware import (
    calculate_zero_aware_records,
    summarize_zero_aware_metrics,
)
from immune_morphology.evaluation.zero_aware_visualization import (
    render_zero_aware_figures,
)

logger = logging.getLogger(__name__)


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping for {context}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run zero-aware evaluation on existing held-out predictions.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/zero_aware_evaluation.yaml"),
    )
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        date.fromisoformat(args.date)
    except ValueError as error:
        raise ValueError("--date must use YYYY-MM-DD format") from error
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    raw_config = _mapping(
        args.config and yaml.safe_load(args.config.read_text()), "config"
    )
    inputs = _mapping(raw_config.get("inputs"), "inputs")
    data_config = _mapping(raw_config.get("data"), "data")
    evaluation = _mapping(raw_config.get("evaluation"), "evaluation")
    output_config = _mapping(raw_config.get("output"), "output")
    plot_config = _mapping(raw_config.get("plot"), "plot")
    ridge_path = Path(inputs["ridge_predictions"])
    mlp_path = Path(inputs["mlp_predictions"])
    manifest_path = Path(data_config["manifest"])
    signature_path = Path(data_config["signatures"])
    hest_dir = Path(data_config["hest_dir"])
    output_dir = args.output_dir or (
        Path(output_config["root"]) / args.date / "zero_aware_evaluation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_cohort_manifest(manifest_path)
    signatures = load_signature_set(signature_path)
    comparison = load_prediction_comparison(
        ridge_path,
        mlp_path,
        signatures.target_names,
    )
    records = calculate_zero_aware_records(
        comparison,
        signatures.target_names,
        minimum_positive_count=int(evaluation["minimum_positive_count"]),
    )
    record_frame = pd.DataFrame([asdict(record) for record in records])
    summary_frame = summarize_zero_aware_metrics(
        record_frame,
        bootstrap_replicates=int(evaluation["bootstrap_replicates"]),
        confidence_level=float(evaluation["confidence_level"]),
        seed=int(evaluation["seed"]),
    )

    group_order = tuple(dict.fromkeys(sample.group_id for sample in manifest.samples))
    group_labels: dict[str, str] = {}
    context_rows: list[dict[str, str]] = []
    for group_id in group_order:
        group_samples = tuple(
            sample for sample in manifest.samples if sample.group_id == group_id
        )
        metadata = tuple(
            load_hest_sample_metadata(
                hest_dir / "metadata" / f"{sample.sample_id}.json",
                sample.sample_id,
            )
            for sample in group_samples
        )
        sample_label = "+".join(sample.sample_id for sample in group_samples)
        group_labels[group_id] = sample_label
        context_rows.append(
            {
                "group_id": group_id,
                "sample_ids": ";".join(sample.sample_id for sample in group_samples),
                "plot_label": sample_label,
                "assay_context": ";".join(
                    dict.fromkeys(item.assay_context for item in metadata)
                ),
                "preservation_method": ";".join(
                    dict.fromkeys(item.preservation_method for item in metadata)
                ),
                "oncotree_code": ";".join(
                    dict.fromkeys(item.oncotree_code for item in metadata)
                ),
            }
        )
    context_frame = pd.DataFrame(context_rows)

    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    record_frame.to_csv(tables_dir / "zero_aware_by_group.csv", index=False)
    summary_frame.to_csv(tables_dir / "group_bootstrap_summary.csv", index=False)
    context_frame.to_csv(tables_dir / "group_context.csv", index=False)
    figure_paths = render_zero_aware_figures(
        record_frame,
        summary_frame,
        group_order=group_order,
        group_labels=group_labels,
        target_order=signatures.target_names,
        output_dir=output_dir / "figures",
        dpi=int(plot_config["dpi"]),
    )
    pd.DataFrame(
        {
            "category": "zero_aware_evaluation",
            "path": [str(path.relative_to(output_dir)) for path in figure_paths],
        }
    ).to_csv(tables_dir / "figure_manifest.csv", index=False)

    metadata = {
        "analysis_date": args.date,
        "config_path": str(args.config),
        "config": raw_config,
        "ridge_predictions": {
            "path": str(ridge_path),
            "sha256": _sha256(ridge_path),
        },
        "mlp_predictions": {
            "path": str(mlp_path),
            "sha256": _sha256(mlp_path),
        },
        "signature_fingerprint": signatures.fingerprint,
        "observation_count": len(comparison),
        "group_order": group_order,
        "group_labels": group_labels,
        "target_names": signatures.target_names,
        "record_count": len(record_frame),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    _write_report(
        output_dir / "README.md",
        analysis_date=args.date,
        observation_count=len(comparison),
        group_count=len(group_order),
        targets=signatures.target_names,
    )
    logger.info(
        "Saved zero-aware evaluation for %d held-out spots to %s",
        len(comparison),
        output_dir,
    )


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
    group_count: int,
    targets: tuple[str, ...],
) -> None:
    path.write_text(
        f"""# Zero-aware held-out evaluation - {analysis_date}

This evaluation reuses existing out-of-fold Ridge and MLP predictions. No model
was retrained. Detection means a measured signature score greater than zero, which
is equivalent to detecting at least one configured signature gene in the spot.

- Held-out observations: {observation_count:,}
- Biological groups: {group_count}
- Targets: {", ".join(targets)}

## Metrics

- Detection: AUROC, average precision, measured prevalence, and normalized average
  precision gain over the prevalence baseline.
- Positive intensity: Pearson, Spearman, RMSE, and prediction slope among spots
  with a measured score greater than zero.
- Uncertainty: percentile bootstrap intervals obtained by resampling biological
  groups, never individual spatial spots.

Results are descriptive with only six groups. A zero can reflect biological
absence, limited RNA capture, or assay design, so detection performance is not a
pure immune-cell-presence measurement.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
