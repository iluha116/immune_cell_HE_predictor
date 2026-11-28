"""Audit cohort composition and provisional immune-signature label quality."""

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from immune_morphology.biology.signatures import load_signature_set
from immune_morphology.data.cohort import load_cohort_manifest
from immune_morphology.data.hest_expression_qc import HestExpressionQcSource
from immune_morphology.data.hest_metadata import load_hest_sample_metadata
from immune_morphology.evaluation.target_qc_visualization import (
    render_target_qc_figures,
)
from immune_morphology.pipelines.audit_targets import TargetQualityAuditor

logger = logging.getLogger(__name__)


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping for {context}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit raw expression, cohort metadata, and immune targets.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/target_qc.yaml"),
    )
    parser.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="Output folder name in YYYY-MM-DD format.",
    )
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

    raw_config = _mapping(yaml.safe_load(args.config.read_text()), "config")
    data_config = _mapping(raw_config.get("data"), "data")
    normalization = _mapping(raw_config.get("normalization"), "normalization")
    thresholds = _mapping(raw_config.get("quality_flags"), "quality_flags")
    output_config = _mapping(raw_config.get("output"), "output")
    plot_config = _mapping(raw_config.get("plot"), "plot")
    manifest_path = Path(data_config["manifest"])
    signature_path = Path(data_config["signatures"])
    hest_dir = Path(data_config["hest_dir"])
    output_dir = args.output_dir or (
        Path(output_config["root"]) / args.date / "target_qc"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_cohort_manifest(manifest_path)
    signatures = load_signature_set(signature_path)
    sample_order = tuple(sample.sample_id for sample in manifest.samples)
    source = HestExpressionQcSource(hest_dir)
    auditor = TargetQualityAuditor(
        source,
        signatures,
        target_sum=float(normalization["target_sum"]),
    )
    audit = auditor.run(sample_order)

    sample_qc_frame = pd.DataFrame([asdict(result.sample) for result in audit.samples])
    gene_frame = pd.DataFrame(
        [asdict(record) for result in audit.samples for record in result.genes]
    )
    signature_frame = pd.DataFrame(
        [asdict(record) for result in audit.samples for record in result.signatures]
    )
    correlation_frame = pd.DataFrame(
        [asdict(record) for result in audit.samples for record in result.correlations]
    )
    spot_frames: list[pd.DataFrame] = []
    for result in audit.samples:
        frame = pd.DataFrame(
            {
                "sample_id": result.sample.sample_id,
                "barcode": result.barcodes,
                "library_size": result.library_sizes,
                "detected_gene_count": result.detected_gene_counts,
            }
        )
        for target_index, target_name in enumerate(result.target_names):
            frame[target_name] = result.target_scores[:, target_index]
        spot_frames.append(frame)
    spot_frame = pd.concat(spot_frames, ignore_index=True)

    manifest_by_id = {sample.sample_id: sample for sample in manifest.samples}
    metadata_rows: list[dict[str, object]] = []
    for sample_id in sample_order:
        manifest_sample = manifest_by_id[sample_id]
        metadata = load_hest_sample_metadata(
            hest_dir / "metadata" / f"{sample_id}.json",
            sample_id,
        )
        row = asdict(metadata)
        row.update(
            {
                "group_id": manifest_sample.group_id,
                "manifest_preservation_method": (manifest_sample.preservation_method),
                "manifest_notes": manifest_sample.notes,
            }
        )
        metadata_rows.append(row)
    metadata_frame = pd.DataFrame(metadata_rows)

    candidate_genes = _string_tuple(
        data_config.get("candidate_genes", []),
        "data.candidate_genes",
    )
    coverage_genes = tuple(dict.fromkeys(signatures.gene_names + candidate_genes))
    signature_membership = {
        gene: signature.name
        for signature in signatures.signatures
        for gene in signature.genes
    }
    coverage_rows: list[dict[str, object]] = []
    for sample_id in sample_order:
        coverage = source.gene_coverage(sample_id, coverage_genes)
        for gene in coverage_genes:
            coverage_rows.append(
                {
                    "sample_id": sample_id,
                    "gene": gene,
                    "signature_name": signature_membership.get(
                        gene,
                        "candidate_only",
                    ),
                    "included_in_v2_score": gene in signature_membership,
                    "present": coverage[gene],
                }
            )
    coverage_frame = pd.DataFrame(coverage_rows)
    flags_frame = _quality_flags(
        coverage_frame,
        gene_frame,
        signature_frame,
        low_detection=float(thresholds["low_gene_detection_fraction"]),
        high_zero=float(thresholds["high_all_genes_zero_fraction"]),
        strong_technical=float(thresholds["strong_absolute_technical_correlation"]),
    )

    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "cohort_metadata.csv": metadata_frame,
        "sample_expression_qc.csv": sample_qc_frame,
        "gene_coverage.csv": coverage_frame,
        "gene_qc.csv": gene_frame,
        "signature_qc.csv": signature_frame,
        "within_signature_gene_correlations.csv": correlation_frame,
        "qc_flags.csv": flags_frame,
    }
    for filename, frame in tables.items():
        frame.to_csv(tables_dir / filename, index=False)
    spot_frame.to_csv(
        tables_dir / "spot_target_scores.csv.gz",
        index=False,
        compression="gzip",
    )

    figure_paths = render_target_qc_figures(
        sample_qc_frame,
        gene_frame,
        signature_frame,
        spot_frame,
        sample_order=sample_order,
        target_order=signatures.target_names,
        output_dir=output_dir / "figures",
        dpi=int(plot_config["dpi"]),
    )
    pd.DataFrame(
        {
            "category": "target_qc",
            "path": [str(path.relative_to(output_dir)) for path in figure_paths],
        }
    ).to_csv(tables_dir / "figure_manifest.csv", index=False)

    source_files = {
        sample_id: {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "modified_time_ns": path.stat().st_mtime_ns,
        }
        for sample_id in sample_order
        for path in (hest_dir / "st" / f"{sample_id}.h5ad",)
    }
    run_metadata = {
        "analysis_date": args.date,
        "config_path": str(args.config),
        "config": raw_config,
        "manifest_sha256": _sha256(manifest_path),
        "signature_sha256": _sha256(signature_path),
        "signature_fingerprint": signatures.fingerprint,
        "signature_version": signatures.version,
        "sample_order": sample_order,
        "target_names": signatures.target_names,
        "observation_count": audit.observation_count,
        "flag_count": len(flags_frame),
        "source_files": source_files,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )
    _write_report(
        output_dir / "README.md",
        analysis_date=args.date,
        sample_count=len(sample_order),
        observation_count=audit.observation_count,
        targets=signatures.target_names,
        flag_count=len(flags_frame),
    )
    logger.info(
        "Saved target audit for %d spots across %d samples to %s",
        audit.observation_count,
        len(sample_order),
        output_dir,
    )


def _string_tuple(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise TypeError(f"Expected a list of strings for {context}")
    return tuple(value)


def _quality_flags(
    coverage: pd.DataFrame,
    genes: pd.DataFrame,
    signatures: pd.DataFrame,
    *,
    low_detection: float,
    high_zero: float,
    strong_technical: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in coverage.loc[~coverage["present"]].itertuples(index=False):
        rows.append(
            {
                "sample_id": row.sample_id,
                "entity": row.gene,
                "flag": "missing_gene_identifier",
                "value": 0.0,
                "threshold": 1.0,
                "detail": row.signature_name,
            }
        )
    for row in genes.loc[genes["detection_fraction"] < low_detection].itertuples(
        index=False
    ):
        rows.append(
            {
                "sample_id": row.sample_id,
                "entity": row.gene,
                "flag": "low_gene_detection",
                "value": row.detection_fraction,
                "threshold": low_detection,
                "detail": row.signature_name,
            }
        )
    for row in signatures.loc[
        signatures["all_genes_zero_fraction"] > high_zero
    ].itertuples(index=False):
        rows.append(
            {
                "sample_id": row.sample_id,
                "entity": row.signature_name,
                "flag": "high_signature_zero_fraction",
                "value": row.all_genes_zero_fraction,
                "threshold": high_zero,
                "detail": "all configured genes zero in a spot",
            }
        )
    technical_columns = (
        "spearman_log_library_size",
        "spearman_detected_genes",
    )
    for row in signatures.itertuples(index=False):
        for column in technical_columns:
            value = float(getattr(row, column))
            if np.isfinite(value) and abs(value) >= strong_technical:
                rows.append(
                    {
                        "sample_id": row.sample_id,
                        "entity": row.signature_name,
                        "flag": "strong_technical_association",
                        "value": value,
                        "threshold": strong_technical,
                        "detail": column,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=("sample_id", "entity", "flag", "value", "threshold", "detail"),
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
    sample_count: int,
    observation_count: int,
    targets: tuple[str, ...],
    flag_count: int,
) -> None:
    path.write_text(
        f"""# Immune-target quality audit — {analysis_date}

This audit reads retained HEST raw-count matrices and local metadata. It does not
load UNI, image patches, or model weights, and it does not fit a prediction model.

- Samples: {sample_count}
- Spatial spots: {observation_count:,}
- Signature targets: {", ".join(targets)}
- Threshold-based review flags: {flag_count}

## Contents

- `tables/cohort_metadata.csv`: tissue, preservation, assay-context, and grouping
  fields. `assay_context` is a coarse label derived from HEST title/subseries text.
- `tables/sample_expression_qc.csv`: raw library-size and detected-gene summaries.
- `tables/gene_coverage.csv`: cohort-wide identifier coverage, including candidate
  genes not used in v2 scoring.
- `tables/gene_qc.csv`: detection, counts, normalized expression, and contribution.
- `tables/signature_qc.csv`: sparsity, distributions, within-signature coherence,
  and correlations with technical depth.
- `tables/within_signature_gene_correlations.csv`: pairwise normalized-gene
  correlations within each multi-gene signature.
- `tables/spot_target_scores.csv.gz`: barcode-preserving scores used for plots.
- `tables/qc_flags.csv`: descriptive threshold flags configured in the YAML file.
- `figures/`: cohort, gene, target, sparsity, and technical-association plots.
- `run_metadata.json`: exact config, fingerprints, source sizes, and modification
  times.

Flags identify cases requiring review; they are not pass/fail biological labels.
These provisional scores mix cell abundance, cell state, capture efficiency, and
spot composition. They are not direct cell-type proportions or cell-intrinsic
functional measurements.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
