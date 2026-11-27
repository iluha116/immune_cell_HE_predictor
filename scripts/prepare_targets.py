"""Prepare versioned immune-signature targets from HEST expression files."""

import argparse
import logging
from pathlib import Path

from immune_morphology.biology.signatures import load_signature_set
from immune_morphology.core.entities import TargetMetadata
from immune_morphology.data.cohort import load_cohort_manifest
from immune_morphology.data.hest_expression import HestExpressionSource
from immune_morphology.data.target_store import Hdf5TargetStore
from immune_morphology.pipelines.prepare_targets import TargetPreparationPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate raw HEST counts and prepare immune-signature targets."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/hest_breast_visium.yaml"),
    )
    parser.add_argument(
        "--signatures",
        type=Path,
        default=Path("configs/signatures.yaml"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/hest"))
    parser.add_argument("--target-dir", type=Path, default=Path("data/targets"))
    parser.add_argument("--target-sum", type=float, default=10_000.0)
    parser.add_argument("--sample-id", action="append", dest="sample_ids")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    manifest = load_cohort_manifest(args.manifest)
    signatures = load_signature_set(args.signatures)
    selected = manifest.select(
        tuple(args.sample_ids) if args.sample_ids is not None else None
    )
    metadata = TargetMetadata(
        target_names=signatures.target_names,
        signature_fingerprint=signatures.fingerprint,
        normalization_method="library_size_log1p_mean",
        normalization_version=1,
        target_sum=args.target_sum,
        dataset_revision=manifest.dataset_revision,
    )
    pipeline = TargetPreparationPipeline(
        expression_source=HestExpressionSource(args.data_dir),
        target_store=Hdf5TargetStore(args.target_dir),
        signatures=signatures,
        metadata=metadata,
    )
    report = pipeline.run(
        ((sample.sample_id, sample.group_id) for sample in selected),
        continue_on_error=not args.fail_fast,
    )
    logging.info(
        "Target preparation finished: %d completed, %d skipped, %d failed",
        len(report.completed),
        len(report.skipped),
        len(report.failures),
    )
    for failure in report.failures:
        logging.error(
            "%s failed with %s: %s",
            failure.sample_id,
            failure.error_type,
            failure.message,
        )
    if not report.succeeded:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
