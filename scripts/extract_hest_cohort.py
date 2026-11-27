"""Sequentially download, embed, validate, and clean a HEST cohort."""

import argparse
import logging
from pathlib import Path

from immune_morphology.data.cohort import load_cohort_manifest
from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.data.hest import HestPatchSource
from immune_morphology.data.hest_assets import HestSampleAssetManager
from immune_morphology.encoders.uni import UNIEncoder
from immune_morphology.pipelines.extract_cohort import CohortEmbeddingPipeline
from immune_morphology.pipelines.extract_embeddings import EmbeddingExtractor


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Process a configured HEST cohort one sample at a time while bounding "
            "disk usage."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/hest_breast_visium.yaml"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/hest"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/features"))
    parser.add_argument(
        "--sample-id",
        action="append",
        dest="sample_ids",
        help="Optional included sample subset; repeat for multiple samples.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--minimum-free-gib",
        type=float,
        default=2.0,
        help="Refuse a new download below this free-space threshold.",
    )
    parser.add_argument(
        "--delete-patches-after-validation",
        action="store_true",
        help=(
            "Permanently delete each patch HDF5 only after its feature artifact "
            "passes checksum validation. Expression H5AD files are always retained."
        ),
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--list-samples",
        action="store_true",
        help="List included and excluded samples without downloading anything.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    manifest = load_cohort_manifest(args.manifest)
    if args.list_samples:
        print(f"Cohort: {manifest.name}")
        for sample in manifest.samples:
            print(f"include {sample.sample_id}: group={sample.group_id}")
        for sample in manifest.excluded_samples:
            print(f"exclude {sample.sample_id}: {sample.reason}")
        return

    selected = manifest.select(
        tuple(args.sample_ids) if args.sample_ids is not None else None
    )
    if args.minimum_free_gib < 0:
        raise ValueError("--minimum-free-gib must not be negative")

    asset_manager = HestSampleAssetManager(
        data_dir=args.data_dir,
        repo_id=manifest.dataset_repo_id,
        revision=manifest.dataset_revision,
        minimum_free_bytes=int(args.minimum_free_gib * 1024**3),
    )
    encoder = UNIEncoder(device=args.device)
    extractor = EmbeddingExtractor(
        patch_source=HestPatchSource(args.data_dir),
        encoder=encoder,
        batch_size=args.batch_size,
        show_progress=not args.no_progress,
    )
    pipeline = CohortEmbeddingPipeline(
        asset_manager=asset_manager,
        extractor=extractor,
        feature_store=Hdf5FeatureStore(args.feature_dir),
    )
    report = pipeline.run(
        (sample.sample_id for sample in selected),
        delete_patches_after_validation=args.delete_patches_after_validation,
        continue_on_error=not args.fail_fast,
    )
    logging.info(
        "Cohort extraction finished: %d extracted, %d skipped, "
        "%d patches deleted, %d failed",
        len(report.extracted),
        len(report.skipped),
        len(report.deleted_patches),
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
