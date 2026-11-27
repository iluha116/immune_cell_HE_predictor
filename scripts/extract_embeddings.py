import argparse
import logging
from pathlib import Path

from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.data.hest import HestPatchSource
from immune_morphology.encoders.uni import UNIEncoder
from immune_morphology.pipelines.extract_embeddings import EmbeddingExtractor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract versioned UNI embeddings from HEST patch files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="HEST root containing the patches/ directory.",
    )
    parser.add_argument(
        "--sample-id",
        action="append",
        dest="sample_ids",
        required=True,
        help="Sample to process; repeat this option for multiple samples.",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        required=True,
        help="Destination for portable per-sample HDF5 feature artifacts.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device such as cpu, mps, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first failed sample instead of reporting all failures.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable per-batch progress bars.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    patch_source = HestPatchSource(data_dir=args.data_dir)
    encoder = UNIEncoder(device=args.device)
    feature_store = Hdf5FeatureStore(root=args.feature_dir)
    extractor = EmbeddingExtractor(
        patch_source=patch_source,
        encoder=encoder,
        batch_size=args.batch_size,
        show_progress=not args.no_progress,
    )
    report = extractor.extract_to_store(
        sample_ids=args.sample_ids,
        feature_store=feature_store,
        continue_on_error=not args.fail_fast,
    )
    logging.info(
        "Extraction finished: %d completed, %d skipped, %d failed",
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
