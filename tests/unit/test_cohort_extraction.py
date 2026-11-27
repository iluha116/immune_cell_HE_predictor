from collections.abc import Iterator
from pathlib import Path

import numpy as np

from immune_morphology.core.entities import (
    EncoderMetadata,
    FloatArray,
    ImageArray,
    PatchBatch,
    SampleAssets,
    SpotIdentifier,
)
from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.pipelines.extract_cohort import CohortEmbeddingPipeline
from immune_morphology.pipelines.extract_embeddings import EmbeddingExtractor


class FakeAssetManager:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.acquired: list[str] = []
        self.deleted: list[str] = []

    def acquire(self, sample_id: str) -> SampleAssets:
        self.acquired.append(sample_id)
        return SampleAssets(
            sample_id=sample_id,
            patch_path=self.root / "patches" / f"{sample_id}.h5",
            expression_path=self.root / "st" / f"{sample_id}.h5ad",
        )

    def delete_patch(self, sample_id: str) -> bool:
        self.deleted.append(sample_id)
        return True


class FakePatchSource:
    def __init__(self, failing_sample: str | None = None) -> None:
        self.failing_sample = failing_sample

    def iter_batches(
        self,
        sample_id: str,
        batch_size: int,
    ) -> Iterator[PatchBatch]:
        if sample_id == self.failing_sample:
            raise RuntimeError("synthetic patch failure")
        yield PatchBatch(
            spot_ids=(
                SpotIdentifier(sample_id, "barcode-2"),
                SpotIdentifier(sample_id, "barcode-1"),
            ),
            images=np.zeros((2, 8, 8, 3), dtype=np.uint8),
        )


class FakeEncoder:
    @property
    def metadata(self) -> EncoderMetadata:
        return EncoderMetadata(
            name="fake",
            model_version="v1",
            embedding_dim=2,
            preprocessing_fingerprint="fake-transform",
        )

    def encode(self, images: ImageArray) -> FloatArray:
        return np.ones((len(images), 2), dtype=np.float32)


def make_pipeline(
    tmp_path: Path,
    patch_source: FakePatchSource | None = None,
) -> tuple[CohortEmbeddingPipeline, FakeAssetManager, Hdf5FeatureStore]:
    assets = FakeAssetManager(tmp_path / "data")
    encoder = FakeEncoder()
    extractor = EmbeddingExtractor(
        patch_source=patch_source or FakePatchSource(),
        encoder=encoder,
    )
    store = Hdf5FeatureStore(tmp_path / "features")
    return (
        CohortEmbeddingPipeline(assets, extractor, store),
        assets,
        store,
    )


def test_cohort_pipeline_extracts_validates_and_cleans_sequentially(
    tmp_path: Path,
) -> None:
    pipeline, assets, store = make_pipeline(tmp_path)

    report = pipeline.run(
        ["sample-a", "sample-b"],
        delete_patches_after_validation=True,
    )

    assert report.succeeded
    assert report.extracted == ("sample-a", "sample-b")
    assert report.deleted_patches == ("sample-a", "sample-b")
    assert assets.acquired == ["sample-a", "sample-b"]
    assert assets.deleted == ["sample-a", "sample-b"]
    metadata = FakeEncoder().metadata
    assert store.is_complete("sample-a", metadata)
    assert store.is_complete("sample-b", metadata)


def test_cohort_pipeline_skips_valid_cache_without_acquiring_source(
    tmp_path: Path,
) -> None:
    pipeline, assets, _ = make_pipeline(tmp_path)
    first = pipeline.run(
        ["sample"],
        delete_patches_after_validation=False,
    )
    assets.acquired.clear()
    assets.deleted.clear()

    second = pipeline.run(
        ["sample"],
        delete_patches_after_validation=True,
    )

    assert first.extracted == ("sample",)
    assert second.skipped == ("sample",)
    assert second.deleted_patches == ("sample",)
    assert assets.acquired == []
    assert assets.deleted == ["sample"]


def test_cohort_pipeline_retains_failed_sample_and_continues(tmp_path: Path) -> None:
    pipeline, assets, _ = make_pipeline(
        tmp_path,
        patch_source=FakePatchSource(failing_sample="bad"),
    )

    report = pipeline.run(
        ["bad", "good"],
        delete_patches_after_validation=True,
    )

    assert report.extracted == ("good",)
    assert [failure.sample_id for failure in report.failures] == ["bad"]
    assert assets.acquired == ["bad", "good"]
    assert assets.deleted == ["good"]
