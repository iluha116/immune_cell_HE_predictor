from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from immune_morphology.core.entities import (
    EncoderMetadata,
    FloatArray,
    ImageArray,
    PatchBatch,
    SpotIdentifier,
)
from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.pipelines.extract_embeddings import EmbeddingExtractor


class FakePatchSource:
    def __init__(self, *, empty: bool = False) -> None:
        self.empty = empty
        self.calls = 0

    def iter_batches(
        self,
        sample_id: str,
        batch_size: int,
    ) -> Iterator[PatchBatch]:
        self.calls += 1
        if self.empty:
            return
        yield PatchBatch(
            spot_ids=(
                SpotIdentifier(sample_id, "B"),
                SpotIdentifier(sample_id, "A"),
            ),
            images=np.zeros((2, 16, 16, 3), dtype=np.uint8),
        )
        yield PatchBatch(
            spot_ids=(SpotIdentifier(sample_id, "C"),),
            images=np.zeros((1, 16, 16, 3), dtype=np.uint8),
        )


class FakeEncoder:
    def __init__(self, *, returned_dim: int = 4) -> None:
        self.returned_dim = returned_dim
        self.calls = 0

    @property
    def metadata(self) -> EncoderMetadata:
        return EncoderMetadata(
            name="fake",
            model_version="test-v1",
            embedding_dim=4,
            preprocessing_fingerprint="rgb-test-transform-v1",
        )

    def encode(self, images: ImageArray) -> FloatArray:
        self.calls += 1
        return np.full(
            (len(images), self.returned_dim),
            fill_value=self.calls,
            dtype=np.float32,
        )


def test_embedding_extractor_preserves_barcode_order() -> None:
    extractor = EmbeddingExtractor(
        patch_source=FakePatchSource(),
        encoder=FakeEncoder(),
        batch_size=2,
    )

    result = extractor.extract("test_sample")

    assert result.embeddings.shape == (3, 4)
    assert [spot_id.barcode for spot_id in result.spot_ids] == ["B", "A", "C"]
    np.testing.assert_array_equal(
        result.embeddings,
        np.asarray(
            [
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0, 2.0],
            ],
            dtype=np.float32,
        ),
    )


def test_embedding_extractor_rejects_unexpected_dimension() -> None:
    extractor = EmbeddingExtractor(
        patch_source=FakePatchSource(),
        encoder=FakeEncoder(returned_dim=3),
    )

    with pytest.raises(ValueError, match="unexpected shape"):
        extractor.extract("test_sample")


def test_embedding_extractor_rejects_empty_sample() -> None:
    extractor = EmbeddingExtractor(
        patch_source=FakePatchSource(empty=True),
        encoder=FakeEncoder(),
    )

    with pytest.raises(ValueError, match="No patches found"):
        extractor.extract("empty_sample")


def test_extraction_saves_then_skips_completed_sample(tmp_path: Path) -> None:
    patch_source = FakePatchSource()
    encoder = FakeEncoder()
    extractor = EmbeddingExtractor(patch_source=patch_source, encoder=encoder)
    store = Hdf5FeatureStore(tmp_path / "features")

    first_report = extractor.extract_to_store(["sample"], store)
    second_report = extractor.extract_to_store(["sample"], store)

    assert first_report.completed == ("sample",)
    assert first_report.succeeded
    assert second_report.skipped == ("sample",)
    assert second_report.succeeded
    assert patch_source.calls == 1
    assert encoder.calls == 2


def test_extraction_reports_failure_and_continues(tmp_path: Path) -> None:
    extractor = EmbeddingExtractor(
        patch_source=FakePatchSource(empty=True),
        encoder=FakeEncoder(),
    )
    store = Hdf5FeatureStore(tmp_path / "features")

    report = extractor.extract_to_store(["empty-a", "empty-b"], store)

    assert not report.succeeded
    assert [failure.sample_id for failure in report.failures] == [
        "empty-a",
        "empty-b",
    ]
    assert all(failure.error_type == "ValueError" for failure in report.failures)
