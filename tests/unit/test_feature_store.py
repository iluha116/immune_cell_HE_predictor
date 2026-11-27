from pathlib import Path

import h5py
import numpy as np
import pytest

from immune_morphology.core.entities import (
    EmbeddingBatch,
    EncoderMetadata,
    SpotIdentifier,
)
from immune_morphology.data.feature_store import (
    CacheCompatibilityError,
    DuplicateSpotIdentifierError,
    FeatureSetAlreadyExistsError,
    FeatureStoreCorruptionError,
    Hdf5FeatureStore,
)


@pytest.fixture
def encoder_metadata() -> EncoderMetadata:
    return EncoderMetadata(
        name="test-encoder",
        model_version="weights-v1",
        embedding_dim=3,
        preprocessing_fingerprint="preprocessing-sha256",
    )


def make_batch(
    sample_id: str = "sample/one",
    barcodes: tuple[str, ...] = ("barcode-c", "barcode-a", "barcode-b"),
) -> EmbeddingBatch:
    embeddings = np.arange(len(barcodes) * 3, dtype=np.float32).reshape(
        len(barcodes), 3
    )
    return EmbeddingBatch(
        spot_ids=tuple(
            SpotIdentifier(sample_id=sample_id, barcode=barcode) for barcode in barcodes
        ),
        embeddings=embeddings,
    )


def test_feature_store_round_trip_preserves_ids_and_order(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    batch = make_batch()

    store.save("sample/one", encoder_metadata, batch)
    stored_metadata = store.read_encoder_metadata(
        "sample/one",
        encoder_metadata.name,
    )
    loaded = store.load("sample/one", stored_metadata)

    assert stored_metadata == encoder_metadata
    assert loaded.spot_ids == batch.spot_ids
    np.testing.assert_array_equal(loaded.embeddings, batch.embeddings)
    assert store.is_complete("sample/one", encoder_metadata)
    assert store.artifact_path("sample/one", encoder_metadata.name).is_file()


def test_feature_store_detects_incompatible_cache(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    store.save("sample/one", encoder_metadata, make_batch())
    changed_encoder = EncoderMetadata(
        name=encoder_metadata.name,
        model_version="weights-v2",
        embedding_dim=encoder_metadata.embedding_dim,
        preprocessing_fingerprint=encoder_metadata.preprocessing_fingerprint,
    )

    with pytest.raises(CacheCompatibilityError, match="incompatible"):
        store.load("sample/one", changed_encoder)


def test_feature_store_rejects_duplicate_identifiers(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    duplicate_batch = make_batch(barcodes=("same", "same"))

    with pytest.raises(DuplicateSpotIdentifierError, match="duplicate"):
        store.save("sample/one", encoder_metadata, duplicate_batch)


def test_feature_store_rejects_wrong_embedding_dimension(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    batch = EmbeddingBatch(
        spot_ids=(SpotIdentifier("sample", "barcode"),),
        embeddings=np.ones((1, 2), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="dimension"):
        store.save("sample", encoder_metadata, batch)


def test_feature_store_detects_incomplete_artifact(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    path = store.artifact_path("sample", encoder_metadata.name)
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_version"] = 1
        handle.attrs["write_state"] = "writing"

    with pytest.raises(FeatureStoreCorruptionError, match="incomplete"):
        store.is_complete("sample", encoder_metadata)


def test_feature_store_detects_modified_contents(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    store.save("sample/one", encoder_metadata, make_batch())
    path = store.artifact_path("sample/one", encoder_metadata.name)
    with h5py.File(path, "r+") as handle:
        handle["embeddings"][0, 0] = np.float32(999.0)

    with pytest.raises(FeatureStoreCorruptionError, match="checksum"):
        store.load("sample/one", encoder_metadata)


def test_feature_store_never_silently_overwrites(
    tmp_path: Path,
    encoder_metadata: EncoderMetadata,
) -> None:
    store = Hdf5FeatureStore(tmp_path)
    batch = make_batch()
    store.save("sample/one", encoder_metadata, batch)

    with pytest.raises(FeatureSetAlreadyExistsError, match="already exist"):
        store.save("sample/one", encoder_metadata, batch)
