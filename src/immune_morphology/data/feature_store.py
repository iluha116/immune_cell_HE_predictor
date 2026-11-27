"""Atomic HDF5 persistence for reusable image embeddings."""

import hashlib
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np

from immune_morphology.core.entities import (
    EmbeddingBatch,
    EncoderMetadata,
    FloatArray,
    SpotIdentifier,
)

SCHEMA_VERSION = 1


class FeatureStoreError(RuntimeError):
    """Base error for invalid or unusable feature artifacts."""


class CacheCompatibilityError(FeatureStoreError):
    """Raised when cached features were produced by a different encoder setup."""


class FeatureStoreCorruptionError(FeatureStoreError):
    """Raised when an artifact is incomplete or fails integrity validation."""


class FeatureSetAlreadyExistsError(FeatureStoreError):
    """Raised rather than silently replacing a completed feature artifact."""


class DuplicateSpotIdentifierError(FeatureStoreError):
    """Raised when a feature set contains repeated sample/barcode identities."""


def _encode_component(value: str) -> str:
    if not value:
        raise ValueError("Cache path components must not be empty")
    return quote(value, safe="-_.")


def _as_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _content_digest(
    sample_id: str,
    spot_ids: tuple[SpotIdentifier, ...],
    embeddings: FloatArray,
) -> str:
    digest = hashlib.sha256()
    for value in (sample_id, *(spot_id.barcode for spot_id in spot_ids)):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="little"))
        digest.update(encoded)
    canonical_embeddings = np.ascontiguousarray(embeddings, dtype="<f4")
    digest.update(canonical_embeddings.tobytes())
    return digest.hexdigest()


class Hdf5FeatureStore:
    """Store one complete feature matrix per sample in an atomic HDF5 artifact.

    HDF5 provides portable typed arrays and efficient partial access for future
    training workflows. A temporary file is fully written and validated before an
    atomic rename, so an interrupted extraction never appears as complete.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    def artifact_path(self, sample_id: str, encoder_name: str) -> Path:
        """Return the deterministic artifact path for diagnostics and tooling."""

        encoder_dir = _encode_component(encoder_name)
        sample_file = f"{_encode_component(sample_id)}.h5"
        return self._root / encoder_dir / sample_file

    def is_complete(
        self,
        sample_id: str,
        encoder: EncoderMetadata,
    ) -> bool:
        path = self.artifact_path(sample_id, encoder.name)
        if not path.exists():
            return False
        self._read_path(path, sample_id, encoder)
        return True

    def read_encoder_metadata(
        self,
        sample_id: str,
        encoder_name: str,
    ) -> EncoderMetadata:
        """Read cache metadata without importing or initializing an encoder."""

        path = self.artifact_path(sample_id, encoder_name)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            with h5py.File(str(path), "r") as handle:
                if int(handle.attrs["schema_version"]) != SCHEMA_VERSION:
                    raise CacheCompatibilityError(
                        f"Unsupported feature-store schema in {path}"
                    )
                if _as_text(handle.attrs["write_state"]) != "complete":
                    raise FeatureStoreCorruptionError(
                        f"Feature artifact is incomplete: {path}"
                    )
                if _as_text(handle.attrs["sample_id"]) != sample_id:
                    raise FeatureStoreCorruptionError(
                        f"Artifact sample ID does not match {sample_id!r}: {path}"
                    )
                metadata = EncoderMetadata(
                    name=_as_text(handle.attrs["encoder_name"]),
                    model_version=_as_text(handle.attrs["model_version"]),
                    embedding_dim=int(handle.attrs["embedding_dim"]),
                    preprocessing_fingerprint=_as_text(
                        handle.attrs["preprocessing_fingerprint"]
                    ),
                )
                if metadata.name != encoder_name:
                    raise FeatureStoreCorruptionError(
                        f"Artifact encoder name does not match {encoder_name!r}: {path}"
                    )
                return metadata
        except FeatureStoreError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise FeatureStoreCorruptionError(
                f"Invalid feature artifact at {path}: {error}"
            ) from error

    def save(
        self,
        sample_id: str,
        encoder: EncoderMetadata,
        batch: EmbeddingBatch,
    ) -> None:
        self._validate_batch(sample_id, encoder, batch)
        path = self.artifact_path(sample_id, encoder.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self._read_path(path, sample_id, encoder)
            raise FeatureSetAlreadyExistsError(
                f"Features already exist for {sample_id!r} and {encoder.name!r}"
            )

        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        try:
            self._write_path(temporary_path, sample_id, encoder, batch)
            self._read_path(temporary_path, sample_id, encoder)
            os.replace(temporary_path, path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    def load(
        self,
        sample_id: str,
        encoder: EncoderMetadata,
    ) -> EmbeddingBatch:
        path = self.artifact_path(sample_id, encoder.name)
        if not path.exists():
            raise FileNotFoundError(path)
        return self._read_path(path, sample_id, encoder)

    @staticmethod
    def _validate_batch(
        sample_id: str,
        encoder: EncoderMetadata,
        batch: EmbeddingBatch,
    ) -> None:
        if not batch.spot_ids:
            raise ValueError("Cannot store an empty feature set")
        if batch.embeddings.shape[1] != encoder.embedding_dim:
            raise ValueError(
                "Embedding dimension does not match encoder metadata: "
                f"{batch.embeddings.shape[1]} != {encoder.embedding_dim}"
            )
        if not np.isfinite(batch.embeddings).all():
            raise ValueError("Embeddings contain non-finite values")
        mismatched_samples = {
            spot_id.sample_id
            for spot_id in batch.spot_ids
            if spot_id.sample_id != sample_id
        }
        if mismatched_samples:
            raise ValueError(
                f"Feature set for {sample_id!r} contains other sample IDs: "
                f"{sorted(mismatched_samples)}"
            )
        if len(set(batch.spot_ids)) != len(batch.spot_ids):
            raise DuplicateSpotIdentifierError(
                f"Feature set for {sample_id!r} contains duplicate spot identifiers"
            )

    @staticmethod
    def _write_path(
        path: Path,
        sample_id: str,
        encoder: EncoderMetadata,
        batch: EmbeddingBatch,
    ) -> None:
        embeddings = np.ascontiguousarray(batch.embeddings, dtype=np.float32)
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(str(path), "w") as handle:
            handle.attrs["schema_version"] = SCHEMA_VERSION
            handle.attrs["write_state"] = "writing"
            handle.attrs["sample_id"] = sample_id
            handle.attrs["encoder_name"] = encoder.name
            handle.attrs["model_version"] = encoder.model_version
            handle.attrs["embedding_dim"] = encoder.embedding_dim
            handle.attrs["preprocessing_fingerprint"] = (
                encoder.preprocessing_fingerprint
            )
            handle.attrs["observation_count"] = len(batch.spot_ids)
            handle.attrs["created_at_utc"] = datetime.now(UTC).isoformat()
            handle.create_dataset(
                "embeddings",
                data=embeddings,
                compression="lzf",
                fletcher32=True,
                shuffle=True,
            )
            handle.create_dataset(
                "barcodes",
                data=np.asarray(
                    [spot_id.barcode for spot_id in batch.spot_ids],
                    dtype=object,
                ),
                dtype=string_dtype,
            )
            handle.attrs["content_sha256"] = _content_digest(
                sample_id,
                batch.spot_ids,
                embeddings,
            )
            handle.attrs["write_state"] = "complete"
            handle.flush()

    def _read_path(
        self,
        path: Path,
        sample_id: str,
        expected_encoder: EncoderMetadata,
    ) -> EmbeddingBatch:
        try:
            with h5py.File(str(path), "r") as handle:
                return self._read_handle(
                    handle,
                    path,
                    sample_id,
                    expected_encoder,
                )
        except FeatureStoreError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise FeatureStoreCorruptionError(
                f"Invalid feature artifact at {path}: {error}"
            ) from error

    def _read_handle(
        self,
        handle: h5py.File,
        path: Path,
        sample_id: str,
        expected_encoder: EncoderMetadata,
    ) -> EmbeddingBatch:
        if int(handle.attrs["schema_version"]) != SCHEMA_VERSION:
            raise CacheCompatibilityError(f"Unsupported feature-store schema in {path}")
        if _as_text(handle.attrs["write_state"]) != "complete":
            raise FeatureStoreCorruptionError(f"Feature artifact is incomplete: {path}")

        stored_sample_id = _as_text(handle.attrs["sample_id"])
        if stored_sample_id != sample_id:
            raise FeatureStoreCorruptionError(
                f"Artifact sample ID {stored_sample_id!r} does not match {sample_id!r}"
            )
        stored_encoder = EncoderMetadata(
            name=_as_text(handle.attrs["encoder_name"]),
            model_version=_as_text(handle.attrs["model_version"]),
            embedding_dim=int(handle.attrs["embedding_dim"]),
            preprocessing_fingerprint=_as_text(
                handle.attrs["preprocessing_fingerprint"]
            ),
        )
        if stored_encoder != expected_encoder:
            raise CacheCompatibilityError(
                "Cached encoder metadata is incompatible. "
                f"Expected {expected_encoder!r}, found {stored_encoder!r} at {path}"
            )

        embeddings = np.asarray(handle["embeddings"], dtype=np.float32)
        raw_barcodes = np.asarray(handle["barcodes"]).reshape(-1)
        barcodes = tuple(_as_text(barcode) for barcode in raw_barcodes)
        observation_count = int(handle.attrs["observation_count"])
        if embeddings.shape != (observation_count, expected_encoder.embedding_dim):
            raise FeatureStoreCorruptionError(
                f"Unexpected embedding shape {embeddings.shape} in {path}"
            )
        if len(barcodes) != observation_count:
            raise FeatureStoreCorruptionError(
                f"Barcode/embedding length mismatch in {path}"
            )

        spot_ids = tuple(
            SpotIdentifier(sample_id=sample_id, barcode=barcode) for barcode in barcodes
        )
        batch = EmbeddingBatch(spot_ids=spot_ids, embeddings=embeddings)
        self._validate_batch(sample_id, expected_encoder, batch)
        stored_digest = _as_text(handle.attrs["content_sha256"])
        actual_digest = _content_digest(sample_id, spot_ids, embeddings)
        if actual_digest != stored_digest:
            raise FeatureStoreCorruptionError(
                f"Feature artifact failed its content checksum: {path}"
            )
        return batch
