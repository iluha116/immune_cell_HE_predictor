"""Atomic HDF5 persistence for prepared immune-signature targets."""

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import h5py
import numpy as np

from immune_morphology.core.entities import (
    SpotIdentifier,
    TargetBatch,
    TargetMetadata,
)

TARGET_SCHEMA_VERSION = 1


class TargetStoreError(RuntimeError):
    """Base error for invalid or unusable target artifacts."""


class TargetCompatibilityError(TargetStoreError):
    """Raised when prepared targets use a different configuration."""


class TargetCorruptionError(TargetStoreError):
    """Raised when a target artifact is incomplete or corrupted."""


class TargetSetAlreadyExistsError(TargetStoreError):
    """Raised rather than replacing a validated target artifact."""


def _component(value: str) -> str:
    if not value:
        raise ValueError("Target path components must not be empty")
    return quote(value, safe="-_.")


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _update_string(digest: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, byteorder="little"))
    digest.update(encoded)


def _content_digest(batch: TargetBatch) -> str:
    digest = hashlib.sha256()
    _update_string(digest, batch.group_id)
    for name in batch.target_names:
        _update_string(digest, name)
    for spot_id in batch.spot_ids:
        _update_string(digest, spot_id.sample_id)
        _update_string(digest, spot_id.barcode)
    for array, dtype in (
        (batch.targets, "<f4"),
        (batch.library_sizes, "<f4"),
        (batch.array_coordinates, "<i8"),
        (batch.pixel_coordinates, "<f4"),
    ):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


class Hdf5TargetStore:
    """Store one checksummed prepared-target artifact per sample."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def artifact_path(self, sample_id: str) -> Path:
        return self._root / f"{_component(sample_id)}.h5"

    def read_metadata(self, sample_id: str) -> TargetMetadata:
        """Read target metadata without loading target matrices."""

        path = self.artifact_path(sample_id)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            with h5py.File(str(path), "r") as handle:
                self._validate_header(handle, path, sample_id)
                return self._metadata_from_handle(handle)
        except TargetStoreError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise TargetCorruptionError(
                f"Invalid target artifact at {path}: {error}"
            ) from error

    def is_complete(self, sample_id: str, metadata: TargetMetadata) -> bool:
        path = self.artifact_path(sample_id)
        if not path.exists():
            return False
        self._read_path(path, sample_id, metadata)
        return True

    def save(
        self,
        sample_id: str,
        metadata: TargetMetadata,
        batch: TargetBatch,
    ) -> None:
        self._validate_batch(sample_id, metadata, batch)
        path = self.artifact_path(sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self._read_path(path, sample_id, metadata)
            raise TargetSetAlreadyExistsError(
                f"Prepared targets already exist for {sample_id!r}"
            )
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        try:
            self._write_path(temporary_path, sample_id, metadata, batch)
            self._read_path(temporary_path, sample_id, metadata)
            os.replace(temporary_path, path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    def load(self, sample_id: str, metadata: TargetMetadata) -> TargetBatch:
        path = self.artifact_path(sample_id)
        if not path.exists():
            raise FileNotFoundError(path)
        return self._read_path(path, sample_id, metadata)

    @staticmethod
    def _validate_batch(
        sample_id: str,
        metadata: TargetMetadata,
        batch: TargetBatch,
    ) -> None:
        if not batch.spot_ids:
            raise ValueError("Cannot store an empty target set")
        if batch.target_names != metadata.target_names:
            raise ValueError("Target names do not match target metadata")
        if any(spot_id.sample_id != sample_id for spot_id in batch.spot_ids):
            raise ValueError(f"Target set for {sample_id!r} contains another sample")
        for name, array in (
            ("targets", batch.targets),
            ("library_sizes", batch.library_sizes),
            ("pixel_coordinates", batch.pixel_coordinates),
        ):
            if not np.isfinite(array).all():
                raise ValueError(f"Prepared {name} contain non-finite values")
        if np.any(batch.library_sizes <= 0):
            raise ValueError("Prepared targets contain non-positive library sizes")

    @staticmethod
    def _write_path(
        path: Path,
        sample_id: str,
        metadata: TargetMetadata,
        batch: TargetBatch,
    ) -> None:
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(str(path), "w") as handle:
            handle.attrs["schema_version"] = TARGET_SCHEMA_VERSION
            handle.attrs["write_state"] = "writing"
            handle.attrs["sample_id"] = sample_id
            handle.attrs["group_id"] = batch.group_id
            handle.attrs["target_names_json"] = json.dumps(metadata.target_names)
            handle.attrs["signature_fingerprint"] = metadata.signature_fingerprint
            handle.attrs["normalization_method"] = metadata.normalization_method
            handle.attrs["normalization_version"] = metadata.normalization_version
            handle.attrs["target_sum"] = metadata.target_sum
            handle.attrs["dataset_revision"] = metadata.dataset_revision
            handle.attrs["observation_count"] = len(batch.spot_ids)
            handle.attrs["created_at_utc"] = datetime.now(UTC).isoformat()
            handle.create_dataset(
                "barcodes",
                data=np.asarray(
                    [spot_id.barcode for spot_id in batch.spot_ids],
                    dtype=object,
                ),
                dtype=string_dtype,
            )
            for name, data in (
                ("targets", np.asarray(batch.targets, dtype=np.float32)),
                (
                    "library_sizes",
                    np.asarray(batch.library_sizes, dtype=np.float32),
                ),
                (
                    "array_coordinates",
                    np.asarray(batch.array_coordinates, dtype=np.int64),
                ),
                (
                    "pixel_coordinates",
                    np.asarray(batch.pixel_coordinates, dtype=np.float32),
                ),
            ):
                handle.create_dataset(
                    name,
                    data=data,
                    compression="lzf",
                    fletcher32=True,
                    shuffle=True,
                )
            handle.attrs["content_sha256"] = _content_digest(batch)
            handle.attrs["write_state"] = "complete"
            handle.flush()

    def _read_path(
        self,
        path: Path,
        sample_id: str,
        expected_metadata: TargetMetadata,
    ) -> TargetBatch:
        try:
            with h5py.File(str(path), "r") as handle:
                self._validate_header(handle, path, sample_id)
                metadata = self._metadata_from_handle(handle)
                if metadata != expected_metadata:
                    raise TargetCompatibilityError(
                        "Prepared-target metadata is incompatible. "
                        f"Expected {expected_metadata!r}, found {metadata!r} at {path}"
                    )
                batch = self._batch_from_handle(handle, sample_id, metadata)
                self._validate_batch(sample_id, metadata, batch)
                actual_digest = _content_digest(batch)
                stored_digest = _text(handle.attrs["content_sha256"])
                if actual_digest != stored_digest:
                    raise TargetCorruptionError(
                        f"Target artifact failed its content checksum: {path}"
                    )
                return batch
        except TargetStoreError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise TargetCorruptionError(
                f"Invalid target artifact at {path}: {error}"
            ) from error

    @staticmethod
    def _validate_header(handle: h5py.File, path: Path, sample_id: str) -> None:
        if int(handle.attrs["schema_version"]) != TARGET_SCHEMA_VERSION:
            raise TargetCompatibilityError(f"Unsupported target schema in {path}")
        if _text(handle.attrs["write_state"]) != "complete":
            raise TargetCorruptionError(f"Target artifact is incomplete: {path}")
        if _text(handle.attrs["sample_id"]) != sample_id:
            raise TargetCorruptionError(
                f"Target artifact sample does not match {sample_id!r}: {path}"
            )

    @staticmethod
    def _metadata_from_handle(handle: h5py.File) -> TargetMetadata:
        names = json.loads(_text(handle.attrs["target_names_json"]))
        if not isinstance(names, list) or not all(
            isinstance(name, str) for name in names
        ):
            raise TargetCorruptionError("Invalid target names in target artifact")
        return TargetMetadata(
            target_names=tuple(names),
            signature_fingerprint=_text(handle.attrs["signature_fingerprint"]),
            normalization_method=_text(handle.attrs["normalization_method"]),
            normalization_version=int(handle.attrs["normalization_version"]),
            target_sum=float(handle.attrs["target_sum"]),
            dataset_revision=_text(handle.attrs["dataset_revision"]),
        )

    @staticmethod
    def _batch_from_handle(
        handle: h5py.File,
        sample_id: str,
        metadata: TargetMetadata,
    ) -> TargetBatch:
        barcodes = tuple(
            _text(value) for value in np.asarray(handle["barcodes"]).reshape(-1)
        )
        observation_count = int(handle.attrs["observation_count"])
        if len(barcodes) != observation_count:
            raise TargetCorruptionError("Barcode count does not match target rows")
        return TargetBatch(
            spot_ids=tuple(
                SpotIdentifier(sample_id=sample_id, barcode=barcode)
                for barcode in barcodes
            ),
            group_id=_text(handle.attrs["group_id"]),
            target_names=metadata.target_names,
            targets=np.asarray(handle["targets"], dtype=np.float32),
            library_sizes=np.asarray(handle["library_sizes"], dtype=np.float32),
            array_coordinates=np.asarray(
                handle["array_coordinates"],
                dtype=np.int64,
            ),
            pixel_coordinates=np.asarray(
                handle["pixel_coordinates"],
                dtype=np.float32,
            ),
        )
