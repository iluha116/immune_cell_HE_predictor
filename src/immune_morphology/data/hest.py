"""HEST patch-file adapter."""

from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np

from immune_morphology.core.entities import PatchBatch, SpotIdentifier


class HestPatchSource:
    """Stream HEST HDF5 image patches while preserving their barcodes."""

    def __init__(
        self,
        data_dir: Path,
        image_key: str = "img",
        barcode_key: str = "barcode",
    ) -> None:
        self._data_dir = data_dir
        self._image_key = image_key
        self._barcode_key = barcode_key

    @staticmethod
    def _decode_barcode(value: object) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    def iter_batches(
        self,
        sample_id: str,
        batch_size: int,
    ) -> Iterator[PatchBatch]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        path = self._data_dir / "patches" / f"{sample_id}.h5"
        with h5py.File(str(path), "r") as handle:
            missing_keys = {
                key for key in (self._image_key, self._barcode_key) if key not in handle
            }
            if missing_keys:
                missing = ", ".join(sorted(missing_keys))
                raise KeyError(f"Missing HEST dataset(s) in {path}: {missing}")

            images = handle[self._image_key]
            barcodes = handle[self._barcode_key]
            if len(images) != len(barcodes):
                raise ValueError(f"Image/barcode mismatch in {sample_id}")

            for start in range(0, len(images), batch_size):
                end = min(start + batch_size, len(images))
                image_batch = np.asarray(images[start:end])
                if image_batch.dtype != np.uint8:
                    raise TypeError(
                        f"Expected uint8 patches in {path}, got {image_batch.dtype}"
                    )

                barcode_batch = np.asarray(barcodes[start:end]).reshape(-1)
                spot_ids = tuple(
                    SpotIdentifier(
                        sample_id=sample_id,
                        barcode=self._decode_barcode(barcode),
                    )
                    for barcode in barcode_batch
                )
                yield PatchBatch(spot_ids=spot_ids, images=image_batch)
