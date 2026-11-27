from pathlib import Path

import h5py
import numpy as np
import pytest

from immune_morphology.core.entities import (
    SpotIdentifier,
    TargetBatch,
    TargetMetadata,
)
from immune_morphology.data.target_store import (
    Hdf5TargetStore,
    TargetCompatibilityError,
    TargetCorruptionError,
)


def metadata() -> TargetMetadata:
    return TargetMetadata(
        target_names=("t_cells", "exhaustion"),
        signature_fingerprint="signature-hash",
        normalization_method="library_size_log1p_mean",
        normalization_version=1,
        target_sum=10_000.0,
        dataset_revision="revision",
    )


def batch() -> TargetBatch:
    return TargetBatch(
        spot_ids=(
            SpotIdentifier("sample", "B"),
            SpotIdentifier("sample", "A"),
        ),
        group_id="group",
        target_names=("t_cells", "exhaustion"),
        targets=np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        library_sizes=np.asarray([100.0, 200.0], dtype=np.float32),
        array_coordinates=np.asarray([[0, 1], [2, 3]], dtype=np.int64),
        pixel_coordinates=np.asarray([[4.0, 5.0], [6.0, 7.0]], dtype=np.float32),
    )


def test_target_store_round_trip(tmp_path: Path) -> None:
    store = Hdf5TargetStore(tmp_path)
    store.save("sample", metadata(), batch())

    loaded_metadata = store.read_metadata("sample")
    loaded = store.load("sample", loaded_metadata)

    assert loaded_metadata == metadata()
    assert loaded.spot_ids == batch().spot_ids
    assert loaded.group_id == "group"
    np.testing.assert_array_equal(loaded.targets, batch().targets)


def test_target_store_detects_incompatible_configuration(tmp_path: Path) -> None:
    store = Hdf5TargetStore(tmp_path)
    store.save("sample", metadata(), batch())
    changed = TargetMetadata(
        target_names=metadata().target_names,
        signature_fingerprint="changed",
        normalization_method=metadata().normalization_method,
        normalization_version=1,
        target_sum=10_000.0,
        dataset_revision="revision",
    )

    with pytest.raises(TargetCompatibilityError, match="incompatible"):
        store.load("sample", changed)


def test_target_store_detects_modified_contents(tmp_path: Path) -> None:
    store = Hdf5TargetStore(tmp_path)
    store.save("sample", metadata(), batch())
    with h5py.File(str(store.artifact_path("sample")), "r+") as handle:
        handle["targets"][0, 0] = np.float32(99.0)

    with pytest.raises(TargetCorruptionError, match="checksum"):
        store.load("sample", metadata())
