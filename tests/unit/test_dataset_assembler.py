from pathlib import Path

import numpy as np

from immune_morphology.core.entities import (
    EmbeddingBatch,
    EncoderMetadata,
    SpotIdentifier,
    TargetBatch,
    TargetMetadata,
)
from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.data.target_store import Hdf5TargetStore
from immune_morphology.pipelines.assemble_dataset import SupervisedDatasetAssembler


def test_dataset_assembler_joins_by_identifier_not_row_order(tmp_path: Path) -> None:
    encoder = EncoderMetadata("encoder", "v1", 2, "transform")
    target_metadata = TargetMetadata(
        target_names=("target",),
        signature_fingerprint="hash",
        normalization_method="method",
        normalization_version=1,
        target_sum=1.0,
        dataset_revision="revision",
    )
    feature_store = Hdf5FeatureStore(tmp_path / "features")
    feature_store.save(
        "sample",
        encoder,
        EmbeddingBatch(
            spot_ids=(SpotIdentifier("sample", "B"), SpotIdentifier("sample", "A")),
            embeddings=np.asarray([[20.0, 21.0], [10.0, 11.0]], dtype=np.float32),
        ),
    )
    target_store = Hdf5TargetStore(tmp_path / "targets")
    target_store.save(
        "sample",
        target_metadata,
        TargetBatch(
            spot_ids=(
                SpotIdentifier("sample", "A"),
                SpotIdentifier("sample", "extra"),
                SpotIdentifier("sample", "B"),
            ),
            group_id="group",
            target_names=("target",),
            targets=np.asarray([[1.0], [99.0], [2.0]], dtype=np.float32),
            library_sizes=np.ones(3, dtype=np.float32),
            array_coordinates=np.asarray([[1, 1], [9, 9], [2, 2]], dtype=np.int64),
            pixel_coordinates=np.asarray(
                [[10.0, 10.0], [90.0, 90.0], [20.0, 20.0]],
                dtype=np.float32,
            ),
        ),
    )

    result = SupervisedDatasetAssembler(
        feature_store,
        target_store,
        encoder,
        target_metadata,
    ).assemble([("sample", "group")])

    assert [spot.barcode for spot in result.dataset.spot_ids] == ["B", "A"]
    np.testing.assert_array_equal(result.dataset.targets[:, 0], [2.0, 1.0])
    np.testing.assert_array_equal(result.dataset.array_coordinates, [[2, 2], [1, 1]])
    assert result.summaries[0].target_only_rows == 1
