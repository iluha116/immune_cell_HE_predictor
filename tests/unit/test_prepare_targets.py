from pathlib import Path

import numpy as np

from immune_morphology.biology.signatures import SignatureDefinition, SignatureSet
from immune_morphology.core.entities import (
    ExpressionSample,
    SpotIdentifier,
    TargetMetadata,
)
from immune_morphology.data.target_store import Hdf5TargetStore
from immune_morphology.pipelines.prepare_targets import TargetPreparationPipeline


class FakeExpressionSource:
    def __init__(self) -> None:
        self.calls = 0

    def load(
        self,
        sample_id: str,
        gene_names: tuple[str, ...],
    ) -> ExpressionSample:
        self.calls += 1
        return ExpressionSample(
            spot_ids=(SpotIdentifier(sample_id, "B"), SpotIdentifier(sample_id, "A")),
            gene_names=gene_names,
            counts=np.asarray([[1.0], [2.0]], dtype=np.float32),
            library_sizes=np.asarray([2.0, 4.0], dtype=np.float32),
            array_coordinates=np.asarray([[0, 1], [2, 3]], dtype=np.int64),
            pixel_coordinates=np.asarray([[4.0, 5.0], [6.0, 7.0]], dtype=np.float32),
        )


def test_target_preparation_saves_then_skips_valid_artifact(tmp_path: Path) -> None:
    signatures = SignatureSet(
        version=1,
        signatures=(SignatureDefinition("target", "function", ("GENE",)),),
    )
    metadata = TargetMetadata(
        target_names=signatures.target_names,
        signature_fingerprint=signatures.fingerprint,
        normalization_method="library_size_log1p_mean",
        normalization_version=1,
        target_sum=10.0,
        dataset_revision="revision",
    )
    source = FakeExpressionSource()
    pipeline = TargetPreparationPipeline(
        source,
        Hdf5TargetStore(tmp_path),
        signatures,
        metadata,
    )

    first = pipeline.run([("sample", "group")])
    second = pipeline.run([("sample", "group")])

    assert first.completed == ("sample",)
    assert second.skipped == ("sample",)
    assert source.calls == 1
