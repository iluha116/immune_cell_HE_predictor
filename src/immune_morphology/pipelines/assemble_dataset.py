"""Barcode-keyed assembly of cached image features and immune targets."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from immune_morphology.core.entities import (
    EncoderMetadata,
    FloatArray,
    IntArray,
    SpotIdentifier,
    SupervisedDataset,
    TargetMetadata,
)
from immune_morphology.core.interfaces import FeatureStore, TargetStore


@dataclass(frozen=True)
class SampleAlignmentSummary:
    """Alignment counts for one sample."""

    sample_id: str
    feature_rows: int
    target_rows: int
    aligned_rows: int
    feature_only_rows: int
    target_only_rows: int


@dataclass(frozen=True)
class DatasetAssemblyResult:
    """Aligned supervised dataset and per-sample audit summaries."""

    dataset: SupervisedDataset
    summaries: tuple[SampleAlignmentSummary, ...]


class SupervisedDatasetAssembler:
    """Join independently cached artifacts strictly by stable spot identity."""

    def __init__(
        self,
        feature_store: FeatureStore,
        target_store: TargetStore,
        encoder_metadata: EncoderMetadata,
        target_metadata: TargetMetadata,
    ) -> None:
        self._feature_store = feature_store
        self._target_store = target_store
        self._encoder_metadata = encoder_metadata
        self._target_metadata = target_metadata

    def assemble(
        self,
        samples: Iterable[tuple[str, str]],
    ) -> DatasetAssemblyResult:
        """Assemble manifest samples in order and preserve feature-row ordering."""

        requested = tuple(samples)
        sample_ids = [sample_id for sample_id, _ in requested]
        if not requested or len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Assembly samples must be non-empty and unique")

        all_spot_ids: list[SpotIdentifier] = []
        all_group_ids: list[str] = []
        feature_arrays: list[FloatArray] = []
        target_arrays: list[FloatArray] = []
        array_coordinate_arrays: list[IntArray] = []
        pixel_coordinate_arrays: list[FloatArray] = []
        summaries: list[SampleAlignmentSummary] = []
        for sample_id, expected_group_id in requested:
            features = self._feature_store.load(sample_id, self._encoder_metadata)
            targets = self._target_store.load(sample_id, self._target_metadata)
            if targets.group_id != expected_group_id:
                raise ValueError(
                    f"Target group for {sample_id} is {targets.group_id!r}, "
                    f"expected {expected_group_id!r}"
                )
            target_index = {
                spot_id: row_index for row_index, spot_id in enumerate(targets.spot_ids)
            }
            feature_ids = set(features.spot_ids)
            target_ids = set(targets.spot_ids)
            feature_only = feature_ids - target_ids
            if feature_only:
                examples = sorted(spot_id.barcode for spot_id in feature_only)[:5]
                raise ValueError(
                    f"{sample_id} has {len(feature_only)} feature rows without targets; "
                    f"examples: {examples}"
                )
            aligned_indices = np.asarray(
                [target_index[spot_id] for spot_id in features.spot_ids],
                dtype=np.int64,
            )
            feature_arrays.append(features.embeddings)
            target_arrays.append(targets.targets[aligned_indices])
            array_coordinate_arrays.append(targets.array_coordinates[aligned_indices])
            pixel_coordinate_arrays.append(targets.pixel_coordinates[aligned_indices])
            all_spot_ids.extend(features.spot_ids)
            all_group_ids.extend([expected_group_id] * len(features.spot_ids))
            summaries.append(
                SampleAlignmentSummary(
                    sample_id=sample_id,
                    feature_rows=len(features.spot_ids),
                    target_rows=len(targets.spot_ids),
                    aligned_rows=len(features.spot_ids),
                    feature_only_rows=0,
                    target_only_rows=len(target_ids - feature_ids),
                )
            )

        dataset = SupervisedDataset(
            spot_ids=tuple(all_spot_ids),
            group_ids=tuple(all_group_ids),
            target_names=self._target_metadata.target_names,
            features=np.concatenate(feature_arrays, axis=0),
            targets=np.concatenate(target_arrays, axis=0),
            array_coordinates=np.concatenate(array_coordinate_arrays, axis=0),
            pixel_coordinates=np.concatenate(pixel_coordinate_arrays, axis=0),
        )
        if (
            not np.isfinite(dataset.features).all()
            or not np.isfinite(dataset.targets).all()
        ):
            raise ValueError("Assembled supervised dataset contains non-finite values")
        return DatasetAssemblyResult(dataset=dataset, summaries=tuple(summaries))
