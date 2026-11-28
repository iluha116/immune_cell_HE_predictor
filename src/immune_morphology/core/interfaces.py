"""Structural interfaces at replaceable architectural boundaries."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Protocol

from immune_morphology.core.entities import (
    EmbeddingBatch,
    EncoderMetadata,
    ExpressionQcSample,
    ExpressionSample,
    FloatArray,
    ImageArray,
    PatchBatch,
    SampleAssets,
    TargetBatch,
    TargetMetadata,
)


class PatchSource(Protocol):
    """Load identified image patches without exposing a storage technology."""

    def iter_batches(
        self,
        sample_id: str,
        batch_size: int,
    ) -> Iterator[PatchBatch]: ...


class ImageEncoder(Protocol):
    """Convert RGB image batches into fixed-dimensional representations."""

    @property
    def metadata(self) -> EncoderMetadata: ...

    def encode(self, images: ImageArray) -> FloatArray: ...


class FeatureStore(Protocol):
    """Persist complete, versioned feature sets by sample and encoder."""

    def is_complete(
        self,
        sample_id: str,
        encoder: EncoderMetadata,
    ) -> bool: ...

    def save(
        self,
        sample_id: str,
        encoder: EncoderMetadata,
        batch: EmbeddingBatch,
    ) -> None: ...

    def load(
        self,
        sample_id: str,
        encoder: EncoderMetadata,
    ) -> EmbeddingBatch: ...


class SampleAssetManager(Protocol):
    """Acquire local sample files and release disposable patch data."""

    def acquire(self, sample_id: str) -> SampleAssets: ...

    def delete_patch(self, sample_id: str) -> bool: ...


class ExpressionSource(Protocol):
    """Load validated raw expression for a requested gene subset."""

    def load(
        self,
        sample_id: str,
        gene_names: tuple[str, ...],
    ) -> ExpressionSample: ...


class ExpressionQcSource(Protocol):
    """Load selected raw genes and whole-matrix observation QC quantities."""

    def load(
        self,
        sample_id: str,
        gene_names: tuple[str, ...],
    ) -> ExpressionQcSample: ...


class TargetStore(Protocol):
    """Persist complete, versioned biological targets by sample."""

    def is_complete(
        self,
        sample_id: str,
        metadata: TargetMetadata,
    ) -> bool: ...

    def save(
        self,
        sample_id: str,
        metadata: TargetMetadata,
        batch: TargetBatch,
    ) -> None: ...

    def load(
        self,
        sample_id: str,
        metadata: TargetMetadata,
    ) -> TargetBatch: ...


class Regressor(Protocol):
    """Framework-independent supervised regression contract."""

    def fit(self, features: FloatArray, targets: FloatArray) -> None: ...

    def predict(self, features: FloatArray) -> FloatArray: ...


class RegressorFactory(Protocol):
    """Create an unfitted regressor for an independent evaluation fold."""

    def create(self) -> Regressor: ...


class EpochSelectingRegressor(Regressor, Protocol):
    """Regressor that can select an epoch using explicit validation data."""

    @property
    def selected_epoch(self) -> int: ...

    @property
    def epochs_ran(self) -> int: ...

    @property
    def final_training_loss(self) -> float: ...

    @property
    def best_validation_loss(self) -> float | None: ...

    def fit_with_validation(
        self,
        features: FloatArray,
        targets: FloatArray,
        validation_features: FloatArray,
        validation_targets: FloatArray,
    ) -> None: ...

    def save_checkpoint(
        self,
        path: Path,
        metadata: Mapping[str, object],
    ) -> None: ...


class EpochSelectingRegressorFactory(Protocol):
    """Create fresh neural regressors for epoch selection and final refitting."""

    def create(
        self,
        *,
        seed: int,
        max_epochs: int | None = None,
    ) -> EpochSelectingRegressor: ...
