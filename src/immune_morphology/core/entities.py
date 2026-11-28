"""Domain entities shared across data, encoder, and model adapters."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
ImageArray = NDArray[np.uint8]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SpotIdentifier:
    """Stable identity for one spatial observation."""

    sample_id: str
    barcode: str

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must not be empty")
        if not self.barcode:
            raise ValueError("barcode must not be empty")


@dataclass(frozen=True)
class EncoderMetadata:
    """Reproducibility metadata that defines feature-cache compatibility."""

    name: str
    model_version: str
    embedding_dim: int
    preprocessing_fingerprint: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Encoder name must not be empty")
        if not self.model_version:
            raise ValueError("Encoder model_version must not be empty")
        if self.embedding_dim <= 0:
            raise ValueError("Encoder embedding_dim must be positive")
        if not self.preprocessing_fingerprint:
            raise ValueError("Encoder preprocessing_fingerprint must not be empty")


@dataclass(frozen=True)
class SampleAssets:
    """Local source files needed to extract features and prepare targets."""

    sample_id: str
    patch_path: Path
    expression_path: Path

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must not be empty")


@dataclass(frozen=True)
class ExpressionSample:
    """Raw counts for requested genes plus observation-level spatial metadata."""

    spot_ids: tuple[SpotIdentifier, ...]
    gene_names: tuple[str, ...]
    counts: FloatArray
    library_sizes: FloatArray
    array_coordinates: IntArray
    pixel_coordinates: FloatArray

    def __post_init__(self) -> None:
        observation_count = len(self.spot_ids)
        if self.counts.shape != (observation_count, len(self.gene_names)):
            raise ValueError("Expression count shape does not match IDs and genes")
        if self.library_sizes.shape != (observation_count,):
            raise ValueError("Library-size shape does not match observations")
        if self.array_coordinates.shape != (observation_count, 2):
            raise ValueError("Expected array coordinates with shape (N, 2)")
        if self.pixel_coordinates.shape != (observation_count, 2):
            raise ValueError("Expected pixel coordinates with shape (N, 2)")
        if len(set(self.spot_ids)) != observation_count:
            raise ValueError("Expression observations contain duplicate identifiers")
        if len(set(self.gene_names)) != len(self.gene_names):
            raise ValueError("Requested expression genes must be unique")


@dataclass(frozen=True)
class ExpressionQcSample:
    """Raw expression subset plus whole-matrix observation QC quantities."""

    spot_ids: tuple[SpotIdentifier, ...]
    gene_names: tuple[str, ...]
    counts: FloatArray
    library_sizes: FloatArray
    detected_gene_counts: IntArray
    total_gene_count: int

    def __post_init__(self) -> None:
        observation_count = len(self.spot_ids)
        if self.counts.shape != (observation_count, len(self.gene_names)):
            raise ValueError("QC expression shape does not match IDs and genes")
        if self.library_sizes.shape != (observation_count,):
            raise ValueError("QC library-size shape does not match observations")
        if self.detected_gene_counts.shape != (observation_count,):
            raise ValueError("Detected-gene shape does not match observations")
        if self.total_gene_count <= 0:
            raise ValueError("Total gene count must be positive")
        if len(set(self.spot_ids)) != observation_count:
            raise ValueError("QC expression contains duplicate identifiers")
        if not self.gene_names or len(set(self.gene_names)) != len(self.gene_names):
            raise ValueError("QC expression genes must be non-empty and unique")


@dataclass(frozen=True)
class TargetMetadata:
    """Configuration identity that defines prepared-target compatibility."""

    target_names: tuple[str, ...]
    signature_fingerprint: str
    normalization_method: str
    normalization_version: int
    target_sum: float
    dataset_revision: str

    def __post_init__(self) -> None:
        if not self.target_names or len(set(self.target_names)) != len(
            self.target_names
        ):
            raise ValueError("Target names must be non-empty and unique")
        if not self.signature_fingerprint:
            raise ValueError("signature_fingerprint must not be empty")
        if not self.normalization_method:
            raise ValueError("normalization_method must not be empty")
        if self.normalization_version <= 0:
            raise ValueError("normalization_version must be positive")
        if self.target_sum <= 0:
            raise ValueError("target_sum must be positive")
        if not self.dataset_revision:
            raise ValueError("dataset_revision must not be empty")


@dataclass(frozen=True)
class TargetBatch:
    """Prepared immune targets and coordinates for one sample."""

    spot_ids: tuple[SpotIdentifier, ...]
    group_id: str
    target_names: tuple[str, ...]
    targets: FloatArray
    library_sizes: FloatArray
    array_coordinates: IntArray
    pixel_coordinates: FloatArray

    def __post_init__(self) -> None:
        observation_count = len(self.spot_ids)
        if not self.group_id:
            raise ValueError("group_id must not be empty")
        if self.targets.shape != (observation_count, len(self.target_names)):
            raise ValueError("Target shape does not match IDs and target names")
        if self.library_sizes.shape != (observation_count,):
            raise ValueError("Library-size shape does not match target rows")
        if self.array_coordinates.shape != (observation_count, 2):
            raise ValueError("Expected array coordinates with shape (N, 2)")
        if self.pixel_coordinates.shape != (observation_count, 2):
            raise ValueError("Expected pixel coordinates with shape (N, 2)")
        if len(set(self.spot_ids)) != observation_count:
            raise ValueError("Targets contain duplicate identifiers")


@dataclass(frozen=True)
class SupervisedDataset:
    """Barcode-aligned image features, targets, groups, and coordinates."""

    spot_ids: tuple[SpotIdentifier, ...]
    group_ids: tuple[str, ...]
    target_names: tuple[str, ...]
    features: FloatArray
    targets: FloatArray
    array_coordinates: IntArray
    pixel_coordinates: FloatArray

    def __post_init__(self) -> None:
        observation_count = len(self.spot_ids)
        if self.features.ndim != 2 or self.features.shape[0] != observation_count:
            raise ValueError("Feature shape does not match supervised observations")
        if self.targets.shape != (observation_count, len(self.target_names)):
            raise ValueError("Target shape does not match supervised observations")
        if len(self.group_ids) != observation_count:
            raise ValueError("Group count does not match supervised observations")
        if self.array_coordinates.shape != (observation_count, 2):
            raise ValueError("Array-coordinate shape does not match observations")
        if self.pixel_coordinates.shape != (observation_count, 2):
            raise ValueError("Pixel-coordinate shape does not match observations")
        if len(set(self.spot_ids)) != observation_count:
            raise ValueError("Supervised dataset contains duplicate identifiers")


@dataclass(frozen=True)
class PatchBatch:
    """A batch of RGB histology patches and their stable identifiers."""

    spot_ids: tuple[SpotIdentifier, ...]
    images: ImageArray

    def __post_init__(self) -> None:
        if self.images.ndim != 4:
            raise ValueError("Expected images with shape (N, H, W, C)")
        if self.images.shape[-1] != 3:
            raise ValueError("Expected RGB images")
        if len(self.spot_ids) != len(self.images):
            raise ValueError("Number of images and identifiers must match")


@dataclass(frozen=True)
class EmbeddingBatch:
    """A matrix of image features and identifiers in corresponding order."""

    spot_ids: tuple[SpotIdentifier, ...]
    embeddings: FloatArray

    def __post_init__(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError("Expected embeddings with shape (N, D)")
        if len(self.spot_ids) != len(self.embeddings):
            raise ValueError("Number of embeddings and identifiers must match")
