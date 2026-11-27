"""Reusable, resumable embedding-extraction workflow."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from tqdm import tqdm

from immune_morphology.core.entities import (
    EmbeddingBatch,
    EncoderMetadata,
    FloatArray,
    SpotIdentifier,
)
from immune_morphology.core.interfaces import FeatureStore, ImageEncoder, PatchSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractionFailure:
    """Serializable failure summary for one sample."""

    sample_id: str
    error_type: str
    message: str


@dataclass(frozen=True)
class ExtractionReport:
    """Outcome of a multi-sample extraction run."""

    completed: tuple[str, ...]
    skipped: tuple[str, ...]
    failures: tuple[ExtractionFailure, ...]

    @property
    def succeeded(self) -> bool:
        """Return whether every requested sample completed or was already cached."""

        return not self.failures


class EmbeddingExtractor:
    """Extract embeddings using injected patch, encoder, and storage interfaces."""

    def __init__(
        self,
        patch_source: PatchSource,
        encoder: ImageEncoder,
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._patch_source = patch_source
        self._encoder = encoder
        self._batch_size = batch_size
        self._show_progress = show_progress

    @property
    def encoder_metadata(self) -> EncoderMetadata:
        """Return metadata used to validate persistent feature compatibility."""

        return self._encoder.metadata

    def extract(self, sample_id: str) -> EmbeddingBatch:
        """Extract one sample in image batches and retain only its embeddings."""

        started_at = perf_counter()
        logger.info(
            "Starting image inference for %s with %s",
            sample_id,
            self._encoder.metadata.name,
        )
        embedding_batches: list[FloatArray] = []
        spot_ids: list[SpotIdentifier] = []
        batches = self._patch_source.iter_batches(
            sample_id=sample_id,
            batch_size=self._batch_size,
        )
        for batch in tqdm(
            batches,
            desc=f"Encoding {sample_id}",
            unit="batch",
            disable=not self._show_progress,
        ):
            unexpected_samples = {
                spot_id.sample_id
                for spot_id in batch.spot_ids
                if spot_id.sample_id != sample_id
            }
            if unexpected_samples:
                raise ValueError(
                    f"Patch source returned other sample IDs for {sample_id!r}: "
                    f"{sorted(unexpected_samples)}"
                )

            encoded = self._encoder.encode(batch.images)
            expected_shape = (
                len(batch.spot_ids),
                self._encoder.metadata.embedding_dim,
            )
            if encoded.shape != expected_shape:
                raise ValueError(
                    "Encoder returned an unexpected shape: "
                    f"{encoded.shape} != {expected_shape}"
                )
            embeddings = np.asarray(encoded, dtype=np.float32)
            if not np.isfinite(embeddings).all():
                raise ValueError("Encoder returned non-finite embeddings")
            embedding_batches.append(embeddings)
            spot_ids.extend(batch.spot_ids)

        if not embedding_batches:
            raise ValueError(f"No patches found for {sample_id}")

        result = EmbeddingBatch(
            spot_ids=tuple(spot_ids),
            embeddings=np.concatenate(embedding_batches, axis=0),
        )
        logger.info(
            "Encoded %s patches for %s in %.1f s",
            len(result.spot_ids),
            sample_id,
            perf_counter() - started_at,
        )
        return result

    def extract_to_store(
        self,
        sample_ids: Iterable[str],
        feature_store: FeatureStore,
        *,
        continue_on_error: bool = True,
    ) -> ExtractionReport:
        """Extract multiple samples, skipping complete compatible artifacts."""

        requested = tuple(sample_ids)
        if len(set(requested)) != len(requested):
            raise ValueError("sample_ids must not contain duplicates")

        completed: list[str] = []
        skipped: list[str] = []
        failures: list[ExtractionFailure] = []
        for sample_id in requested:
            try:
                if feature_store.is_complete(sample_id, self._encoder.metadata):
                    logger.info(
                        "Skipping %s: compatible features are complete", sample_id
                    )
                    skipped.append(sample_id)
                    continue
                batch = self.extract(sample_id)
                feature_store.save(sample_id, self._encoder.metadata, batch)
                completed.append(sample_id)
                logger.info("Saved features for %s", sample_id)
            except Exception as error:
                logger.exception("Feature extraction failed for %s", sample_id)
                failures.append(
                    ExtractionFailure(
                        sample_id=sample_id,
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
                if not continue_on_error:
                    raise

        return ExtractionReport(
            completed=tuple(completed),
            skipped=tuple(skipped),
            failures=tuple(failures),
        )
