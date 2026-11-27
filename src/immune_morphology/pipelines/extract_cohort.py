"""Disk-aware, resumable extraction across a configured sample cohort."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from immune_morphology.core.interfaces import FeatureStore, SampleAssetManager
from immune_morphology.pipelines.extract_embeddings import (
    EmbeddingExtractor,
    ExtractionFailure,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CohortExtractionReport:
    """Outcome of sequential acquisition, extraction, validation, and cleanup."""

    extracted: tuple[str, ...]
    skipped: tuple[str, ...]
    deleted_patches: tuple[str, ...]
    failures: tuple[ExtractionFailure, ...]

    @property
    def succeeded(self) -> bool:
        """Return whether no sample extraction or cleanup failed."""

        return not self.failures


class CohortEmbeddingPipeline:
    """Process one sample at a time to bound local disk consumption."""

    def __init__(
        self,
        asset_manager: SampleAssetManager,
        extractor: EmbeddingExtractor,
        feature_store: FeatureStore,
    ) -> None:
        self._asset_manager = asset_manager
        self._extractor = extractor
        self._feature_store = feature_store

    def run(
        self,
        sample_ids: Iterable[str],
        *,
        delete_patches_after_validation: bool,
        continue_on_error: bool = True,
    ) -> CohortExtractionReport:
        """Acquire, extract, validate, and optionally clean each sample in order."""

        requested = tuple(sample_ids)
        if len(requested) != len(set(requested)):
            raise ValueError("sample_ids must not contain duplicates")

        extracted: list[str] = []
        skipped: list[str] = []
        deleted_patches: list[str] = []
        failures: list[ExtractionFailure] = []
        metadata = self._extractor.encoder_metadata
        for sample_id in requested:
            try:
                if self._feature_store.is_complete(sample_id, metadata):
                    logger.info(
                        "Skipping %s: compatible features passed validation",
                        sample_id,
                    )
                    skipped.append(sample_id)
                else:
                    assets = self._asset_manager.acquire(sample_id)
                    if assets.sample_id != sample_id:
                        raise ValueError(
                            "Asset manager returned an unexpected sample ID: "
                            f"{assets.sample_id!r} != {sample_id!r}"
                        )
                    batch = self._extractor.extract(sample_id)
                    self._feature_store.save(sample_id, metadata, batch)
                    if not self._feature_store.is_complete(sample_id, metadata):
                        raise RuntimeError(
                            f"Feature validation did not complete for {sample_id}"
                        )
                    extracted.append(sample_id)
                    logger.info("Validated persistent features for %s", sample_id)

                if delete_patches_after_validation and self._asset_manager.delete_patch(
                    sample_id
                ):
                    deleted_patches.append(sample_id)
            except Exception as error:
                logger.exception("Cohort extraction failed for %s", sample_id)
                failures.append(
                    ExtractionFailure(
                        sample_id=sample_id,
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
                if not continue_on_error:
                    raise

        return CohortExtractionReport(
            extracted=tuple(extracted),
            skipped=tuple(skipped),
            deleted_patches=tuple(deleted_patches),
            failures=tuple(failures),
        )
