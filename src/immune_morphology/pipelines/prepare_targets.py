"""Application workflow for validated immune-signature target preparation."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from immune_morphology.biology.signatures import SignatureSet, score_signatures
from immune_morphology.core.entities import TargetBatch, TargetMetadata
from immune_morphology.core.interfaces import ExpressionSource, TargetStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TargetPreparationFailure:
    """Serializable failure for one sample's target preparation."""

    sample_id: str
    error_type: str
    message: str


@dataclass(frozen=True)
class TargetPreparationReport:
    """Outcome of a multi-sample target preparation run."""

    completed: tuple[str, ...]
    skipped: tuple[str, ...]
    failures: tuple[TargetPreparationFailure, ...]

    @property
    def succeeded(self) -> bool:
        return not self.failures


class TargetPreparationPipeline:
    """Validate raw expression and persist reproducible signature scores."""

    def __init__(
        self,
        expression_source: ExpressionSource,
        target_store: TargetStore,
        signatures: SignatureSet,
        metadata: TargetMetadata,
    ) -> None:
        if signatures.target_names != metadata.target_names:
            raise ValueError("Signature names do not match target metadata")
        if signatures.fingerprint != metadata.signature_fingerprint:
            raise ValueError("Signature fingerprint does not match target metadata")
        self._expression_source = expression_source
        self._target_store = target_store
        self._signatures = signatures
        self._metadata = metadata

    def run(
        self,
        samples: Iterable[tuple[str, str]],
        *,
        continue_on_error: bool = True,
    ) -> TargetPreparationReport:
        """Prepare targets for `(sample_id, group_id)` pairs."""

        requested = tuple(samples)
        sample_ids = [sample_id for sample_id, _ in requested]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Target-preparation sample IDs must be unique")

        completed: list[str] = []
        skipped: list[str] = []
        failures: list[TargetPreparationFailure] = []
        for sample_id, group_id in requested:
            try:
                if self._target_store.is_complete(sample_id, self._metadata):
                    existing = self._target_store.load(sample_id, self._metadata)
                    if existing.group_id != group_id:
                        raise ValueError(
                            f"Cached group for {sample_id} is {existing.group_id!r}, "
                            f"expected {group_id!r}"
                        )
                    logger.info("Skipping %s: prepared targets are valid", sample_id)
                    skipped.append(sample_id)
                    continue
                expression = self._expression_source.load(
                    sample_id,
                    self._signatures.gene_names,
                )
                scores = score_signatures(
                    expression,
                    self._signatures,
                    target_sum=self._metadata.target_sum,
                )
                batch = TargetBatch(
                    spot_ids=expression.spot_ids,
                    group_id=group_id,
                    target_names=self._metadata.target_names,
                    targets=scores,
                    library_sizes=expression.library_sizes,
                    array_coordinates=expression.array_coordinates,
                    pixel_coordinates=expression.pixel_coordinates,
                )
                self._target_store.save(sample_id, self._metadata, batch)
                if not self._target_store.is_complete(sample_id, self._metadata):
                    raise RuntimeError(
                        f"Target validation did not complete for {sample_id}"
                    )
                completed.append(sample_id)
                logger.info("Prepared and validated targets for %s", sample_id)
            except Exception as error:
                logger.exception("Target preparation failed for %s", sample_id)
                failures.append(
                    TargetPreparationFailure(
                        sample_id=sample_id,
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
                if not continue_on_error:
                    raise
        return TargetPreparationReport(
            completed=tuple(completed),
            skipped=tuple(skipped),
            failures=tuple(failures),
        )
