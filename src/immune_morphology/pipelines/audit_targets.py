"""Application workflow for multi-sample immune-target quality audits."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from immune_morphology.biology.signatures import SignatureSet
from immune_morphology.biology.target_qc import SampleTargetQc, analyze_sample_targets
from immune_morphology.core.interfaces import ExpressionQcSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TargetQualityAudit:
    """Complete ordered cohort audit."""

    samples: tuple[SampleTargetQc, ...]

    @property
    def observation_count(self) -> int:
        return sum(sample.sample.observation_count for sample in self.samples)


class TargetQualityAuditor:
    """Audit configured targets without depending on an AnnData implementation."""

    def __init__(
        self,
        expression_source: ExpressionQcSource,
        signatures: SignatureSet,
        *,
        target_sum: float,
    ) -> None:
        if target_sum <= 0:
            raise ValueError("target_sum must be positive")
        self._expression_source = expression_source
        self._signatures = signatures
        self._target_sum = target_sum

    def run(self, sample_ids: Iterable[str]) -> TargetQualityAudit:
        """Audit unique samples in the requested order."""

        requested = tuple(sample_ids)
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("Audit sample IDs must be non-empty and unique")
        results: list[SampleTargetQc] = []
        for sample_id in requested:
            expression = self._expression_source.load(
                sample_id,
                self._signatures.gene_names,
            )
            results.append(
                analyze_sample_targets(
                    expression,
                    self._signatures,
                    target_sum=self._target_sum,
                )
            )
            logger.info("Completed target QC for %s", sample_id)
        return TargetQualityAudit(samples=tuple(results))
