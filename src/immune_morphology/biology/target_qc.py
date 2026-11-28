"""Quantitative quality control for provisional immune-signature targets."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from immune_morphology.biology.signatures import (
    SignatureSet,
    log1p_library_size_normalize,
)
from immune_morphology.core.entities import ExpressionQcSample, FloatArray


@dataclass(frozen=True)
class SampleQcRecord:
    """Whole-matrix expression depth summary for one tissue sample."""

    sample_id: str
    observation_count: int
    matrix_gene_count: int
    median_library_size: float
    library_size_q25: float
    library_size_q75: float
    median_detected_genes: float
    detected_genes_q25: float
    detected_genes_q75: float


@dataclass(frozen=True)
class GeneQcRecord:
    """Detection and contribution statistics for one signature gene."""

    sample_id: str
    signature_name: str
    category: str
    gene: str
    detection_fraction: float
    mean_count_all_spots: float
    mean_count_when_detected: float
    mean_log_normalized_expression: float
    contribution_fraction: float


@dataclass(frozen=True)
class SignatureQcRecord:
    """Distribution and technical-association statistics for one target."""

    sample_id: str
    signature_name: str
    category: str
    gene_count: int
    observation_count: int
    all_genes_zero_fraction: float
    target_mean: float
    target_std: float
    target_q05: float
    target_q25: float
    target_median: float
    target_q75: float
    target_q95: float
    pearson_log_library_size: float
    spearman_log_library_size: float
    pearson_detected_genes: float
    spearman_detected_genes: float
    mean_pairwise_gene_correlation: float


@dataclass(frozen=True)
class GeneCorrelationRecord:
    """Within-signature correlation between two normalized genes."""

    sample_id: str
    signature_name: str
    gene_a: str
    gene_b: str
    pearson: float
    spearman: float


@dataclass(frozen=True)
class SampleTargetQc:
    """All target-QC outputs for one sample, including spot-level scores."""

    sample: SampleQcRecord
    genes: tuple[GeneQcRecord, ...]
    signatures: tuple[SignatureQcRecord, ...]
    correlations: tuple[GeneCorrelationRecord, ...]
    barcodes: tuple[str, ...]
    target_names: tuple[str, ...]
    target_scores: FloatArray
    library_sizes: FloatArray
    detected_gene_counts: np.ndarray


def analyze_sample_targets(
    expression: ExpressionQcSample,
    signatures: SignatureSet,
    *,
    target_sum: float,
) -> SampleTargetQc:
    """Calculate per-gene, per-target, and technical QC for one sample."""

    sample_ids = {spot.sample_id for spot in expression.spot_ids}
    if len(sample_ids) != 1:
        raise ValueError("Target QC requires exactly one sample per expression batch")
    sample_id = next(iter(sample_ids))
    gene_index = {gene: index for index, gene in enumerate(expression.gene_names)}
    missing = sorted(set(signatures.gene_names) - set(gene_index))
    if missing:
        raise ValueError(f"QC expression is missing signature genes: {missing}")

    normalized = log1p_library_size_normalize(
        expression.counts,
        expression.library_sizes,
        target_sum=target_sum,
    )
    scores = np.empty(
        (len(expression.spot_ids), len(signatures.signatures)),
        dtype=np.float32,
    )
    gene_records: list[GeneQcRecord] = []
    signature_records: list[SignatureQcRecord] = []
    correlation_records: list[GeneCorrelationRecord] = []
    log_library_sizes = np.log1p(expression.library_sizes)
    detected_gene_counts = np.asarray(
        expression.detected_gene_counts,
        dtype=np.float64,
    )

    for signature_position, signature in enumerate(signatures.signatures):
        indices = np.asarray(
            [gene_index[gene] for gene in signature.genes],
            dtype=np.int64,
        )
        signature_counts = expression.counts[:, indices]
        signature_normalized = normalized[:, indices]
        target = np.asarray(signature_normalized.mean(axis=1), dtype=np.float32)
        scores[:, signature_position] = target
        mean_expression = signature_normalized.mean(axis=0)
        expression_total = float(mean_expression.sum())

        for gene_position, gene in enumerate(signature.genes):
            raw_values = signature_counts[:, gene_position]
            detected = raw_values > 0
            gene_records.append(
                GeneQcRecord(
                    sample_id=sample_id,
                    signature_name=signature.name,
                    category=signature.category,
                    gene=gene,
                    detection_fraction=float(np.mean(detected)),
                    mean_count_all_spots=float(np.mean(raw_values)),
                    mean_count_when_detected=(
                        float(np.mean(raw_values[detected]))
                        if np.any(detected)
                        else float("nan")
                    ),
                    mean_log_normalized_expression=float(
                        mean_expression[gene_position]
                    ),
                    contribution_fraction=(
                        float(mean_expression[gene_position] / expression_total)
                        if expression_total > 0
                        else float("nan")
                    ),
                )
            )

        pairwise_pearson: list[float] = []
        for first in range(len(signature.genes)):
            for second in range(first + 1, len(signature.genes)):
                pearson = _safe_pearson(
                    signature_normalized[:, first],
                    signature_normalized[:, second],
                )
                spearman = _safe_spearman(
                    signature_normalized[:, first],
                    signature_normalized[:, second],
                )
                correlation_records.append(
                    GeneCorrelationRecord(
                        sample_id=sample_id,
                        signature_name=signature.name,
                        gene_a=signature.genes[first],
                        gene_b=signature.genes[second],
                        pearson=pearson,
                        spearman=spearman,
                    )
                )
                if np.isfinite(pearson):
                    pairwise_pearson.append(pearson)

        quantiles = np.quantile(target, [0.05, 0.25, 0.5, 0.75, 0.95])
        signature_records.append(
            SignatureQcRecord(
                sample_id=sample_id,
                signature_name=signature.name,
                category=signature.category,
                gene_count=len(signature.genes),
                observation_count=len(target),
                all_genes_zero_fraction=float(
                    np.mean(np.all(signature_counts == 0, axis=1))
                ),
                target_mean=float(np.mean(target)),
                target_std=float(np.std(target)),
                target_q05=float(quantiles[0]),
                target_q25=float(quantiles[1]),
                target_median=float(quantiles[2]),
                target_q75=float(quantiles[3]),
                target_q95=float(quantiles[4]),
                pearson_log_library_size=_safe_pearson(target, log_library_sizes),
                spearman_log_library_size=_safe_spearman(target, log_library_sizes),
                pearson_detected_genes=_safe_pearson(
                    target,
                    detected_gene_counts,
                ),
                spearman_detected_genes=_safe_spearman(
                    target,
                    detected_gene_counts,
                ),
                mean_pairwise_gene_correlation=(
                    float(np.mean(pairwise_pearson))
                    if pairwise_pearson
                    else float("nan")
                ),
            )
        )

    return SampleTargetQc(
        sample=SampleQcRecord(
            sample_id=sample_id,
            observation_count=len(expression.spot_ids),
            matrix_gene_count=expression.total_gene_count,
            median_library_size=float(np.median(expression.library_sizes)),
            library_size_q25=float(np.quantile(expression.library_sizes, 0.25)),
            library_size_q75=float(np.quantile(expression.library_sizes, 0.75)),
            median_detected_genes=float(np.median(detected_gene_counts)),
            detected_genes_q25=float(np.quantile(detected_gene_counts, 0.25)),
            detected_genes_q75=float(np.quantile(detected_gene_counts, 0.75)),
        ),
        genes=tuple(gene_records),
        signatures=tuple(signature_records),
        correlations=tuple(correlation_records),
        barcodes=tuple(spot.barcode for spot in expression.spot_ids),
        target_names=signatures.target_names,
        target_scores=scores,
        library_sizes=expression.library_sizes,
        detected_gene_counts=expression.detected_gene_counts,
    )


def _safe_pearson(first: np.ndarray, second: np.ndarray) -> float:
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    if len(first_values) < 2 or np.std(first_values) == 0 or np.std(second_values) == 0:
        return float("nan")
    return float(np.corrcoef(first_values, second_values)[0, 1])


def _safe_spearman(first: np.ndarray, second: np.ndarray) -> float:
    return _safe_pearson(rankdata(first), rankdata(second))
