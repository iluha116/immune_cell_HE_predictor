from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from immune_morphology.biology.signatures import SignatureDefinition, SignatureSet
from immune_morphology.biology.target_qc import SampleTargetQc, analyze_sample_targets
from immune_morphology.core.entities import ExpressionQcSample, SpotIdentifier
from immune_morphology.evaluation.target_qc_visualization import (
    render_target_qc_figures,
)


def _audit_result() -> SampleTargetQc:
    signatures = SignatureSet(
        version=2,
        signatures=(
            SignatureDefinition("multi", "function", ("A", "B")),
            SignatureDefinition("single", "composition", ("C",)),
        ),
    )
    expression = ExpressionQcSample(
        spot_ids=tuple(
            SpotIdentifier("sample", barcode) for barcode in ("a", "b", "c")
        ),
        gene_names=("A", "B", "C"),
        counts=np.asarray(
            [[1.0, 1.0, 0.0], [0.0, 0.0, 2.0], [3.0, 1.0, 1.0]],
            dtype=np.float32,
        ),
        library_sizes=np.asarray([2.0, 2.0, 5.0], dtype=np.float32),
        detected_gene_counts=np.asarray([2, 1, 3], dtype=np.int64),
        total_gene_count=100,
    )
    return analyze_sample_targets(expression, signatures, target_sum=10.0)


def test_target_qc_measures_detection_sparsity_and_contribution() -> None:
    result = _audit_result()

    assert result.target_names == ("multi", "single")
    assert result.target_scores.shape == (3, 2)
    assert result.sample.observation_count == 3
    assert result.sample.matrix_gene_count == 100
    multi = result.signatures[0]
    assert multi.all_genes_zero_fraction == 1 / 3
    assert np.isfinite(multi.pearson_detected_genes)
    assert len(result.correlations) == 1
    assert result.genes[0].detection_fraction == 2 / 3
    assert np.isclose(
        result.genes[0].contribution_fraction + result.genes[1].contribution_fraction,
        1.0,
    )


def test_target_qc_figures_render_from_audit_tables(tmp_path: Path) -> None:
    result = _audit_result()
    sample_frame = pd.DataFrame([asdict(result.sample)])
    gene_frame = pd.DataFrame([asdict(record) for record in result.genes])
    signature_frame = pd.DataFrame([asdict(record) for record in result.signatures])
    spot_frame = pd.DataFrame(
        {
            "sample_id": "sample",
            "multi": result.target_scores[:, 0],
            "single": result.target_scores[:, 1],
        }
    )

    paths = render_target_qc_figures(
        sample_frame,
        gene_frame,
        signature_frame,
        spot_frame,
        sample_order=("sample",),
        target_order=("multi", "single"),
        output_dir=tmp_path,
        dpi=72,
    )

    assert len(paths) == 7
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
