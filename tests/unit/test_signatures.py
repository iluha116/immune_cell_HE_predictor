from pathlib import Path

import numpy as np

from immune_morphology.biology.signatures import (
    SignatureDefinition,
    SignatureSet,
    load_signature_set,
    score_signatures,
)
from immune_morphology.core.entities import ExpressionSample, SpotIdentifier


def test_configured_signature_set_has_stable_expected_targets() -> None:
    signatures = load_signature_set(Path("configs/signatures.yaml"))

    assert signatures.target_names == (
        "t_cells",
        "b_cells",
        "macrophages",
        "cytotoxicity",
        "exhaustion",
        "interferon_response",
    )
    assert len(signatures.gene_names) == len(set(signatures.gene_names))
    assert len(signatures.fingerprint) == 64


def test_v2_signatures_append_cohort_covered_composition_proxies() -> None:
    signatures = load_signature_set(Path("configs/signatures_v2.yaml"))

    assert signatures.target_names == (
        "t_cells",
        "b_cells",
        "macrophages",
        "cytotoxicity",
        "exhaustion",
        "interferon_response",
        "cd8_t_cells",
        "nk_cells",
        "total_immune",
    )
    cd8 = next(
        signature
        for signature in signatures.signatures
        if signature.name == "cd8_t_cells"
    )
    assert cd8.genes == ("CD8A",)


def test_signature_scores_use_library_size_normalized_log_expression() -> None:
    signatures = SignatureSet(
        version=1,
        signatures=(SignatureDefinition("program", "function", ("A", "B")),),
    )
    expression = ExpressionSample(
        spot_ids=(SpotIdentifier("sample", "one"), SpotIdentifier("sample", "two")),
        gene_names=("A", "B"),
        counts=np.asarray([[1.0, 3.0], [2.0, 0.0]], dtype=np.float32),
        library_sizes=np.asarray([4.0, 2.0], dtype=np.float32),
        array_coordinates=np.asarray([[0, 0], [1, 1]], dtype=np.int64),
        pixel_coordinates=np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
    )

    scores = score_signatures(expression, signatures, target_sum=4.0)

    expected = np.asarray(
        [
            [(np.log1p(1.0) + np.log1p(3.0)) / 2.0],
            [(np.log1p(4.0) + np.log1p(0.0)) / 2.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(scores, expected)
