from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from immune_morphology.evaluation.zero_aware import (
    calculate_zero_aware_records,
    summarize_zero_aware_metrics,
)
from immune_morphology.evaluation.zero_aware_visualization import (
    render_zero_aware_figures,
)


def _comparison() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    measured = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    for group_index, group_id in enumerate(("g1", "g2")):
        for position, value in enumerate(measured):
            rows.append(
                {
                    "sample_id": f"s{group_index + 1}",
                    "group_id": group_id,
                    "fold_group": group_id,
                    "measured_target": value,
                    "ridge_target": value,
                    "mlp_target": 4.0 - value,
                }
            )
    return pd.DataFrame(rows)


def test_zero_aware_metrics_separate_detection_and_positive_intensity() -> None:
    records = calculate_zero_aware_records(
        _comparison(),
        ("target",),
        minimum_positive_count=2,
    )

    assert len(records) == 4
    ridge = next(
        record
        for record in records
        if record.group_id == "g1" and record.model == "ridge"
    )
    mlp = next(
        record
        for record in records
        if record.group_id == "g1" and record.model == "mlp"
    )
    assert ridge.positive_count == 4
    assert np.isclose(ridge.prevalence, 4 / 6)
    assert ridge.roc_auc == 1.0
    assert ridge.average_precision == 1.0
    assert ridge.positive_spearman == 1.0
    assert mlp.roc_auc == 0.0
    assert mlp.positive_spearman == -1.0


def test_zero_aware_summary_and_figures_use_group_records(tmp_path: Path) -> None:
    records = calculate_zero_aware_records(
        _comparison(),
        ("target",),
        minimum_positive_count=2,
    )
    frame = pd.DataFrame([asdict(record) for record in records])
    summary = summarize_zero_aware_metrics(
        frame,
        bootstrap_replicates=100,
        confidence_level=0.95,
        seed=7,
    )

    assert set(summary["group_count"]) == {2}
    paths = render_zero_aware_figures(
        frame,
        summary,
        group_order=("g1", "g2"),
        group_labels={"g1": "S1", "g2": "S2"},
        target_order=("target",),
        output_dir=tmp_path,
        dpi=60,
    )
    assert len(paths) == 5
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
