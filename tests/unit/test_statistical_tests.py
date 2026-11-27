from immune_morphology.evaluation.statistical_tests import bootstrap_group_mean


def test_bootstrap_resamples_group_values() -> None:
    interval = bootstrap_group_mean(
        {"patient-a": 1.0, "patient-b": 3.0, "patient-c": 5.0},
        replicates=500,
        confidence_level=0.95,
        seed=42,
    )

    assert interval.mean == 3.0
    assert interval.group_count == 3
    assert interval.lower <= interval.mean <= interval.upper
