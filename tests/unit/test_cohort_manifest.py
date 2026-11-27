from pathlib import Path

import pytest

from immune_morphology.data.cohort import load_cohort_manifest


def test_breast_visium_manifest_documents_grouping_and_exclusion() -> None:
    manifest = load_cohort_manifest(Path("configs/hest_breast_visium.yaml"))

    assert len(manifest.samples) == 7
    by_id = {sample.sample_id: sample for sample in manifest.samples}
    assert by_id["TENX13"].group_id == by_id["TENX14"].group_id
    assert {sample.sample_id for sample in manifest.excluded_samples} == {"TENX23"}


def test_manifest_rejects_unknown_requested_sample() -> None:
    manifest = load_cohort_manifest(Path("configs/hest_breast_visium.yaml"))

    with pytest.raises(ValueError, match="not included"):
        manifest.select(("TENX23",))
