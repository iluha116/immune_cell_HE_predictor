"""Typed access to local HEST sample metadata used in cohort audits."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HestSampleMetadata:
    """Selected descriptive HEST fields without claiming missing patient identity."""

    sample_id: str
    dataset_title: str
    subseries: str
    study_link: str
    st_technology: str
    preservation_method: str
    oncotree_code: str
    disease_comment: str
    magnification: str
    declared_spot_count: int | None
    declared_gene_count: int | None
    assay_context: str


def load_hest_sample_metadata(path: Path, sample_id: str) -> HestSampleMetadata:
    """Read selected metadata fields and verify the sample identifier."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected a JSON object in {path}")
    metadata_id = _text(raw.get("id"))
    if metadata_id != sample_id:
        raise ValueError(
            f"Metadata ID {metadata_id!r} does not match expected {sample_id!r}"
        )
    title = _text(raw.get("dataset_title"))
    subseries = _text(raw.get("subseries"))
    preservation = _text(raw.get("preservation_method"))
    return HestSampleMetadata(
        sample_id=sample_id,
        dataset_title=title,
        subseries=subseries,
        study_link=_text(raw.get("study_link")),
        st_technology=_text(raw.get("st_technology")),
        preservation_method=preservation,
        oncotree_code=_text(raw.get("oncotree_code")),
        disease_comment=_text(raw.get("disease_comment")),
        magnification=_text(raw.get("magnification")),
        declared_spot_count=_optional_int(raw.get("spots_under_tissue")),
        declared_gene_count=_optional_int(raw.get("nb_genes")),
        assay_context=_assay_context(title, subseries, preservation),
    )


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _optional_int(value: object) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Expected an integer-compatible metadata value, got {value!r}")
    return int(value)


def _assay_context(title: str, subseries: str, preservation: str) -> str:
    """Derive a transparent coarse assay label from HEST descriptive fields."""

    description = f"{title} {subseries}".lower()
    if "cytassist" in description:
        return "Visium CytAssist"
    if preservation.lower() == "ffpe" or "ffpe" in description:
        return "Visium FFPE"
    return "Visium fresh-frozen WTA"
