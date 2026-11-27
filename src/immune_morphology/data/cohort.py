"""Typed, configuration-driven cohort manifests."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CohortSample:
    """One included sample and its conservative biological grouping."""

    sample_id: str
    group_id: str
    preservation_method: str
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("Cohort sample_id must not be empty")
        if not self.group_id:
            raise ValueError(f"group_id must not be empty for {self.sample_id}")


@dataclass(frozen=True)
class ExcludedSample:
    """A deliberately excluded sample and the documented reason."""

    sample_id: str
    reason: str


@dataclass(frozen=True)
class CohortManifest:
    """Versioned cohort definition used by acquisition and evaluation."""

    name: str
    dataset_repo_id: str
    dataset_revision: str
    samples: tuple[CohortSample, ...]
    excluded_samples: tuple[ExcludedSample, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Cohort name must not be empty")
        if not self.dataset_repo_id:
            raise ValueError("dataset_repo_id must not be empty")
        if not self.dataset_revision:
            raise ValueError("dataset_revision must not be empty")
        sample_ids = [sample.sample_id for sample in self.samples]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Cohort sample IDs must be unique")
        excluded_ids = [sample.sample_id for sample in self.excluded_samples]
        if set(sample_ids) & set(excluded_ids):
            raise ValueError("A sample cannot be both included and excluded")

    def select(self, requested_ids: tuple[str, ...] | None) -> tuple[CohortSample, ...]:
        """Select a manifest-ordered subset and reject unknown sample IDs."""

        if requested_ids is None:
            return self.samples
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError("Requested sample IDs must be unique")
        by_id = {sample.sample_id: sample for sample in self.samples}
        unknown = sorted(set(requested_ids) - set(by_id))
        if unknown:
            raise ValueError(f"Samples are not included in this cohort: {unknown}")
        requested = set(requested_ids)
        return tuple(sample for sample in self.samples if sample.sample_id in requested)


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected a mapping for {context}")
    return value


def _string(mapping: Mapping[str, object], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected non-empty string {context}.{key}")
    return value


def load_cohort_manifest(path: Path) -> CohortManifest:
    """Load and validate a cohort YAML file."""

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _mapping(raw, "manifest")
    dataset = _mapping(root.get("dataset"), "dataset")
    raw_samples = root.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("Manifest samples must be a non-empty list")
    samples = tuple(
        CohortSample(
            sample_id=_string(item, "sample_id", f"samples[{index}]"),
            group_id=_string(item, "group_id", f"samples[{index}]"),
            preservation_method=_string(
                item,
                "preservation_method",
                f"samples[{index}]",
            ),
            notes=str(item.get("notes", "")),
        )
        for index, value in enumerate(raw_samples)
        for item in (_mapping(value, f"samples[{index}]"),)
    )

    raw_excluded = root.get("excluded_samples", [])
    if not isinstance(raw_excluded, list):
        raise TypeError("Manifest excluded_samples must be a list")
    excluded = tuple(
        ExcludedSample(
            sample_id=_string(item, "sample_id", f"excluded_samples[{index}]"),
            reason=_string(item, "reason", f"excluded_samples[{index}]"),
        )
        for index, value in enumerate(raw_excluded)
        for item in (_mapping(value, f"excluded_samples[{index}]"),)
    )
    return CohortManifest(
        name=_string(root, "name", "manifest"),
        dataset_repo_id=_string(dataset, "repo_id", "dataset"),
        dataset_revision=_string(dataset, "revision", "dataset"),
        samples=samples,
        excluded_samples=excluded,
    )
