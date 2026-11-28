"""Data-source and persistent-storage adapters."""

from immune_morphology.data.cohort import CohortManifest, load_cohort_manifest
from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.data.hest import HestPatchSource
from immune_morphology.data.hest_assets import HestSampleAssetManager
from immune_morphology.data.hest_expression import HestExpressionSource
from immune_morphology.data.hest_expression_qc import HestExpressionQcSource
from immune_morphology.data.target_store import Hdf5TargetStore

__all__ = [
    "CohortManifest",
    "Hdf5FeatureStore",
    "HestPatchSource",
    "HestSampleAssetManager",
    "HestExpressionSource",
    "HestExpressionQcSource",
    "Hdf5TargetStore",
    "load_cohort_manifest",
]
