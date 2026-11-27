"""Application-level experiment and extraction workflows."""

from immune_morphology.pipelines.assemble_dataset import SupervisedDatasetAssembler
from immune_morphology.pipelines.evaluate_mlp import GroupedNeuralEvaluator
from immune_morphology.pipelines.evaluate_regression import GroupedRegressionEvaluator
from immune_morphology.pipelines.extract_cohort import CohortEmbeddingPipeline
from immune_morphology.pipelines.extract_embeddings import EmbeddingExtractor
from immune_morphology.pipelines.prepare_targets import TargetPreparationPipeline

__all__ = [
    "CohortEmbeddingPipeline",
    "EmbeddingExtractor",
    "GroupedRegressionEvaluator",
    "GroupedNeuralEvaluator",
    "SupervisedDatasetAssembler",
    "TargetPreparationPipeline",
]
