"""Run leakage-safe grouped MLP evaluation on cached UNI embeddings."""

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from immune_morphology.biology.signatures import load_signature_set
from immune_morphology.data.cohort import load_cohort_manifest
from immune_morphology.data.feature_store import Hdf5FeatureStore
from immune_morphology.data.target_store import Hdf5TargetStore
from immune_morphology.encoders.device import resolve_device
from immune_morphology.evaluation.statistical_tests import bootstrap_group_mean
from immune_morphology.models.mlp import ImmuneStatePredictor, MLPConfig
from immune_morphology.models.torch_regressor import TorchRegressorFactory
from immune_morphology.pipelines.assemble_dataset import SupervisedDatasetAssembler
from immune_morphology.pipelines.evaluate_mlp import GroupedNeuralEvaluator
from immune_morphology.training.trainer import TorchTrainingConfig


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping for {context}")
    return value


def _integer_tuple(value: object, context: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        raise TypeError(f"Expected a list of integers for {context}")
    return tuple(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trainable MLP on cached UNI embeddings.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/uni_mlp.yml"),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        help="Override the configured training device.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        help="Override max epochs, useful for a short initial run.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        help="Override early-stopping patience.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Override the result directory, for example for a smoke test.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Override the fold-checkpoint directory.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = _mapping(yaml.safe_load(args.config.read_text()), "config")
    experiment_config = _mapping(config.get("experiment"), "experiment")
    data_config = _mapping(config.get("data"), "data")
    model_config = _mapping(config.get("model"), "model")
    raw_training_config = _mapping(config.get("training"), "training")
    evaluation_config = _mapping(config.get("evaluation"), "evaluation")

    manifest = load_cohort_manifest(Path(data_config["manifest"]))
    signatures = load_signature_set(Path(data_config["signatures"]))
    feature_store = Hdf5FeatureStore(Path(data_config["feature_dir"]))
    target_store = Hdf5TargetStore(Path(data_config["target_dir"]))
    first_sample_id = manifest.samples[0].sample_id
    encoder_metadata = feature_store.read_encoder_metadata(first_sample_id, "uni_v1")
    target_metadata = target_store.read_metadata(first_sample_id)
    if target_metadata.target_names != signatures.target_names:
        raise ValueError("Prepared target names differ from configured signatures")
    if target_metadata.signature_fingerprint != signatures.fingerprint:
        raise ValueError("Prepared targets use a different signature configuration")
    if target_metadata.dataset_revision != manifest.dataset_revision:
        raise ValueError("Prepared targets use a different HEST dataset revision")

    assembly = SupervisedDatasetAssembler(
        feature_store=feature_store,
        target_store=target_store,
        encoder_metadata=encoder_metadata,
        target_metadata=target_metadata,
    ).assemble((sample.sample_id, sample.group_id) for sample in manifest.samples)
    dataset = assembly.dataset

    architecture = MLPConfig(
        input_dim=int(dataset.features.shape[1]),
        output_dim=int(dataset.targets.shape[1]),
        hidden_dims=_integer_tuple(model_config["hidden_dims"], "model.hidden_dims"),
        dropout=float(model_config["dropout"]),
    )
    training_config = TorchTrainingConfig(
        batch_size=int(raw_training_config["batch_size"]),
        prediction_batch_size=int(raw_training_config["prediction_batch_size"]),
        max_epochs=int(raw_training_config["max_epochs"]),
        patience=int(raw_training_config["patience"]),
        min_delta=float(raw_training_config["min_delta"]),
        num_workers=int(raw_training_config["num_workers"]),
    )
    if args.max_epochs is not None:
        training_config = replace(training_config, max_epochs=args.max_epochs)
    if args.patience is not None:
        training_config = replace(training_config, patience=args.patience)
    device_name = args.device or str(raw_training_config["device"])
    device = resolve_device(None if device_name == "auto" else device_name)
    logging.info("Training MLP on %s", device)

    regressor_factory = TorchRegressorFactory(
        module_factory=lambda: ImmuneStatePredictor(architecture),
        training_config=training_config,
        device=device,
        learning_rate=float(raw_training_config["learning_rate"]),
        weight_decay=float(raw_training_config["weight_decay"]),
    )
    checkpoint_metadata: dict[str, object] = {
        "architecture": asdict(architecture),
        "encoder_metadata": asdict(encoder_metadata),
        "target_metadata": asdict(target_metadata),
    }
    results_dir = args.results_dir or Path(evaluation_config["results_dir"])
    checkpoint_dir = args.checkpoint_dir or Path(evaluation_config["checkpoint_dir"])
    result = GroupedNeuralEvaluator(
        regressor_factory,
        seed=int(experiment_config["seed"]),
        checkpoint_dir=checkpoint_dir,
        checkpoint_metadata=checkpoint_metadata,
    ).evaluate(dataset)

    results_dir.mkdir(parents=True, exist_ok=True)
    prediction_data: dict[str, object] = {
        "sample_id": [spot_id.sample_id for spot_id in dataset.spot_ids],
        "barcode": [spot_id.barcode for spot_id in dataset.spot_ids],
        "group_id": dataset.group_ids,
        "fold_group": result.fold_groups,
        "array_row": dataset.array_coordinates[:, 0],
        "array_col": dataset.array_coordinates[:, 1],
        "pixel_row": dataset.pixel_coordinates[:, 0],
        "pixel_col": dataset.pixel_coordinates[:, 1],
    }
    for target_index, target_name in enumerate(dataset.target_names):
        prediction_data[f"measured_{target_name}"] = dataset.targets[:, target_index]
        prediction_data[f"mlp_{target_name}"] = result.predictions[:, target_index]
        prediction_data[f"train_mean_{target_name}"] = result.mean_predictions[
            :, target_index
        ]
    pd.DataFrame(prediction_data).to_csv(results_dir / "predictions.csv", index=False)

    metrics_frame = pd.DataFrame([asdict(record) for record in result.metrics])
    metrics_frame.to_csv(results_dir / "metrics_by_sample.csv", index=False)
    summary_rows: list[dict[str, object]] = []
    metric_names = ("pearson", "spearman", "r2", "rmse")
    seed = int(experiment_config["seed"])
    for model_name in metrics_frame["model"].unique():
        for target_name in dataset.target_names:
            subset = metrics_frame[
                (metrics_frame["model"] == model_name)
                & (metrics_frame["target_name"] == target_name)
            ]
            for metric_name in metric_names:
                group_values = (
                    subset.groupby("fold_group")[metric_name].mean().to_dict()
                )
                interval = bootstrap_group_mean(
                    group_values,
                    replicates=int(evaluation_config["bootstrap_replicates"]),
                    confidence_level=float(evaluation_config["confidence_level"]),
                    seed=seed,
                )
                summary_rows.append(
                    {
                        "model": model_name,
                        "target_name": target_name,
                        "metric": metric_name,
                        **asdict(interval),
                    }
                )
    pd.DataFrame(summary_rows).to_csv(
        results_dir / "metrics_group_bootstrap.csv",
        index=False,
    )
    pd.DataFrame([asdict(record) for record in result.folds]).to_csv(
        results_dir / "training_by_fold.csv",
        index=False,
    )
    pd.DataFrame([asdict(summary) for summary in assembly.summaries]).to_csv(
        results_dir / "alignment.csv",
        index=False,
    )
    run_metadata = {
        "experiment": experiment_config,
        "model": {**model_config, "input_dim": architecture.input_dim},
        "training": {
            **raw_training_config,
            **asdict(training_config),
            "device": str(device),
        },
        "evaluation": {
            **evaluation_config,
            "results_dir": str(results_dir),
            "checkpoint_dir": str(checkpoint_dir),
        },
        "encoder_metadata": asdict(encoder_metadata),
        "target_metadata": asdict(target_metadata),
        "observation_count": len(dataset.spot_ids),
        "group_count": len(set(dataset.group_ids)),
        "sample_count": len(set(spot_id.sample_id for spot_id in dataset.spot_ids)),
        "target_names": list(dataset.target_names),
    }
    (results_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )
    logging.info(
        "Saved grouped MLP results for %d observations across %d groups to %s",
        len(dataset.spot_ids),
        len(set(dataset.group_ids)),
        results_dir,
    )


if __name__ == "__main__":
    main()
