from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from benchmark_experiments.algorithms import IsolationForestModel, StaticThreeSigma
from benchmark_experiments.metrics import ranking_and_threshold_metrics
from benchmark_experiments.report import write_json, write_report
from data_pipeline.preprocessing import TrainOnlyPreprocessor
from data_pipeline.registry import get_adapter
from data_pipeline.splitting import chronological_entity_split


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Experiment config must be a mapping: {path}")
    return value


def git_commit_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def derive_y(labels: pd.DataFrame | None, observations: pd.DataFrame) -> np.ndarray:
    if labels is not None:
        if "label_anomaly" in labels:
            return labels["label_anomaly"].to_numpy(dtype=int)
        if "label_class" in labels:
            return (labels["label_class"].astype(str).str.upper() != "NORMAL").astype(int).to_numpy()
    return np.zeros(len(observations), dtype=int)


def run(config_path: Path) -> int:
    config = load_yaml(config_path)
    dataset_config = config["dataset"]
    dataset_id = dataset_config["id"]
    source_dir = Path(dataset_config["source_dir"])
    if not source_dir.exists():
        raise FileNotFoundError(
            f"No source dataset directory: {source_dir}. "
            "Synthetic fallback is disabled."
        )

    adapter = get_adapter(dataset_id)
    raw = adapter.load(source_dir, dataset_config)
    bundle = adapter.normalize(raw, dataset_config)
    validation = adapter.validate(bundle, dataset_config)
    if validation["errors"]:
        raise ValueError("Dataset validation failed: " + "; ".join(validation["errors"]))

    split_config = config.get("split", {})
    groups = chronological_entity_split(
        bundle.observations,
        group_column=split_config.get("group_column", "entity_id"),
        train_fraction=float(split_config.get("train_fraction", 0.60)),
        validation_fraction=float(split_config.get("validation_fraction", 0.20)),
        random_seed=int(split_config.get("random_seed", 42)),
    )

    feature_names = bundle.model_feature_names()
    if not feature_names:
        raise ValueError("No model features remain after role-based feature selection")

    preprocessor = TrainOnlyPreprocessor(
        scaler_name=config.get("preprocessing", {}).get("scaler", "robust")
    ).fit(
        groups["train"],
        [name for name in feature_names if name in groups["train"].columns],
    )
    feature_names = preprocessor.feature_names
    train_X = preprocessor.transform(groups["train"])
    validation_X = preprocessor.transform(groups["validation"])
    test_X = preprocessor.transform(groups["test"])

    output_root = Path(config.get("output", {}).get("root", "runs"))
    experiment_id = config["experiment_id"]
    run_dir = output_root / experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "experiment_id": experiment_id,
        "commit_sha": git_commit_sha(),
        "dataset": {
            "id": bundle.manifest.dataset_id,
            "version": bundle.manifest.version,
            "source_kind_filter": dataset_config.get("source_kind_filter", ["all"]),
            "source_files": bundle.manifest.source_files,
        },
        "feature_names": feature_names,
        "feature_role_exclusions": ["label", "target", "metadata"],
        "split": split_config,
        "preprocessing": {
            "fit_only_on_train": True,
            "imputation": "median",
            "scaler": config.get("preprocessing", {}).get("scaler", "robust"),
        },
        "window": config.get("features", {}).get("window", {}),
    }

    all_metrics: dict[str, Any] = {}
    predictions = pd.DataFrame(index=test_X.index)
    quantile = float(config.get("threshold", {}).get("quantile", 0.995))

    algorithms = config.get("algorithms", [
        {"name": "isolation_forest", "params": {"n_estimators": 300, "contamination": "auto", "random_state": 42}},
        {"name": "robust_3sigma", "params": {"k": 3.0}},
    ])
    for specification in algorithms:
        name = specification["name"]
        params = specification.get("params", {})
        if name == "isolation_forest":
            model = IsolationForestModel(params)
        elif name in ("robust_3sigma", "3sigma"):
            model = StaticThreeSigma()
        else:
            raise ValueError(f"Unsupported algorithm: {name}")

        model.fit(train_X)
        validation_scores = model.score_samples(validation_X)
        threshold = float(np.quantile(validation_scores, quantile))
        test_scores = model.score_samples(test_X)
        test_predictions = (test_scores >= threshold).astype(int)
        predictions[f"{name}_score"] = test_scores
        predictions[f"{name}_prediction"] = test_predictions

        test_indices = test_X.index
        y_true = derive_y(bundle.labels, bundle.observations.iloc[test_indices]) if bundle.labels is not None else np.zeros(len(test_X), dtype=int)
        metrics = ranking_and_threshold_metrics(y_true, test_scores, test_predictions)
        metrics["threshold"] = threshold
        all_metrics[name] = metrics

        model.save(run_dir / "models" / name)

    predictions_path = run_dir / "predictions.parquet"
    predictions.to_parquet(predictions_path, index=True)
    manifest["algorithms"] = algorithms
    manifest["software"] = {
        "python": sys.version,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "metrics.json", all_metrics)
    if config.get("output", {}).get("save_report_md", True):
        write_report(run_dir / "report.md", manifest, all_metrics)
    print(json.dumps({"run_dir": str(run_dir), "metrics": all_metrics}, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        return run(Path(args.config))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
