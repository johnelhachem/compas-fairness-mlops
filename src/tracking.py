
import hashlib
import json
import os

import mlflow
import pandas as pd

from src.prepare_data import (
    FEATURES,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_PATH,
    ROOT,
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

EXPERIMENT_NAME = "compas-fairness-f1"

ARTIFACTS_DIR = ROOT / "artifacts"

MODEL_CONFIGS = {
    "compas": {
        "run_name": "COMPAS Vendor Audit",
        "comparison_name": "COMPAS",
        "directory": ARTIFACTS_DIR / "compas" / "test",
        "params": {
            "model_type": "vendor_score",
            "decision_threshold": 5,
            "score_column": "decile_score",
            "mitigation": "none",
        },
    },
    "baseline": {
        "run_name": "Logistic Regression Baseline",
        "comparison_name": "Logistic Regression",
        "directory": ARTIFACTS_DIR / "baseline",
        "params": {
            "model_type": "logistic_regression",
            "features": ", ".join(FEATURES),
            "decision_threshold": 0.5,
            "max_iter": 1000,
            "mitigation": "none",
        },
    },
    "mitigated": {
        "run_name": "Equalized Odds Mitigation",
        "comparison_name": "Mitigated",
        "directory": ARTIFACTS_DIR / "mitigated",
        "params": {
            "model_type": "threshold_optimizer",
            "base_model": "logistic_regression",
            "features": ", ".join(FEATURES),
            "constraint": "equalized_odds",
            "objective": "accuracy_score",
            "mitigation": "postprocessing",
            "prefit": True,
        },
    },
}


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def log_overall_metrics(comparison, model_name):
    row = comparison.loc[model_name]

    metrics = {
        name: float(value)
        for name, value in row.items()
        if pd.notna(value)
    }

    mlflow.log_metrics(metrics)

    print("Overall metrics logged:", len(metrics))


def log_group_metrics(directory):
    groups = pd.read_csv(
        directory / "group_metrics.csv",
        index_col=0,
    )

    metrics = {}

    for group, row in groups.iterrows():
        group_name = (
            group.lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        for metric, value in row.items():
            if pd.notna(value):
                key = (
                    f"{group_name}_{metric.lower()}"
                )

                metrics[key] = float(value)

    mlflow.log_metrics(metrics)

    print("Per-group metrics logged:", len(metrics))


def log_evaluation_artifacts(directory):
    for path in sorted(directory.iterdir()):
        if path.suffix in {".csv", ".png"}:
            mlflow.log_artifact(
                str(path),
                artifact_path="evaluation",
            )

            print("Logged artifact:", path.name)

    model_path = directory / "model.joblib"

    if model_path.exists():
        mlflow.log_artifact(
            str(model_path),
            artifact_path="saved_model",
        )

        print("Logged saved model.")


def log_experiment_run(
    model_key,
    config,
    comparison,
    common_params,
):
    directory = config["directory"]

    with mlflow.start_run(
        run_name=config["run_name"]
    ) as run:
        run_id = run.info.run_id

        print("\n" + "=" * 60)
        print("Logging:", config["run_name"])
        print("Run ID:", run_id)
        print("=" * 60)

        mlflow.log_params(common_params)
        mlflow.log_params(config["params"])

        mlflow.set_tags({
            "project": "F1-COMPAS",
            "purpose": "educational_fairness_audit",
            "evaluation_split": "test",
            "system": model_key,
        })

        log_overall_metrics(
            comparison,
            config["comparison_name"],
        )

        log_group_metrics(directory)

        log_evaluation_artifacts(directory)

        if model_key == "compas":
            mlflow.log_artifacts(
                str(
                    ARTIFACTS_DIR
                    / "compas"
                    / "full"
                ),
                artifact_path="historical_audit",
            )

        if model_key == "mitigated":
            mlflow.log_artifacts(
                str(
                    ARTIFACTS_DIR
                    / "comparison"
                ),
                artifact_path="comparison",
            )

        print("Run logged successfully.")

    return run_id


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow tracking URI:", TRACKING_URI)
    print("Experiment:", EXPERIMENT_NAME)

    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    common_params = {
        "dataset": "COMPAS",
        "target": "two_year_recid",
        "sensitive_attribute": "race",
        "random_seed": RANDOM_SEED,
        "test_size": 0.30,
        "train_samples": len(train),
        "test_samples": len(test),
        "stratification": "race_and_target",
        "raw_data_sha256": file_hash(RAW_PATH),
        "train_data_sha256": file_hash(train_path),
        "test_data_sha256": file_hash(test_path),
    }

    comparison = pd.read_csv(
        ARTIFACTS_DIR
        / "comparison"
        / "overall_comparison.csv",
        index_col=0,
    )

    run_ids = {}

    for model_key, config in MODEL_CONFIGS.items():
        run_ids[model_key] = log_experiment_run(
            model_key,
            config,
            comparison,
            common_params,
        )

    tracking_dir = ARTIFACTS_DIR / "tracking"

    tracking_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_ids_path = tracking_dir / "run_ids.json"

    run_ids_path.write_text(
        json.dumps(run_ids, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("MLFLOW TRACKING COMPLETED")
    print("=" * 60)

    print(json.dumps(run_ids, indent=4))
    print("\nRun IDs saved to:", run_ids_path)
    print("Open MLflow at:", TRACKING_URI)


if __name__ == "__main__":
    main()
