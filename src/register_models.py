
import json
from importlib.metadata import version

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.prepare_data import (
    FEATURES,
    PROCESSED_DIR,
    RANDOM_SEED,
    ROOT,
)
from src.tracking import TRACKING_URI

ARTIFACTS_DIR = ROOT / "artifacts"

TRACKING_DIR = ARTIFACTS_DIR / "tracking"

MODEL_CONFIGS = {
    "baseline": {
        "name": "compas-logistic-regression",
        "path": ARTIFACTS_DIR / "baseline" / "model.joblib",
        "mitigated": False,
    },
    "mitigated": {
        "name": "compas-equalized-odds",
        "path": ARTIFACTS_DIR / "mitigated" / "model.joblib",
        "mitigated": True,
    },
}


class FairnessAuditModel(mlflow.pyfunc.PythonModel):

    def __init__(self, mitigated):
        self.mitigated = mitigated
        self.features = [
            "age",
            "priors_count",
            "c_charge_degree",
        ]
        self.random_seed = 42

    def load_context(self, context):
        self.model = joblib.load(
            context.artifacts["model_file"]
        )

    def predict(self, context, model_input, params=None):
        X = model_input[self.features]

        if self.mitigated:
            return self.model.predict(
                X,
                sensitive_features=model_input["race"],
                random_state=self.random_seed,
            )

        probabilities = self.model.predict_proba(X)[:, 1]

        return (probabilities >= 0.5).astype(int)


def get_requirements():
    packages = [
        "mlflow",
        "pandas",
        "numpy",
        "scikit-learn",
        "fairlearn",
        "joblib",
        "cloudpickle",
        "scipy",
    ]

    return [
        f"{package}=={version(package)}"
        for package in packages
    ]


def get_example(mitigated):
    example = pd.DataFrame({
        "age": [25, 40],
        "priors_count": [1, 3],
        "c_charge_degree": ["M", "F"],
    })

    if mitigated:
        example["race"] = [
            "African-American",
            "Caucasian",
        ]

    return example


def get_predictions(model, data, mitigated):
    if mitigated:
        return model.predict(
            data[FEATURES],
            sensitive_features=data["race"],
            random_state=RANDOM_SEED,
        )

    probabilities = model.predict_proba(
        data[FEATURES]
    )[:, 1]

    return (probabilities >= 0.5).astype(int)


def register_model(config, run_id):
    client = MlflowClient()

    model_name = config["name"]
    model_path = config["path"]
    mitigated = config["mitigated"]

    model = joblib.load(model_path)

    example = get_example(mitigated)

    predictions = get_predictions(
        model, example, mitigated
    )

    signature = infer_signature(
        example, predictions
    )

    existing_metrics = client.get_run(
        run_id
    ).data.metrics

    print("\n" + "=" * 60)
    print("Registering:", model_name)
    print("Source run:", run_id)
    print("=" * 60)

    # Reopen the existing experiment run
    with mlflow.start_run(run_id=run_id):
        model_info = mlflow.pyfunc.log_model(
            name="audit_model",
            python_model=FairnessAuditModel(mitigated),
            artifacts={
                "model_file": str(model_path),
            },
            signature=signature,
            input_example=example,
            pip_requirements=get_requirements(),
            registered_model_name=model_name,
            metadata={
                "intended_use": "educational_audit_only",
                "random_seed": RANDOM_SEED,
            },
        )

        # Associate fairness metrics with the logged model
        mlflow.log_metrics(
            existing_metrics,
            model_id=model_info.model_id,
        )

        model_version = str(
            model_info.registered_model_version
        )

    client.update_model_version(
        name=model_name,
        version=model_version,
        description=(
            "Historical COMPAS fairness experiment. "
            "For educational evaluation only. "
            "Not intended for judicial decisions."
        ),
    )

    client.set_model_version_tag(
        model_name,
        model_version,
        "purpose",
        "educational_audit",
    )

    model_uri = (
        f"models:/{model_name}/{model_version}"
    )

    print("Registered model:", model_name)
    print("Version:", model_version)
    print("Model URI:", model_uri)

    return model_uri


def verify_registered_model(config, model_uri):
    test = pd.read_csv(
        PROCESSED_DIR / "test.csv"
    )

    mitigated = config["mitigated"]

    local_model = joblib.load(
        config["path"]
    )

    expected = get_predictions(
        local_model, test, mitigated
    )

    registered_model = mlflow.pyfunc.load_model(
        model_uri
    )

    columns = FEATURES.copy()

    if mitigated:
        columns.append("race")

    actual = registered_model.predict(
        test[columns]
    )

    np.testing.assert_array_equal(
        expected, actual
    )

    print("Registry loading: PASSED")
    print("Prediction consistency: PASSED")
    print("Verified samples:", len(test))


def main():
    mlflow.set_tracking_uri(TRACKING_URI)

    run_ids = json.loads(
        (TRACKING_DIR / "run_ids.json").read_text(
            encoding="utf-8"
        )
    )

    registered_models = {}

    for key, config in MODEL_CONFIGS.items():
        model_uri = register_model(
            config, run_ids[key]
        )

        verify_registered_model(
            config, model_uri
        )

        registered_models[key] = model_uri

    output_path = (
        TRACKING_DIR / "registered_models.json"
    )

    output_path.write_text(
        json.dumps(registered_models, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("MODEL REGISTRATION COMPLETED")
    print("=" * 60)

    print(json.dumps(registered_models, indent=4))


if __name__ == "__main__":
    main()
