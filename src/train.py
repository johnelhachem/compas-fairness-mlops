
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.prepare_data import (
    FEATURES,
    PROCESSED_DIR,
    RANDOM_SEED,
    ROOT,
    TARGET,
)
from src.validate_data import validate_dataset

MODEL_DIR = ROOT / "artifacts" / "baseline"
MODEL_PATH = MODEL_DIR / "model.joblib"

NUMERICAL_FEATURES = ["age", "priors_count"]
CATEGORICAL_FEATURES = ["c_charge_degree"]


def build_model():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    classifier = LogisticRegression(
        random_state=RANDOM_SEED,
        max_iter=1000,
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    return model


def train_model(train):
    X_train = train[FEATURES]
    y_train = train[TARGET]

    model = build_model()
    model.fit(X_train, y_train)

    return model


def main():
    train = pd.read_csv(
        PROCESSED_DIR / "train.csv"
    )

    validate_dataset(train)

    print("Training logistic regression...")
    print("Training samples:", len(train))
    print("Input features:", FEATURES)
    print("Target:", TARGET)
    print("Random seed:", RANDOM_SEED)

    model = train_model(train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nTraining completed successfully.")
    print("Model saved to:", MODEL_PATH)

    print("\nModel configuration:")
    print(model)


if __name__ == "__main__":
    main()
