
import joblib
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer

from src.evaluate import (
    DECISION_THRESHOLD,
    evaluate_predictions,
)
from src.fairness_metrics import calculate_group_metrics
from src.prepare_data import (
    FEATURES,
    PROCESSED_DIR,
    RANDOM_SEED,
    ROOT,
    TARGET,
)
from src.train import MODEL_PATH
from src.validate_data import validate_dataset
from src.visualizations import (
    calculate_probability_calibration,
    plot_probability_calibration,
)

MITIGATED_DIR = ROOT / "artifacts" / "mitigated"
MITIGATED_MODEL_PATH = MITIGATED_DIR / "model.joblib"

CONSTRAINT = "equalized_odds"
OBJECTIVE = "accuracy_score"


def fit_mitigation(model, train):
    optimizer = ThresholdOptimizer(
        estimator=model,
        constraints=CONSTRAINT,
        objective=OBJECTIVE,
        prefit=True,
        predict_method="predict_proba",
    )

    optimizer.fit(
        train[FEATURES],
        train[TARGET],
        sensitive_features=train["race"],
    )

    return optimizer


def predict_mitigated(optimizer, data):
    return optimizer.predict(
        data[FEATURES],
        sensitive_features=data["race"],
        random_state=RANDOM_SEED,
    )


def calculate_decision_outcomes(
    y_true, y_pred, sensitive, stage
):
    df = pd.DataFrame({
        "race": np.asarray(sensitive),
        "decision": np.asarray(y_pred),
        "actual": np.asarray(y_true),
    })

    outcomes = (
        df.groupby(["race", "decision"])
        .agg(
            group_size=("actual", "count"),
            positive_count=("actual", "sum"),
            observed_rate=("actual", "mean"),
        )
        .reset_index()
    )

    outcomes.insert(0, "stage", stage)

    return outcomes


def main():
    train = pd.read_csv(
        PROCESSED_DIR / "train.csv"
    )

    test = pd.read_csv(
        PROCESSED_DIR / "test.csv"
    )

    validate_dataset(train)
    validate_dataset(test)

    model = joblib.load(MODEL_PATH)

    X_test = test[FEATURES]
    y_true = test[TARGET]
    sensitive = test["race"]

    # Original logistic regression probabilities
    probabilities_before = model.predict_proba(
        X_test
    )[:, 1]

    baseline_predictions = (
        probabilities_before >= DECISION_THRESHOLD
    ).astype(int)

    print("=" * 60)
    print("FAIRNESS MITIGATION - EQUALIZED ODDS")
    print("=" * 60)

    print("\nTraining samples:", len(train))
    print("Testing samples:", len(test))
    print("Constraint:", CONSTRAINT)
    print("Objective:", OBJECTIVE)
    print("Random seed:", RANDOM_SEED)

    # Fit postprocessing on training data only
    print("\nFitting ThresholdOptimizer...")

    optimizer = fit_mitigation(model, train)

    # Evaluate mitigated decisions on held-out data
    mitigated_predictions = predict_mitigated(
        optimizer, test
    )

    MITIGATED_DIR.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(
        optimizer, MITIGATED_MODEL_PATH
    )

    print("\nMitigated model saved to:")
    print(MITIGATED_MODEL_PATH)

    # Verify that the underlying scores did not change
    probabilities_after = model.predict_proba(
        X_test
    )[:, 1]

    np.testing.assert_allclose(
        probabilities_before,
        probabilities_after,
    )

    print("\nUnderlying probabilities unchanged: PASSED")

    # Evaluate performance and fairness
    print("\nMITIGATED TEST RESULTS")
    print(
        "AUC and Brier score refer to the "
        "unchanged logistic regression probabilities."
    )

    mitigated_metrics, _ = evaluate_predictions(
        y_true,
        mitigated_predictions,
        sensitive,
        probabilities_after,
        MITIGATED_DIR,
    )

    baseline_metrics = calculate_group_metrics(
        y_true,
        baseline_predictions,
        sensitive,
    )

    # Compare fairness before and after mitigation
    comparison_metrics = [
        "accuracy",
        "selection_rate",
        "TPR",
        "FPR",
        "FNR",
        "PPV",
    ]

    comparison = pd.concat(
        [
            baseline_metrics[comparison_metrics],
            mitigated_metrics[comparison_metrics],
        ],
        keys=["before", "after"],
        names=["stage", "race"],
    )

    comparison.to_csv(
        MITIGATED_DIR / "comparison.csv"
    )

    print("\nBefore/after mitigation:")
    print(comparison.round(4).to_string())

    # Recheck calibration of the original probabilities
    calibration = calculate_probability_calibration(
        y_true,
        probabilities_after,
        sensitive,
    )

    calibration.to_csv(
        MITIGATED_DIR / "calibration.csv",
        index=False,
    )

    plot_probability_calibration(
        calibration,
        MITIGATED_DIR / "calibration.png",
    )

    # Analyze observed outcomes in decision categories
    before_outcomes = calculate_decision_outcomes(
        y_true,
        baseline_predictions,
        sensitive,
        "before",
    )

    after_outcomes = calculate_decision_outcomes(
        y_true,
        mitigated_predictions,
        sensitive,
        "after",
    )

    decision_outcomes = pd.concat(
        [before_outcomes, after_outcomes],
        ignore_index=True,
    )

    decision_outcomes.to_csv(
        MITIGATED_DIR / "decision_outcomes.csv",
        index=False,
    )

    print("\nObserved rates by decision category:")
    print(
        decision_outcomes.round(4)
        .to_string(index=False)
    )

    print("\nFairness mitigation completed.")
    print("Results saved to:", MITIGATED_DIR)


if __name__ == "__main__":
    main()
