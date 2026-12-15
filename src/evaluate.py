
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from src.fairness_metrics import (
    calculate_confusion_matrices,
    calculate_equalized_odds,
    calculate_group_metrics,
)
from src.prepare_data import (
    FEATURES,
    PROCESSED_DIR,
    TARGET,
)
from src.train import MODEL_DIR, MODEL_PATH
from src.validate_data import validate_dataset
from src.visualizations import (
    calculate_probability_calibration,
    plot_probability_calibration,
)

DECISION_THRESHOLD = 0.5


def evaluate_predictions(
    y_true,
    y_pred,
    sensitive,
    probabilities,
    output_dir,
):
    group_metrics = calculate_group_metrics(
        y_true, y_pred, sensitive
    )

    confusion_matrices = calculate_confusion_matrices(
        y_true, y_pred, sensitive
    )

    eod = calculate_equalized_odds(
        y_true, y_pred, sensitive
    )

    fpr_gap = (
        group_metrics["FPR"].max()
        - group_metrics["FPR"].min()
    )

    overall_metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, probabilities),
        "brier_score": brier_score_loss(
            y_true, probabilities
        ),
        "equalized_odds_difference": eod,
        "fpr_gap": fpr_gap,
    }

    print("\nConfusion matrices:")
    print(confusion_matrices)

    print("\nPer-group metrics:")
    print(group_metrics.round(4).to_string())

    print("\nOverall metrics:")

    for name, value in overall_metrics.items():
        print(f"{name}: {value:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)

    group_metrics.to_csv(
        output_dir / "group_metrics.csv"
    )

    confusion_matrices.to_csv(
        output_dir / "confusion_matrices.csv"
    )

    pd.DataFrame([overall_metrics]).to_csv(
        output_dir / "overall_metrics.csv",
        index=False,
    )

    return group_metrics, overall_metrics


def main():
    test = pd.read_csv(
        PROCESSED_DIR / "test.csv"
    )

    validate_dataset(test)

    model = joblib.load(MODEL_PATH)

    X_test = test[FEATURES]
    y_true = test[TARGET]
    sensitive = test["race"]

    probabilities = model.predict_proba(X_test)[:, 1]

    y_pred = (
        probabilities >= DECISION_THRESHOLD
    ).astype(int)

    print("=" * 60)
    print("LOGISTIC REGRESSION - BASELINE TEST")
    print("=" * 60)

    print("\nTesting samples:", len(test))
    print("Decision threshold:", DECISION_THRESHOLD)

    # Evaluate performance and fairness
    evaluate_predictions(
        y_true,
        y_pred,
        sensitive,
        probabilities,
        MODEL_DIR,
    )

    # Probability calibration analysis
    calibration = calculate_probability_calibration(
        y_true,
        probabilities,
        sensitive,
    )

    calibration.to_csv(
        MODEL_DIR / "calibration.csv",
        index=False,
    )

    print("\nProbability calibration:")
    print(calibration.round(4).to_string(index=False))

    # Generate calibration figure
    plot_probability_calibration(
        calibration,
        MODEL_DIR / "calibration.png",
    )

    print("\nEvaluation completed successfully.")
    print("Results saved to:", MODEL_DIR)


if __name__ == "__main__":
    main()
