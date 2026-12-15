
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from src.fairness_metrics import (
    calculate_confusion_matrices,
    calculate_equalized_odds,
    calculate_group_metrics,
)
from src.prepare_data import PROCESSED_DIR, ROOT, TARGET
from src.visualizations import (
    calculate_calibration_gap,
    calculate_compas_calibration,
    plot_compas_calibration,
    plot_group_metrics,
)

ARTIFACTS_DIR = ROOT / "artifacts" / "compas"

COMPAS_THRESHOLD = 5


def audit_compas(df, dataset_name):
    y_true = df[TARGET]
    scores = df["decile_score"]
    sensitive = df["race"]

    # Convert original COMPAS scores into binary decisions
    y_pred = (scores >= COMPAS_THRESHOLD).astype(int)

    # Calculate fairness metrics
    group_metrics = calculate_group_metrics(
        y_true, y_pred, sensitive
    )

    confusion_matrices = calculate_confusion_matrices(
        y_true, y_pred, sensitive
    )

    eod = calculate_equalized_odds(
        y_true, y_pred, sensitive
    )

    accuracy = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, scores)

    print(f"\n{'=' * 60}")
    print(f"COMPAS AUDIT - {dataset_name.upper()}")
    print(f"{'=' * 60}")

    print("\nConfusion matrices:")
    print(confusion_matrices)

    print("\nPer-group metrics:")
    print(group_metrics.round(4).to_string())

    print("\nOverall metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Equalized odds difference: {eod:.4f}")

    fpr_gap = (
        group_metrics["FPR"].max()
        - group_metrics["FPR"].min()
    )

    print(f"FPR gap: {fpr_gap:.4f}")

    # Create output directory
    output_dir = ARTIFACTS_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save fairness metrics
    group_metrics.to_csv(
        output_dir / "group_metrics.csv"
    )

    confusion_matrices.to_csv(
        output_dir / "confusion_matrices.csv"
    )

    pd.DataFrame([{
        "accuracy": accuracy,
        "auc": auc,
        "equalized_odds_difference": eod,
        "fpr_gap": fpr_gap,
    }]).to_csv(
        output_dir / "overall_metrics.csv",
        index=False,
    )

    # Calibration analysis
    calibration = calculate_compas_calibration(df)

    calibration.to_csv(
        output_dir / "calibration.csv",
        index=False,
    )

    calibration_gap = calculate_calibration_gap(
        calibration
    )

    calibration_gap.to_csv(
        output_dir / "calibration_gap.csv"
    )

    print("\nCalibration by score:")
    print(calibration_gap.round(4).to_string())

    print(
        "\nMean absolute calibration gap:",
        round(calibration_gap["absolute_gap"].mean(), 4),
    )

    # Generate calibration figure
    plot_compas_calibration(
        calibration,
        output_dir / "calibration.png",
    )

    # Generate fairness metrics figure
    plot_group_metrics(
        group_metrics,
        output_dir / "fairness_metrics.png",
    )

    print(f"\nResults saved to: {output_dir}")


def main():
    clean = pd.read_csv(PROCESSED_DIR / "clean.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    audit_compas(clean, "full")
    audit_compas(test, "test")


if __name__ == "__main__":
    main()
