
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.prepare_data import ROOT

plt.switch_backend("Agg")

ARTIFACTS_DIR = ROOT / "artifacts"
OUTPUT_DIR = ARTIFACTS_DIR / "diagnostics"

GROUPS = ["African-American", "Caucasian"]

MODEL_DIRS = {
    "COMPAS": ARTIFACTS_DIR / "compas" / "test",
    "Logistic Regression": ARTIFACTS_DIR / "baseline",
    "Mitigated": ARTIFACTS_DIR / "mitigated",
}

SPARSE_THRESHOLD = 20


def calculate_error_summary():
    rows = []

    for name, directory in MODEL_DIRS.items():
        matrix = pd.read_csv(
            directory / "confusion_matrices.csv",
            index_col=0,
        )

        totals = matrix[["TN", "FP", "FN", "TP"]].sum()

        tn = int(totals["TN"])
        fp = int(totals["FP"])
        fn = int(totals["FN"])
        tp = int(totals["TP"])

        total = tn + fp + fn + tp

        tpr = tp / (tp + fn)
        tnr = tn / (tn + fp)

        rows.append({
            "model": name,
            "samples": total,
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "correct_predictions": tp + tn,
            "incorrect_predictions": fp + fn,
            "accuracy": (tp + tn) / total,
            "balanced_accuracy": (tpr + tnr) / 2,
        })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUTPUT_DIR / "error_summary.csv",
        index=False,
    )

    return summary


def calculate_group_error_changes():
    before = pd.read_csv(
        MODEL_DIRS["Logistic Regression"]
        / "confusion_matrices.csv",
        index_col=0,
    ).loc[GROUPS]

    after = pd.read_csv(
        MODEL_DIRS["Mitigated"]
        / "confusion_matrices.csv",
        index_col=0,
    ).loc[GROUPS]

    rows = []

    for group in GROUPS:
        for metric in ["FP", "FN"]:
            before_value = int(before.loc[group, metric])
            after_value = int(after.loc[group, metric])

            rows.append({
                "race": group,
                "metric": metric,
                "before": before_value,
                "after": after_value,
                "change": after_value - before_value,
            })

    changes = pd.DataFrame(rows)

    changes.to_csv(
        OUTPUT_DIR / "group_error_changes.csv",
        index=False,
    )

    return changes


def plot_error_changes(changes):
    labels = [
        f"{row.race} - {row.metric}"
        for row in changes.itertuples()
    ]

    values = changes["change"].to_numpy()

    colors = [
        "#C45B52" if value > 0 else "#258C68"
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(11, 5))

    bars = ax.barh(
        labels,
        values,
        color=colors,
        height=0.55,
    )

    ax.bar_label(
        bars,
        labels=[f"{value:+d}" for value in values],
        padding=5,
        fontsize=11,
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlim(
        min(values.min() - 15, -15),
        max(values.max() + 15, 15),
    )

    ax.invert_yaxis()

    ax.set_xlabel("Change in number of errors")
    ax.set_title(
        "Absolute Error Changes After Fairness Mitigation",
        fontsize=14,
    )

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.02,
        "Negative = fewer errors | Positive = more errors",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    fig.savefig(
        OUTPUT_DIR / "error_impact.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_calibration_coverage(compas, baseline):
    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 5.5),
    )

    configurations = [
        (
            compas,
            "decile_score",
            list(range(1, 11)),
            [str(i) for i in range(1, 11)],
            "COMPAS decile scores",
        ),
        (
            baseline,
            "probability_bin",
            list(range(10)),
            [
                f"{i * 10}-{(i + 1) * 10}%"
                for i in range(10)
            ],
            "Logistic regression probability bins",
        ),
    ]

    maximum = max(
        compas["group_size"].max(),
        baseline["group_size"].max(),
    )

    for ax, config in zip(axes, configurations):
        data, column, bins, labels, title = config

        counts = data.pivot(
            index="race",
            columns=column,
            values="group_size",
        ).reindex(
            index=GROUPS,
            columns=bins,
            fill_value=0,
        ).fillna(0)

        values = counts.to_numpy()

        ax.imshow(
            values,
            cmap="Blues",
            aspect="auto",
            vmin=0,
            vmax=maximum,
        )

        ax.set_xticks(
            range(len(labels)),
            labels,
        )

        ax.set_yticks(
            range(len(GROUPS)),
            GROUPS,
        )

        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                count = int(values[i, j])

                label = (
                    f"{count}*"
                    if count < SPARSE_THRESHOLD
                    else str(count)
                )

                color = (
                    "white"
                    if count > maximum * 0.55
                    else "black"
                )

                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                )

        ax.set_title(title, fontsize=12)

    fig.suptitle(
        "Calibration Coverage by Demographic Group",
        fontsize=15,
    )

    fig.text(
        0.5,
        0.02,
        "* Fewer than 20 observations: interpret with caution.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 0.93))

    fig.savefig(
        OUTPUT_DIR / "calibration_coverage.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_decision_outcomes(data):
    labels = [
        "African-American\nLow-risk",
        "African-American\nHigh-risk",
        "Caucasian\nLow-risk",
        "Caucasian\nHigh-risk",
    ]

    combinations = [
        (group, decision)
        for group in GROUPS
        for decision in [0, 1]
    ]

    indexed = data.set_index(
        ["stage", "race", "decision"]
    )

    before = [
        indexed.loc[
            ("before", group, decision),
            "observed_rate",
        ] * 100
        for group, decision in combinations
    ]

    after = [
        indexed.loc[
            ("after", group, decision),
            "observed_rate",
        ] * 100
        for group, decision in combinations
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars_before = ax.bar(
        x - width / 2,
        before,
        width,
        label="Before mitigation",
        color="#64748B",
    )

    bars_after = ax.bar(
        x + width / 2,
        after,
        width,
        label="After mitigation",
        color="#258C68",
    )

    ax.bar_label(
        bars_before,
        fmt="%.1f%%",
        padding=4,
    )

    ax.bar_label(
        bars_after,
        fmt="%.1f%%",
        padding=4,
    )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)

    ax.set_ylabel(
        "Observed two-year recidivism rate (%)"
    )

    ax.set_title(
        "Observed Outcomes by Classification Decision",
        fontsize=15,
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.02,
        "Decision-category outcome rates, not probability calibration.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    fig.savefig(
        OUTPUT_DIR / "decision_outcomes.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("SUPPLEMENTARY SCIENTIFIC DIAGNOSTICS")
    print("=" * 65)

    compas = pd.read_csv(
        MODEL_DIRS["COMPAS"] / "calibration.csv"
    )

    baseline = pd.read_csv(
        MODEL_DIRS["Logistic Regression"]
        / "calibration.csv"
    )

    mitigated = pd.read_csv(
        MODEL_DIRS["Mitigated"] / "calibration.csv"
    )

    decisions = pd.read_csv(
        MODEL_DIRS["Mitigated"]
        / "decision_outcomes.csv"
    )

    pd.testing.assert_frame_equal(
        baseline,
        mitigated,
        check_exact=True,
    )

    print("\nProbability calibration unchanged: PASSED")

    summary = calculate_error_summary()
    changes = calculate_group_error_changes()

    plot_error_changes(changes)
    plot_calibration_coverage(compas, baseline)
    plot_decision_outcomes(decisions)

    print("\nOVERALL ERROR SUMMARY")
    print(summary.round(4).to_string(index=False))

    print("\nPER-GROUP ERROR CHANGES")
    print(changes.to_string(index=False))

    print("\nSPARSE COMPAS SCORE BINS")
    print(
        compas[
            compas["group_size"] < SPARSE_THRESHOLD
        ].to_string(index=False)
    )

    print("\nSPARSE LOGISTIC PROBABILITY BINS")
    print(
        baseline[
            baseline["group_size"] < SPARSE_THRESHOLD
        ].to_string(index=False)
    )

    print("\nDECISION OUTCOMES")
    print(decisions.round(4).to_string(index=False))

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print("-", path.name)

    print("\n" + "=" * 65)
    print("SUPPLEMENTARY DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
