
import matplotlib.pyplot as plt
import pandas as pd

from src.prepare_data import ROOT

plt.switch_backend("Agg")

ARTIFACTS_DIR = ROOT / "artifacts"
COMPARISON_DIR = ARTIFACTS_DIR / "comparison"

MODEL_DIRS = {
    "COMPAS": ARTIFACTS_DIR / "compas" / "test",
    "Logistic Regression": ARTIFACTS_DIR / "baseline",
    "Mitigated": ARTIFACTS_DIR / "mitigated",
}

MODEL_COLORS = [
    "#929292",
    "#527ebc",
    "#26966b",
]

GROUP_COLORS = [
    "#527ebc",
    "#d69a50",
]


def load_results():
    overall_rows = []
    group_frames = []

    for model_name, directory in MODEL_DIRS.items():
        overall = pd.read_csv(
            directory / "overall_metrics.csv"
        ).iloc[0].to_dict()

        groups = pd.read_csv(
            directory / "group_metrics.csv",
            index_col=0,
        )

        # Calculate additional fairness gaps
        for metric in [
            "TPR",
            "FNR",
            "PPV",
            "selection_rate",
        ]:
            overall[f"{metric.lower()}_gap"] = (
                groups[metric].max()
                - groups[metric].min()
            )

        overall["model"] = model_name
        overall_rows.append(overall)

        groups.index.name = "race"
        groups = groups.reset_index()
        groups.insert(0, "model", model_name)

        group_frames.append(groups)

    overall_comparison = pd.DataFrame(
        overall_rows
    ).set_index("model")

    group_comparison = pd.concat(
        group_frames,
        ignore_index=True,
    )

    return overall_comparison, group_comparison


def validate_comparison(group_comparison):
    reference = None

    for model_name in MODEL_DIRS:
        groups = group_comparison.loc[
            group_comparison["model"] == model_name
        ].set_index("race")

        current = groups[
            ["group_size", "base_rate"]
        ].sort_index()

        if reference is None:
            reference = current
        else:
            pd.testing.assert_frame_equal(
                reference,
                current,
            )

    print("Group sizes and base rates: PASSED")


def verify_calibration():
    baseline = pd.read_csv(
        MODEL_DIRS["Logistic Regression"]
        / "calibration.csv"
    )

    mitigated = pd.read_csv(
        MODEL_DIRS["Mitigated"]
        / "calibration.csv"
    )

    pd.testing.assert_frame_equal(
        baseline,
        mitigated,
        check_exact=True,
    )

    print("Probability calibration unchanged: PASSED")


def plot_accuracy_fairness(overall):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    labels = [
        "COMPAS",
        "Logistic\nRegression",
        "Mitigated",
    ]

    configurations = [
        ("accuracy", "Classification Accuracy"),
        (
            "equalized_odds_difference",
            "Equalized Odds Difference",
        ),
    ]

    for ax, (metric, title) in zip(
        axes, configurations, strict=True
    ):
        bars = ax.bar(
            labels,
            overall[metric] * 100,
            color=MODEL_COLORS,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4,
        )

        ax.set_title(title)
        ax.set_ylabel(
            "Accuracy (%)"
            if metric == "accuracy"
            else "Difference (percentage points)"
        )

        ax.set_ylim(
            0, 100 if metric == "accuracy" else 30
        )

        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Performance and Fairness Trade-off",
        fontsize=15,
    )

    fig.tight_layout()

    fig.savefig(
        COMPARISON_DIR / "accuracy_fairness.png",
        dpi=200,
    )

    plt.close(fig)


def plot_fairness_gaps(overall):
    metrics = [
        "fpr_gap",
        "tpr_gap",
        "ppv_gap",
        "selection_rate_gap",
    ]

    values = overall[metrics].T * 100

    values.index = [
        "FPR gap",
        "TPR gap",
        "PPV gap",
        "Selection rate gap",
    ]

    ax = values.plot(
        kind="bar",
        figsize=(12, 6),
        color=MODEL_COLORS,
        rot=0,
    )

    ax.set_title(
        "Fairness Gaps Across the Three Systems"
    )

    ax.set_ylabel(
        "Absolute difference (percentage points)"
    )

    ax.set_ylim(0, 30)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(title="System")

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        COMPARISON_DIR / "fairness_gaps.png",
        dpi=200,
    )

    plt.close(fig)


def plot_group_comparison(groups):
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    metrics = {
        "FPR": "False Positive Rate",
        "TPR": "True Positive Rate",
        "PPV": "Positive Predictive Value",
        "selection_rate": "Selection Rate",
    }

    for ax, (metric, title) in zip(
        axes.ravel(),
        metrics.items(),
        strict=True,
    ):
        values = groups.pivot(
            index="model",
            columns="race",
            values=metric,
        )

        values = values.reindex(
            index=list(MODEL_DIRS),
            columns=[
                "African-American",
                "Caucasian",
            ],
        )

        values.index = [
            "COMPAS",
            "Logistic\nRegression",
            "Mitigated",
        ]

        (values * 100).plot(
            kind="bar",
            ax=ax,
            color=GROUP_COLORS,
            rot=0,
        )

        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Rate (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Per-group Fairness Comparison",
        fontsize=15,
    )

    fig.tight_layout()

    fig.savefig(
        COMPARISON_DIR / "group_comparison.png",
        dpi=200,
    )

    plt.close(fig)


def print_tradeoff(overall):
    before = overall.loc["Logistic Regression"]
    after = overall.loc["Mitigated"]

    accuracy_cost = (
        before["accuracy"] - after["accuracy"]
    ) * 100

    eod_reduction = (
        1
        - after["equalized_odds_difference"]
        / before["equalized_odds_difference"]
    ) * 100

    ppv_gap_increase = (
        after["ppv_gap"] - before["ppv_gap"]
    ) * 100

    print("\nMITIGATION TRADE-OFF")

    print(
        f"Accuracy cost: {accuracy_cost:.2f} pp"
    )

    print(
        f"EOD relative reduction: "
        f"{eod_reduction:.2f}%"
    )

    print(
        f"PPV gap increase: "
        f"{ppv_gap_increase:.2f} pp"
    )


def main():
    COMPARISON_DIR.mkdir(
        parents=True, exist_ok=True
    )

    print("=" * 60)
    print("FINAL SCIENTIFIC COMPARISON")
    print("=" * 60)

    overall, groups = load_results()

    validate_comparison(groups)
    verify_calibration()

    overall.to_csv(
        COMPARISON_DIR / "overall_comparison.csv"
    )

    groups.to_csv(
        COMPARISON_DIR / "group_comparison.csv",
        index=False,
    )

    print("\nOVERALL COMPARISON")
    print(overall.round(4).to_string())

    print("\nPER-GROUP COMPARISON")
    print(groups.round(4).to_string(index=False))

    print_tradeoff(overall)

    plot_accuracy_fairness(overall)
    plot_fairness_gaps(overall)
    plot_group_comparison(groups)

    print("\nScientific comparison completed.")
    print("Results saved to:", COMPARISON_DIR)


if __name__ == "__main__":
    main()
