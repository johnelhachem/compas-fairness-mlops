
import matplotlib.pyplot as plt
import pandas as pd

plt.switch_backend("Agg")


def calculate_compas_calibration(df):
    calibration = (
        df.groupby(["race", "decile_score"])
        ["two_year_recid"]
        .agg(
            group_size="count",
            positive_count="sum",
            observed_rate="mean",
        )
        .reset_index()
    )

    return calibration


def plot_compas_calibration(calibration, output_path):
    fig, ax = plt.subplots(figsize=(9, 6))

    for group, data in calibration.groupby("race"):
        ax.plot(
            data["decile_score"],
            data["observed_rate"],
            marker="o",
            linewidth=2,
            label=group,
        )

    ax.set_title("COMPAS Calibration by Demographic Group")
    ax.set_xlabel("COMPAS Decile Score")
    ax.set_ylabel("Observed Recidivism Rate")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_group_metrics(group_metrics, output_path):
    metrics = [
        "selection_rate",
        "TPR",
        "FPR",
        "FNR",
        "PPV",
        "accuracy",
    ]

    ax = group_metrics[metrics].T.plot(
        kind="bar",
        figsize=(11, 6),
        rot=0,
        color=["#527ebc", "#d69a50"],
    )

    ax.set_title("COMPAS Fairness Metrics by Group")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Demographic group")

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def calculate_calibration_gap(calibration):
    rates = calibration.pivot(
        index="decile_score",
        columns="race",
        values="observed_rate",
    )

    rates["absolute_gap"] = (
        rates["African-American"]
        - rates["Caucasian"]
    ).abs()

    return rates


def calculate_probability_calibration(
    y_true, probabilities, sensitive
):
    df = pd.DataFrame({
        "race": list(sensitive),
        "actual": list(y_true),
        "probability": list(probabilities),
    })

    # Create 10 equal-width probability bins
    df["probability_bin"] = pd.cut(
        df["probability"],
        bins=[i / 10 for i in range(11)],
        include_lowest=True,
        labels=False,
    )

    calibration = (
        df.groupby(["race", "probability_bin"])
        .agg(
            group_size=("actual", "count"),
            mean_probability=("probability", "mean"),
            observed_rate=("actual", "mean"),
        )
        .reset_index()
    )

    return calibration


def plot_probability_calibration(
    calibration, output_path
):
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration",
    )

    for group, data in calibration.groupby("race"):
        ax.plot(
            data["mean_probability"],
            data["observed_rate"],
            marker="o",
            linewidth=2,
            label=group,
        )

    ax.set_title("Logistic Regression Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Recidivism Rate")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
