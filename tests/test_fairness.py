
import pandas as pd
import pytest

from src.fairness_metrics import (
    calculate_confusion_matrices,
    calculate_equalized_odds,
    calculate_group_metrics,
)
from src.visualizations import (
    calculate_calibration_gap,
    calculate_compas_calibration,
)


@pytest.fixture
def sample_predictions():
    y_true = [0, 0, 1, 1, 0, 0, 1, 1]
    y_pred = [0, 1, 1, 1, 0, 0, 0, 1]

    sensitive = (
        ["African-American"] * 4
        + ["Caucasian"] * 4
    )

    return y_true, y_pred, sensitive


def test_group_sizes(sample_predictions):
    y_true, y_pred, sensitive = sample_predictions

    metrics = calculate_group_metrics(
        y_true, y_pred, sensitive
    )

    assert metrics.loc["African-American", "group_size"] == 4
    assert metrics.loc["Caucasian", "group_size"] == 4


def test_group_error_rates(sample_predictions):
    y_true, y_pred, sensitive = sample_predictions

    metrics = calculate_group_metrics(
        y_true, y_pred, sensitive
    )

    assert metrics.loc["African-American", "FPR"] == pytest.approx(0.5)
    assert metrics.loc["African-American", "TPR"] == pytest.approx(1.0)

    assert metrics.loc["Caucasian", "FPR"] == pytest.approx(0.0)
    assert metrics.loc["Caucasian", "TPR"] == pytest.approx(0.5)


def test_confusion_matrices(sample_predictions):
    y_true, y_pred, sensitive = sample_predictions

    matrices = calculate_confusion_matrices(
        y_true, y_pred, sensitive
    )

    assert matrices.loc["African-American"].tolist() == [
        1, 1, 0, 2
    ]

    assert matrices.loc["Caucasian"].tolist() == [
        2, 0, 1, 1
    ]


def test_equalized_odds_difference(sample_predictions):
    y_true, y_pred, sensitive = sample_predictions

    eod = calculate_equalized_odds(
        y_true, y_pred, sensitive
    )

    assert eod == pytest.approx(0.5)


def test_perfect_equalized_odds(sample_predictions):
    y_true, _, sensitive = sample_predictions

    eod = calculate_equalized_odds(
        y_true, y_true, sensitive
    )

    assert eod == pytest.approx(0.0)


def test_calibration():
    df = pd.DataFrame({
        "race": (
            ["African-American"] * 4
            + ["Caucasian"] * 4
        ),
        "decile_score": [5] * 8,
        "two_year_recid": [
            0, 0, 1, 1,
            0, 1, 1, 1,
        ],
    })

    calibration = calculate_compas_calibration(df)
    gap = calculate_calibration_gap(calibration)

    assert gap.loc[5, "African-American"] == pytest.approx(0.5)
    assert gap.loc[5, "Caucasian"] == pytest.approx(0.75)
    assert gap.loc[5, "absolute_gap"] == pytest.approx(0.25)
