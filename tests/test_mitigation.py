
import joblib
import numpy as np
import pandas as pd
import pytest

from src.mitigate import (
    calculate_decision_outcomes,
    fit_mitigation,
    predict_mitigated,
)
from src.prepare_data import FEATURES
from src.train import train_model


@pytest.fixture
def mitigation_data():
    rows = []

    for race in ["African-American", "Caucasian"]:
        for target in [0, 1]:
            for i in range(20):
                rows.append({
                    "age": 20 + i,
                    "priors_count": i % 5 + target,
                    "c_charge_degree": (
                        "F" if i % 2 == 0 else "M"
                    ),
                    "race": race,
                    "two_year_recid": target,
                })

    return pd.DataFrame(rows)


@pytest.fixture
def fitted_models(mitigation_data):
    model = train_model(mitigation_data)
    optimizer = fit_mitigation(
        model, mitigation_data
    )

    return model, optimizer


def test_mitigated_predictions(
    mitigation_data, fitted_models
):
    _, optimizer = fitted_models

    predictions = predict_mitigated(
        optimizer, mitigation_data
    )

    assert len(predictions) == len(mitigation_data)
    assert set(predictions).issubset({0, 1})


def test_mitigation_reproducibility(
    mitigation_data, fitted_models
):
    _, optimizer = fitted_models

    first = predict_mitigated(
        optimizer, mitigation_data
    )

    second = predict_mitigated(
        optimizer, mitigation_data
    )

    np.testing.assert_array_equal(first, second)


def test_original_probabilities_unchanged(
    mitigation_data,
):
    model = train_model(mitigation_data)
    X = mitigation_data[FEATURES]

    before = model.predict_proba(X)

    optimizer = fit_mitigation(
        model, mitigation_data
    )

    predict_mitigated(
        optimizer, mitigation_data
    )

    after = model.predict_proba(X)

    np.testing.assert_allclose(before, after)


def test_mitigated_model_serialization(
    mitigation_data, fitted_models, tmp_path
):
    _, optimizer = fitted_models

    path = tmp_path / "mitigated.joblib"

    joblib.dump(optimizer, path)
    restored = joblib.load(path)

    original_predictions = predict_mitigated(
        optimizer, mitigation_data
    )

    restored_predictions = predict_mitigated(
        restored, mitigation_data
    )

    np.testing.assert_array_equal(
        original_predictions,
        restored_predictions,
    )


def test_decision_outcomes():
    outcomes = calculate_decision_outcomes(
        y_true=[0, 1, 1, 0, 0, 1],
        y_pred=[1, 1, 1, 1, 1, 1],
        sensitive=[
            "African-American",
            "African-American",
            "African-American",
            "Caucasian",
            "Caucasian",
            "Caucasian",
        ],
        stage="after",
    )

    outcomes = outcomes.set_index("race")

    assert outcomes.loc[
        "African-American", "group_size"
    ] == 3

    assert outcomes.loc[
        "Caucasian", "group_size"
    ] == 3

    assert outcomes.loc[
        "African-American", "observed_rate"
    ] == pytest.approx(2 / 3)

    assert outcomes.loc[
        "Caucasian", "observed_rate"
    ] == pytest.approx(1 / 3)
