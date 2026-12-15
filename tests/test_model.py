
import joblib
import numpy as np
import pandas as pd
import pytest

from src.prepare_data import FEATURES
from src.train import train_model
from src.visualizations import (
    calculate_probability_calibration,
)


@pytest.fixture
def training_data():
    return pd.DataFrame({
        "age": [21, 25, 30, 35, 40, 45, 50, 55],
        "priors_count": [0, 1, 2, 5, 1, 0, 6, 2],
        "c_charge_degree": [
            "M", "F", "M", "F",
            "M", "F", "F", "M",
        ],
        "race": [
            "African-American", "Caucasian",
            "African-American", "Caucasian",
            "African-American", "Caucasian",
            "African-American", "Caucasian",
        ],
        "two_year_recid": [
            0, 1, 0, 1, 0, 0, 1, 1
        ],
    })


def test_model_training(training_data):
    model = train_model(training_data)

    assert model.classes_.tolist() == [0, 1]
    assert list(model.feature_names_in_) == FEATURES


def test_model_predictions(training_data):
    model = train_model(training_data)

    predictions = model.predict(
        training_data[FEATURES]
    )

    assert len(predictions) == len(training_data)
    assert set(predictions).issubset({0, 1})


def test_model_probabilities(training_data):
    model = train_model(training_data)

    probabilities = model.predict_proba(
        training_data[FEATURES]
    )

    assert probabilities.shape == (8, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(training_data)),
    )


def test_model_serialization(training_data, tmp_path):
    model = train_model(training_data)

    path = tmp_path / "model.joblib"

    joblib.dump(model, path)
    loaded_model = joblib.load(path)

    original = model.predict_proba(
        training_data[FEATURES]
    )

    restored = loaded_model.predict_proba(
        training_data[FEATURES]
    )

    np.testing.assert_allclose(original, restored)


def test_probability_calibration():
    calibration = calculate_probability_calibration(
        y_true=[0, 1, 0, 0],
        probabilities=[0.12, 0.18, 0.14, 0.16],
        sensitive=[
            "African-American",
            "African-American",
            "Caucasian",
            "Caucasian",
        ],
    )

    calibration = calibration.set_index("race")

    assert len(calibration) == 2

    assert calibration.loc[
        "African-American", "observed_rate"
    ] == pytest.approx(0.5)

    assert calibration.loc[
        "Caucasian", "observed_rate"
    ] == pytest.approx(0.0)

    assert calibration.loc[
        "African-American", "mean_probability"
    ] == pytest.approx(0.15)

    assert calibration.loc[
        "Caucasian", "mean_probability"
    ] == pytest.approx(0.15)
