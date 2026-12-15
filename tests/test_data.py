
import pandas as pd
import pytest

from src.prepare_data import (
    COLUMNS,
    filter_data,
    split_data,
)
from src.validate_data import (
    validate_dataset,
    validate_splits,
)


@pytest.fixture
def sample_data():
    rows = []

    for race in ["African-American", "Caucasian"]:
        for target in [0, 1]:
            for i in range(20):
                rows.append({
                    "age": 20 + i,
                    "priors_count": i % 5,
                    "c_charge_degree": "F",
                    "race": race,
                    "decile_score": 3 + target * 4,
                    "two_year_recid": target,
                    "days_b_screening_arrest": 0,
                    "is_recid": target,
                    "score_text": "Low" if target == 0 else "High",
                })

    return pd.DataFrame(rows)


def test_filter_valid_data(sample_data):
    clean = filter_data(sample_data)

    assert len(clean) == 80
    assert list(clean.columns) == COLUMNS


@pytest.mark.parametrize(
    "column,value",
    [
        ("days_b_screening_arrest", 31),
        ("days_b_screening_arrest", -31),
        ("is_recid", -1),
        ("c_charge_degree", "O"),
        ("score_text", "N/A"),
        ("score_text", None),
        ("race", "Other"),
    ],
)
def test_filter_invalid_records(sample_data, column, value):
    sample_data.loc[0, column] = value

    clean = filter_data(sample_data)

    assert len(clean) == 79


def test_valid_dataset(sample_data):
    clean = filter_data(sample_data)

    validate_dataset(clean)


def test_missing_values(sample_data):
    clean = filter_data(sample_data)
    clean.loc[0, "age"] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_dataset(clean)


def test_invalid_compas_score(sample_data):
    clean = filter_data(sample_data)
    clean.loc[0, "decile_score"] = 11

    with pytest.raises(ValueError, match="Invalid COMPAS scores"):
        validate_dataset(clean)


def test_split_sizes(sample_data):
    clean = filter_data(sample_data)
    train, test = split_data(clean)

    assert len(train) == 56
    assert len(test) == 24

    validate_splits(clean, train, test)


def test_no_split_overlap(sample_data):
    clean = filter_data(sample_data)
    train, test = split_data(clean)

    assert set(train.index).isdisjoint(test.index)
    assert set(train.index) | set(test.index) == set(clean.index)


def test_split_reproducibility(sample_data):
    clean = filter_data(sample_data)

    train1, test1 = split_data(clean)
    train2, test2 = split_data(clean)

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(test1, test2)
