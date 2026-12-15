
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

# Configuration
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/raw/compas-scores-two-years.csv"
PROCESSED_DIR = ROOT / "data/processed"

DATA_URL = (
    "https://raw.githubusercontent.com/propublica/"
    "compas-analysis/master/compas-scores-two-years.csv"
)

RANDOM_SEED = 42
TEST_SIZE = 0.30

GROUPS = ["African-American", "Caucasian"]

FEATURES = ["age", "priors_count", "c_charge_degree"]
TARGET = "two_year_recid"
SENSITIVE_FEATURE = "race"

COLUMNS = FEATURES + [
    SENSITIVE_FEATURE,
    "decile_score",
    TARGET,
]


def download_data():
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not RAW_PATH.exists():
        print("Downloading COMPAS dataset...")
        urlretrieve(DATA_URL, RAW_PATH)
    else:
        print("Dataset already downloaded.")


def filter_data(df):
    # Apply ProPublica's standard filters
    filtered = df.loc[
        df["days_b_screening_arrest"].between(-30, 30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
        & df["score_text"].notna()
    ].copy()

    print("After standard filters:", len(filtered))

    # Keep the two groups required by F1
    filtered = filtered[
        filtered["race"].isin(GROUPS)
    ].copy()

    # Keep only the required columns
    filtered = filtered[COLUMNS].reset_index(drop=True)

    return filtered


def print_statistics(df):
    print("\nGroup statistics:")

    statistics = df.groupby("race")[TARGET].agg(
        group_size="count",
        positive_count="sum",
        base_rate="mean",
    )

    print(statistics.round(4))


def split_data(df):
    train, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df[[SENSITIVE_FEATURE, TARGET]],
    )

    return train, test


def main():
    download_data()

    df = pd.read_csv(RAW_PATH)
    print("Original dataset:", df.shape)

    clean = filter_data(df)

    print("Final filtered dataset:", clean.shape)

    print("\nMissing values:")
    print(clean.isna().sum())

    print_statistics(clean)

    train, test = split_data(clean)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    clean.to_csv(
        PROCESSED_DIR / "clean.csv", index=False
    )

    train.to_csv(
        PROCESSED_DIR / "train.csv", index=False
    )

    test.to_csv(
        PROCESSED_DIR / "test.csv", index=False
    )

    print("\nTraining samples:", len(train))
    print("Testing samples:", len(test))

    print("\nTraining statistics:")
    print_statistics(train)

    print("\nTesting statistics:")
    print_statistics(test)

    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()
