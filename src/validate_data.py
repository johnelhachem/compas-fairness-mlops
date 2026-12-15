
import pandas as pd

from src.prepare_data import (
    COLUMNS,
    GROUPS,
    PROCESSED_DIR,
    TARGET,
)


def validate_dataset(df):
    if list(df.columns) != COLUMNS:
        raise ValueError("Invalid dataset columns")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values")

    if set(df["race"].unique()) != set(GROUPS):
        raise ValueError("Invalid demographic groups")

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Invalid target values")

    if not df["decile_score"].between(1, 10).all():
        raise ValueError("Invalid COMPAS scores")

    if not df["age"].between(18, 100).all():
        raise ValueError("Invalid age values")

    if not (df["priors_count"] >= 0).all():
        raise ValueError("Invalid priors count")

    if not df["c_charge_degree"].isin(["F", "M"]).all():
        raise ValueError("Invalid charge degree")


def validate_splits(clean, train, test):
    if len(train) + len(test) != len(clean):
        raise ValueError("Incorrect split sizes")

    test_ratio = len(test) / len(clean)

    if abs(test_ratio - 0.30) > 0.001:
        raise ValueError("Incorrect test ratio")

    for group in GROUPS:
        clean_rate = clean.loc[
            clean["race"] == group, TARGET
        ].mean()

        train_rate = train.loc[
            train["race"] == group, TARGET
        ].mean()

        test_rate = test.loc[
            test["race"] == group, TARGET
        ].mean()

        if abs(train_rate - clean_rate) > 0.02:
            raise ValueError("Training base rate mismatch")

        if abs(test_rate - clean_rate) > 0.02:
            raise ValueError("Testing base rate mismatch")


def main():
    clean = pd.read_csv(PROCESSED_DIR / "clean.csv")
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    for name, df in [
        ("Clean", clean),
        ("Train", train),
        ("Test", test),
    ]:
        validate_dataset(df)
        print(f"{name} dataset: PASSED ({len(df)} records)")

    validate_splits(clean, train, test)

    print("Train/test split validation: PASSED")
    print("All data validation checks passed!")


if __name__ == "__main__":
    main()
