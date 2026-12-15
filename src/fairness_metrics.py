
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
)


def group_size(y_true, y_pred):
    return len(y_true)


def base_rate(y_true, y_pred):
    return float(np.mean(y_true))


def positive_predictive_value(y_true, y_pred):
    return precision_score(
        y_true, y_pred, zero_division=0
    )


def calculate_group_metrics(y_true, y_pred, sensitive):
    metrics = {
        "group_size": group_size,
        "base_rate": base_rate,
        "accuracy": accuracy_score,
        "selection_rate": selection_rate,
        "TPR": true_positive_rate,
        "FPR": false_positive_rate,
        "FNR": false_negative_rate,
        "PPV": positive_predictive_value,
    }

    frame = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    return frame.by_group


def calculate_equalized_odds(y_true, y_pred, sensitive):
    return float(
        equalized_odds_difference(
            y_true,
            y_pred,
            sensitive_features=sensitive,
        )
    )


def calculate_confusion_matrices(y_true, y_pred, sensitive):
    df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "predicted": np.asarray(y_pred),
        "race": np.asarray(sensitive),
    })

    results = {}

    for group, data in df.groupby("race"):
        tn, fp, fn, tp = confusion_matrix(
            data["actual"],
            data["predicted"],
            labels=[0, 1],
        ).ravel()

        results[group] = {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        }

    return pd.DataFrame.from_dict(
        results, orient="index"
    )
