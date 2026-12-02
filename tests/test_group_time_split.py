"""Group- and time-aware validation plus target-leakage warnings."""

import numpy as np
import pandas as pd

from app.ml.evaluation import MLEvaluator


def _grouped_frame(groups=30, per_group=10, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(groups):
        offset = rng.normal(scale=5)
        for _ in range(per_group):
            x = rng.normal()
            rows.append({"patient": f"p{g}", "x": x, "y": 2 * x + offset + rng.normal(scale=0.1)})
    return pd.DataFrame(rows)


def test_group_regression_uses_group_folds_and_disjoint_holdout():
    data = _grouped_frame()
    result = MLEvaluator().evaluate(
        data, target="y", task="regression",
        methods=["linear_regression"], group_column="patient",
    )

    assert result["status"] == "EVALUATION"
    assert result["split"] == {"mode": "group", "column": "patient"}
    assert result["validation"] == "group_k_fold"
    assert result["final_test"]["status"] == "EVALUATED"
    assert result["final_test"]["validation"] == "group_holdout"
    assert result["final_test"]["group_overlap"] == 0
    # the group id itself must not be used as a feature
    assert result["dataset"]["features"] == 1


def test_group_classification_uses_stratified_group_folds():
    rng = np.random.default_rng(5)
    rows = []
    for g in range(40):
        label = g % 2
        for _ in range(8):
            rows.append({"grp": g, "x": rng.normal() + label, "t": label})
    result = MLEvaluator().evaluate(
        pd.DataFrame(rows), target="t", task="binary_classification",
        methods=["logistic_regression"], group_column="grp",
    )

    assert result["status"] == "EVALUATION"
    assert result["validation"] == "stratified_group_k_fold"
    assert result["final_test"]["group_overlap"] == 0


def test_time_split_keeps_chronology_even_when_rows_are_shuffled():
    n = 120
    stamps = pd.date_range("2024-01-01", periods=n, freq="D")
    data = pd.DataFrame({"when": stamps, "x": np.arange(n, dtype=float)})
    data["y"] = data["x"] * 3.0 + 1.0
    data = data.sample(frac=1.0, random_state=1).reset_index(drop=True)

    result = MLEvaluator().evaluate(
        data, target="y", task="regression",
        methods=["linear_regression"], time_column="when",
    )

    assert result["split"] == {"mode": "time", "column": "when"}
    assert result["validation"] == "time_series_split"
    final = result["final_test"]
    assert final["validation"] == "temporal_holdout"
    assert final["train_until"] < final["test_from"]
    assert final["test_rows"] == 24
    assert result["dataset"]["features"] == 1


def test_group_and_time_together_are_rejected():
    data = _grouped_frame()
    data["when"] = pd.date_range("2024-01-01", periods=len(data), freq="h")
    result = MLEvaluator().evaluate(
        data, target="y", task="regression", group_column="patient", time_column="when",
    )
    assert result["status"] == "ERROR"


def test_unknown_group_column_is_rejected():
    result = MLEvaluator().evaluate(
        _grouped_frame(), target="y", task="regression", group_column="nope",
    )
    assert result["status"] == "ERROR"


def test_regression_leakage_warning_for_near_copy_of_target():
    rng = np.random.default_rng(1)
    base = rng.normal(size=200)
    data = pd.DataFrame({
        "honest": rng.normal(size=200),
        "total": base * 1.0 + rng.normal(scale=1e-4, size=200),
        "y": base,
    })
    result = MLEvaluator().evaluate(
        data, target="y", task="regression", methods=["linear_regression"],
    )
    flagged = [w["column"] for w in result["leakage_warnings"]]
    assert flagged == ["total"]


def test_classification_leakage_warning_for_column_that_determines_target():
    rng = np.random.default_rng(2)
    label = rng.integers(0, 2, size=200)
    data = pd.DataFrame({
        "noise": rng.normal(size=200),
        "decision": np.where(label == 1, "approved", "rejected"),
        "t": label,
    })
    result = MLEvaluator().evaluate(
        data, target="t", task="binary_classification", methods=["logistic_regression"],
    )
    assert [w["column"] for w in result["leakage_warnings"]] == ["decision"]


def test_clean_data_has_no_leakage_warning():
    rng = np.random.default_rng(4)
    x = rng.normal(size=300)
    data = pd.DataFrame({"x": x, "z": rng.normal(size=300), "y": x + rng.normal(scale=2, size=300)})
    result = MLEvaluator().evaluate(
        data, target="y", task="regression", methods=["linear_regression"],
    )
    assert result["leakage_warnings"] == []
