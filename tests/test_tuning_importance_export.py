"""Nested tuning, permutation importance, model export and stronger leakage checks."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes

from app.ml.evaluation import TUNING_GRIDS, MLEvaluator
from app.ml.registry import ModelRegistry


def _cancer():
    data = load_breast_cancer(as_frame=True).frame.copy()
    return data.rename(columns={"target": "target"})


def _diabetes():
    return load_diabetes(as_frame=True).frame.copy().rename(columns={"target": "target"})


# ---------- stronger leakage detection ----------

def test_target_that_is_a_nonmonotonic_function_of_a_column_is_caught():
    """y = x**2 with symmetric x: Pearson and Spearman both read ~0."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    data = pd.DataFrame({"honest": rng.normal(size=400), "base": x, "y": x ** 2})
    assert abs(pd.Series(x).corr(pd.Series(x ** 2), method="spearman")) < 0.2
    result = MLEvaluator().evaluate(data, target="y", task="regression", methods=["ridge_regression"])
    kinds = {w["column"]: w["kind"] for w in result["leakage_warnings"]}
    assert kinds == {"base": "single_feature_near_perfect"}


def test_bucketed_copy_of_class_target_is_caught():
    rng = np.random.default_rng(1)
    score = rng.normal(size=500)
    data = pd.DataFrame({
        "noise": rng.normal(size=500),
        "score": score,  # legitimate-looking continuous predictor of the label
        "t": (score > 0).astype(int),
    })
    result = MLEvaluator().evaluate(
        data, target="t", task="binary_classification", methods=["logistic_regression"],
    )
    assert [w["column"] for w in result["leakage_warnings"]] == ["score"]


def test_noisy_legitimate_predictor_is_not_flagged():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    data = pd.DataFrame({"x": x, "y": x + rng.normal(scale=1.0, size=500)})
    result = MLEvaluator().evaluate(data, target="y", task="regression", methods=["ridge_regression"])
    assert result["leakage_warnings"] == []


# ---------- permutation importance ----------

def test_permutation_importance_ranks_the_informative_column_first():
    rng = np.random.default_rng(3)
    signal = rng.normal(size=300)
    data = pd.DataFrame({"noise": rng.normal(size=300), "signal": signal, "y": signal * 3 + rng.normal(scale=0.1, size=300)})
    result = MLEvaluator().evaluate(data, target="y", task="regression", methods=["linear_regression"])
    importance = result["final_test"]["feature_importance"]
    assert importance[0]["feature"] == "signal"
    assert importance[0]["importance"] > 10 * abs(importance[-1]["importance"])


# ---------- nested tuning ----------

def test_tuning_is_off_by_default():
    result = MLEvaluator().evaluate(
        _cancer(), target="target", task="binary_classification",
        methods=["random_forest_classifier"],
    )
    assert result["tuning"]["enabled"] is False
    assert result["final_test"]["tuned"] is False
    assert result["final_test"]["best_params"] is None


def test_tuning_runs_nested_and_reports_best_params():
    result = MLEvaluator(tune=True, tune_iterations=3).evaluate(
        _cancer(), target="target", task="binary_classification",
        methods=["logistic_regression"],
    )
    assert result["status"] == "EVALUATION"
    assert result["tuning"]["enabled"] is True
    assert result["final_test"]["tuned"] is True
    assert "C" in result["final_test"]["best_params"]
    assert result["final_test"]["metrics"]["f1_score"] >= 90.0


def test_tuning_with_time_split_uses_chronological_inner_folds():
    n = 200
    data = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=n), "x": np.arange(n, dtype=float)})
    data["y"] = data["x"] * 2 + np.random.default_rng(0).normal(size=n)
    result = MLEvaluator(tune=True, tune_iterations=3).evaluate(
        data, target="y", task="regression", methods=["ridge_regression"], time_column="when",
    )
    assert result["status"] == "EVALUATION"
    assert result["final_test"]["tuned"] is True


def test_tuning_is_skipped_with_a_reason_for_group_mode():
    rng = np.random.default_rng(4)
    rows = [{"g": g, "x": rng.normal(), "y": rng.normal()} for g in range(30) for _ in range(6)]
    result = MLEvaluator(tune=True).evaluate(
        pd.DataFrame(rows), target="y", task="regression",
        methods=["ridge_regression"], group_column="g",
    )
    assert result["tuning"]["enabled"] is False
    assert "grup" in result["tuning"]["note"]
    assert result["status"] == "EVALUATION"


def _grid_models(kind):
    return [
        m for m in TUNING_GRIDS
        if ModelRegistry.get_spec(m) and ModelRegistry.is_available(ModelRegistry.get_spec(m))[0]
        and (m.endswith("_classifier") or m == "logistic_regression" or m == "svm_classifier") == (kind == "cls")
    ]


@pytest.mark.parametrize("kind,task,frame", [
    ("cls", "binary_classification", _cancer),
    ("reg", "regression", _diabetes),
])
def test_every_tuning_grid_uses_valid_parameter_names(kind, task, frame):
    data = frame().sample(120, random_state=0).reset_index(drop=True)
    failed = []
    for method_id in _grid_models(kind):
        result = MLEvaluator(tune=True, tune_iterations=2, cv=2).evaluate(
            data, target="target", task=task, methods=[method_id],
        )
        if not result.get("results"):
            failed.append((method_id, (result.get("failed_methods") or [{}])[0].get("error")))
    assert not failed, failed


# ---------- export ----------

def test_export_and_reload_reproduces_predictions(tmp_path):
    data = _cancer()
    path = tmp_path / "model.joblib"
    meta = MLEvaluator().export_model(
        data, target="target", task="binary_classification",
        method_id="logistic_regression", path=str(path),
    )
    pipe, loaded = MLEvaluator.load_exported_model(str(path))
    assert loaded["features"] == meta["features"]
    assert loaded["rows_trained"] == len(data)
    assert "scikit-learn" in loaded["versions"]
    features = data.drop(columns="target")
    preds = pipe.predict(features)
    assert (preds == data["target"]).mean() > 0.9


def test_export_excludes_group_column_from_features(tmp_path):
    rng = np.random.default_rng(5)
    data = pd.DataFrame({"pid": np.repeat(np.arange(20), 5), "x": rng.normal(size=100)})
    data["y"] = data["x"] * 2
    meta = MLEvaluator().export_model(
        data, target="y", task="regression", method_id="linear_regression",
        path=str(tmp_path / "m.joblib"), group_column="pid",
    )
    assert meta["features"] == ["x"]


def test_export_rejects_unsupervised_task(tmp_path):
    with pytest.raises(ValueError):
        MLEvaluator().export_model(_cancer(), "target", "clustering", "kmeans", str(tmp_path / "x"))
