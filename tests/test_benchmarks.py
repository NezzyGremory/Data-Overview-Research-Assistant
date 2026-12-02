"""Benchmarks on public scikit-learn datasets with fixed, documented floors.

Floors sit well below typical scores so the tests catch broken pipelines or
leakage-by-accident, not run-to-run noise. They are not accuracy claims.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

from app.ml.evaluation import MLEvaluator
from app.ml.registry import MODEL_REGISTRY, ModelRegistry


def _frame(loader, rows=None):
    data = loader(as_frame=True).frame.copy()
    data = data.rename(columns={data.columns[-1]: "target"})
    if rows:
        data = data.sample(rows, random_state=0).reset_index(drop=True)
    return data


def _top(result):
    assert result["status"] == "EVALUATION", result.get("message")
    return result["results"][0]


def test_breast_cancer_random_forest_beats_baseline_by_a_wide_margin():
    result = MLEvaluator().evaluate(
        _frame(load_breast_cancer), target="target", task="binary_classification",
        methods=["random_forest_classifier"],
    )
    top = _top(result)
    assert top["metrics"]["f1_score"] >= 92.0
    assert top["beats_baseline"] is True
    assert result["baseline"]["metrics"]["f1_score"] < 60.0
    assert result["final_test"]["status"] == "EVALUATED"
    assert top["extra_metrics"]["roc_auc"] >= 95.0
    lo, hi = top["cv_ci95"]
    assert lo <= top["metrics"]["f1_score"] <= hi


def test_wine_multiclass_floor():
    top = _top(MLEvaluator().evaluate(
        _frame(load_wine), target="target", task="multiclass_classification",
        methods=["logistic_regression"],
    ))
    assert top["metrics"]["f1_score"] >= 90.0


def test_diabetes_regression_beats_mean_predictor():
    result = MLEvaluator().evaluate(
        _frame(load_diabetes), target="target", task="regression",
        methods=["ridge_regression"],
    )
    top = _top(result)
    assert top["metrics"]["r2_score"] >= 0.35
    assert top["metrics"]["rmse"] < result["baseline"]["metrics"]["rmse"]
    assert top["beats_baseline"] is True


def test_iris_kmeans_finds_structure():
    data = _frame(load_iris).drop(columns="target")
    result = MLEvaluator().evaluate(data, task="clustering", methods=["kmeans"])
    assert result["status"] == "EVALUATION"
    assert result["results"], result.get("message")


def test_shuffled_labels_score_near_baseline_so_the_pipeline_does_not_leak():
    """With the signal destroyed, honest validation must not look good."""
    data = _frame(load_breast_cancer)
    rng = np.random.default_rng(0)
    data["target"] = rng.permutation(data["target"].to_numpy())
    result = MLEvaluator().evaluate(
        data, target="target", task="binary_classification",
        methods=["random_forest_classifier"],
    )
    top = _top(result)
    assert top["metrics"]["accuracy"] < 70.0
    assert top["beats_baseline"] is False or top["metrics"]["f1_score"] < 70.0


def test_shuffled_regression_target_gives_non_positive_r2():
    data = _frame(load_diabetes)
    data["target"] = np.random.default_rng(1).permutation(data["target"].to_numpy())
    top = _top(MLEvaluator().evaluate(
        data, target="target", task="regression", methods=["random_forest_regressor"],
    ))
    assert top["metrics"]["r2_score"] < 0.1


def _registered(task):
    return [
        next(k for k, v in MODEL_REGISTRY.items() if v is spec)
        for spec in ModelRegistry.get_models_for_task(task, available_only=True)
        if not next(k for k, v in MODEL_REGISTRY.items() if v is spec).startswith(("pytorch_", "tensorflow_"))
    ]


@pytest.mark.parametrize("task,loader,rows", [
    ("binary_classification", load_breast_cancer, 150),
    ("multiclass_classification", load_wine, 150),
    ("regression", load_diabetes, 150),
])
def test_every_available_registered_model_trains_or_reports_why(task, loader, rows):
    """No registered model may silently disappear or crash the evaluator."""
    data = _frame(loader, rows)
    failures = []
    for method_id in _registered(task):
        result = MLEvaluator(cv=3).evaluate(data, target="target", task=task, methods=[method_id])
        if not result.get("results"):
            failures.append((method_id, (result.get("failed_methods") or [{}])[0].get("error")))
    assert not failures, failures


@pytest.mark.parametrize("task", ["clustering", "anomaly_detection"])
def test_every_available_unsupervised_model_runs(task):
    data = _frame(load_wine, 150).drop(columns="target")
    failures = []
    for method_id in _registered(task):
        result = MLEvaluator().evaluate(data, task=task, methods=[method_id])
        if not result.get("results"):
            failures.append((method_id, result.get("message")))
    assert not failures, failures
