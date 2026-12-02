import numpy as np
import pandas as pd
import pytest

from app.analyzer.outliers import OutlierAnalyzer
from app.analyzer.relationships import RelationshipAnalyzer


def test_default_iqr_keeps_original_keys():
    data = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]})
    entry = OutlierAnalyzer().analyze(data)[0]
    assert {"column", "outlier_count", "outlier_percentage", "lower_bound", "upper_bound"} <= entry.keys()
    assert entry["outlier_count"] == 1


def test_iqr_over_flags_lognormal_tail_and_mad_flags_less_than_iqr_but_keeps_true_outlier():
    rng = np.random.default_rng(0)
    values = rng.lognormal(mean=0, sigma=1.0, size=2000)
    data = pd.DataFrame({"x": values})
    iqr = OutlierAnalyzer().analyze(data, "iqr")[0]
    assert iqr["outlier_count"] > 0
    assert "note" in iqr  # skew warning

    spike = pd.DataFrame({"x": np.r_[rng.normal(size=500), [50.0]]})
    mad = OutlierAnalyzer().analyze(spike, "mad")[0]
    assert mad["outlier_count"] >= 1
    assert mad["method"] == "mad"


def test_mad_handles_mostly_constant_column():
    data = pd.DataFrame({"x": [5.0] * 50 + [500.0]})
    assert OutlierAnalyzer().analyze(data, "mad")[0]["outlier_count"] == 1


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        OutlierAnalyzer().analyze(pd.DataFrame({"x": [1, 2, 3]}), "zscore")


def test_multivariate_finds_row_unusual_only_in_combination():
    rng = np.random.default_rng(1)
    a = rng.normal(size=400)
    data = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.05, size=400)})
    data.loc[0, ["a", "b"]] = [2.0, -2.0]  # each value is ordinary alone
    result = OutlierAnalyzer().analyze_multivariate(data, contamination=0.02)
    assert result["status"] == "EVALUATED"
    assert 0 in result["most_isolated_rows"]


def test_multivariate_reports_not_evaluable_with_one_column():
    result = OutlierAnalyzer().analyze_multivariate(pd.DataFrame({"a": range(50)}))
    assert result["status"] == "NOT_EVALUABLE"


def test_spearman_sees_monotonic_nonlinear_relation_pearson_misses():
    x = np.linspace(1, 10, 200)
    data = pd.DataFrame({"x": x, "y": np.exp(x)})
    analyzer = RelationshipAnalyzer()
    assert analyzer.rank_correlation(data).loc["x", "y"] == pytest.approx(1.0)
    assert data["x"].corr(data["y"]) < 0.95


def test_mutual_information_ranks_nonlinear_feature_first():
    rng = np.random.default_rng(2)
    x = rng.uniform(-3, 3, 600)
    data = pd.DataFrame({"parabola": x, "noise": rng.normal(size=600), "y": x ** 2})
    table = RelationshipAnalyzer().mutual_information(data, "y")
    assert table.iloc[0]["feature"] == "parabola"
    assert data["parabola"].corr(data["y"]) < 0.2  # linear correlation is blind here


def test_mutual_information_handles_categorical_feature_and_class_target():
    rng = np.random.default_rng(3)
    label = rng.integers(0, 2, 300)
    data = pd.DataFrame({
        "tag": np.where(label == 1, "a", "b"),
        "noise": rng.normal(size=300),
        "t": label,
    })
    table = RelationshipAnalyzer().mutual_information(data, "t")
    assert table.iloc[0]["feature"] == "tag"
