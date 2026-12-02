import pytest

from app.analyzer.multiple_testing import adjust_p_values, annotate_results

P = [0.01, 0.04, 0.03, 0.005]


def test_bonferroni_matches_reference():
    assert adjust_p_values(P, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.02])


def test_holm_matches_statsmodels_reference():
    # statsmodels.multipletests(P, method="holm")
    assert adjust_p_values(P, "holm") == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_benjamini_hochberg_matches_statsmodels_reference():
    # statsmodels.multipletests(P, method="fdr_bh")
    assert adjust_p_values(P, "bh") == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_none_values_are_skipped_and_preserved():
    assert adjust_p_values([0.01, None, 0.02], "bonferroni") == pytest.approx([0.02, None, 0.04])


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        adjust_p_values([0.1], "nope")


def test_annotate_flips_decision_after_correction():
    results = [{"p_value": 0.04}, {"p_value": 0.03}, {"p_value": 0.20}, {"p_value": None}]
    out = annotate_results(results, "holm")
    assert out[0]["p_adjusted"] == pytest.approx(0.09)
    assert out[0]["adjusted_decision"] == "GAGAL_MENOLAK_H0"
    assert out[0]["family_size"] == 3
    assert "p_adjusted" not in out[3]
    assert "p_adjusted" not in results[0]  # input untouched


def test_single_test_gets_no_adjustment():
    assert "p_adjusted" not in annotate_results([{"p_value": 0.01}])[0]
