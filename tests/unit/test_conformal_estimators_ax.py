"""The set-ax repair of the conformal estimator boundary -- scores, split and Mondrian (owner rulings 410b9765 and 3bebb5f6,
2026-11-30). Each test inverts a registered defect's witness, removed with its registration by this repair; the ruling's own
reproducer is included. Author: Monzia Moodie."""
from __future__ import annotations

import numpy as np
import pytest

from genomic_variant_classifier.conformal import scores as sc
from genomic_variant_classifier.conformal.mondrian import MondrianConformalClassifier
from genomic_variant_classifier.conformal.split import SplitConformalClassifier, conformal_quantile, conformal_rank


def _rare(m, **kw):
    P = np.tile([0.99, 0.01], (1000 + m, 1))
    y = np.r_[np.zeros(1000, int), np.ones(m, int)]
    return MondrianConformalClassifier(score="lac", group_mode="class", randomize=False, **kw).fit(P, y)


# MONDRIAN-FALLBACK-PROVENANCE-1 -------------------------------------------------------------------------------------
@pytest.mark.parametrize("m, source, state", [(0, "pooled_fallback", "finite"), (1, "pooled_fallback", "finite"),
                                              (49, "pooled_fallback", "finite"), (50, "within_group", "finite")])
def test_every_class_of_the_axis_carries_its_threshold_source(m, source, state):
    mc = _rare(m)
    prov = mc.threshold_provenance_[("c", 1)]
    assert (prov["support"], prov["threshold_source"], prov["state"], prov["class_absent"]) == (m, source, state, m == 0)
    # the rank is the order statistic the threshold actually took, in the set it was taken in
    assert (prov["rank"], prov["rank_of"]) == ((conformal_rank(1000 + m, 0.1), "pooled") if m < 50
                                               else (conformal_rank(m, 0.1), "group"))
    assert (("c", 1), m) in mc.fallback_groups_ if m < 50 else not mc.fallback_groups_
    assert set(mc.threshold_provenance_) == {("c", 0), ("c", 1)}                  # absent classes included
    expected = [0] if m < 50 else [0, 1]
    assert np.flatnonzero(mc.predict_set(np.array([[0.99, 0.01]]))[0]).tolist() == expected


def test_the_classwise_rule_uses_the_finite_rank_below_the_operational_floor_and_includes_an_absent_class():
    mc = _rare(49, small_group_rule="classwise")
    prov = mc.threshold_provenance_[("c", 1)]
    assert (prov["threshold_source"], prov["state"], prov["rank"], prov["rank_of"]) == ("within_group", "finite", 45, "group")
    assert mc.predict_set(np.array([[0.99, 0.01]]))[0].tolist() == [True, True]
    absent = _rare(0, small_group_rule="classwise").threshold_provenance_[("c", 1)]
    assert (absent["state"], absent["threshold"], absent["class_absent"], absent["rank"], absent["rank_of"]) == (
        "always_include", None, True, None, None)


def test_the_finite_classwise_rank_exists_below_the_operational_floor():
    scores = np.arange(49, dtype=float) / 100
    assert conformal_rank(49, 0.10) == 45 and conformal_quantile(scores, alpha=0.10) == scores[44]


def test_a_small_group_rule_must_be_declared_from_the_known_rules():
    for bad in ({"small_group_rule": "auto"}, {"min_group": 0}, {"min_group": True}):
        with pytest.raises(ValueError):
            MondrianConformalClassifier(**bad)


# MONDRIAN-STRATA-TRUNCATION-1 ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("group_mode", ["stratum", "class_stratum"])
def test_strata_must_account_for_every_calibration_observation(group_mode):
    probabilities = np.tile([0.99, 0.01], (100, 1))
    labels = np.zeros(100, dtype=int)
    model = MondrianConformalClassifier(score="lac", group_mode=group_mode)
    with pytest.raises(ValueError):
        model.fit(probabilities, labels, strata_cal=["only_one_assignment"])
    with pytest.raises(ValueError):
        model.fit(probabilities, labels, strata_cal=[None] * 100)
    model.fit(probabilities, labels, strata_cal=["a"] * 50 + ["b"] * 50)
    assert sum(model.group_counts_.values()) == 100
    with pytest.raises(ValueError):
        model.predict_set(probabilities[:3], strata_test=["a"])


def test_an_unseen_stratum_at_prediction_follows_the_declared_rule_and_is_counted():
    P, y = np.tile([0.99, 0.01], (100, 1)), np.zeros(100, dtype=int)
    for rule, expect in (("pooled_fallback", [True, False]), ("classwise", [True, True])):
        m = MondrianConformalClassifier(score="lac", group_mode="stratum", randomize=False, small_group_rule=rule)
        m.fit(P, y, strata_cal=["a"] * 100)
        assert m.predict_set(np.array([[0.99, 0.01]]), strata_test=["never seen"])[0].tolist() == expect
        assert m.unseen_at_predict_ == {("s", "never seen"): 1}


# CONFORMAL-CLASS-UNIVERSE-1 -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("factory", [SplitConformalClassifier, MondrianConformalClassifier])
def test_fit_and_predict_preserve_the_class_universe(factory):
    probabilities = np.tile([0.9, 0.1], (100, 1))
    model = factory(score="lac")
    with pytest.raises(ValueError):
        model.fit(probabilities, np.full(100, -1, dtype=int))
    with pytest.raises(ValueError):
        model.fit(probabilities, np.full(100, 2, dtype=int))
    with pytest.raises(ValueError):
        model.fit(probabilities, np.full(100, 0.5))
    model.fit(probabilities, np.zeros(100, dtype=int))
    with pytest.raises(ValueError):
        model.predict_set(np.array([[0.3, 0.3, 0.4]]))


def test_integral_float_labels_remain_a_documented_representation():
    m = SplitConformalClassifier(score="lac").fit(np.tile([0.9, 0.1], (100, 1)), np.zeros(100))
    assert m.K_ == 2


# CONFORMAL-PROBABILITY-NAN-1 ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_probability_is_refused_at_every_score(bad):
    P = np.array([[bad, 0.5], [0.4, 0.6]])
    with pytest.raises(ValueError, match="finite"):
        sc._validate(P)
    for fn in (sc.lac_scores_all, sc.aps_scores_all, sc.raps_scores_all):
        with pytest.raises(ValueError):
            fn(P)
    with pytest.raises(ValueError):
        SplitConformalClassifier(score="lac").fit(P, np.array([0, 1]))


def test_a_non_numeric_matrix_is_refused():
    with pytest.raises(ValueError, match="real numbers"):
        sc._validate(np.array([["0.5", "0.5"]]))
