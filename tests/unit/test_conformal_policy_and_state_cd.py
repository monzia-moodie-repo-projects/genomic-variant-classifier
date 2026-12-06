"""Set cd, owner ruling 0f7f6db1 (2026-12-06): the APS tie policies as separately identified instruments, the RAPS rank
semantics that go with them, the shared calibration-score and randomization boundaries, transactional fitted state, and
the completed repair of RISK-DENOMINATOR-UNBOUND-1 (immutable risk evidence). Each test is an inverted form of a
behaviour measured on main 42b30a91 by the owner's witness module (witness_repository_2.py, executed in the sandbox:
all seven assertions reproduced on main). Author: Monzia Moodie."""
from __future__ import annotations

import copy
import pickle
from fractions import Fraction

import numpy as np
import pytest

from genomic_variant_classifier.conformal import ordinal
from genomic_variant_classifier.conformal import risk_control as R
from genomic_variant_classifier.conformal import scores as sc
from genomic_variant_classifier.conformal.mondrian import MondrianConformalClassifier
from genomic_variant_classifier.conformal.ordinal import OrdinalConformalClassifier
from genomic_variant_classifier.conformal.split import SplitConformalClassifier, conformal_quantile


def _probs(n, K, seed):
    rng = np.random.default_rng(seed)
    P = np.exp(rng.normal(size=(n, K)))
    return P / P.sum(1, keepdims=True)


def _oracle_cdf(p, t, policy):
    """P(S <= t) for the TRUE class's APS score when Y ~ p and U ~ Uniform(0, 1), computed exactly from the scores at
    u = 0 and u = 1 (the score is affine in u)."""
    P = np.array([p], dtype=float)
    lo = sc.aps_scores_all(P, u=np.zeros(1), tie_policy=policy)[0]
    hi = sc.aps_scores_all(P, u=np.ones(1), tie_policy=policy)[0]
    out = 0.0
    for py, a, b in zip(p, lo, hi):
        out += py * (float(t >= a) if b == a else min(1.0, max(0.0, (t - a) / (b - a))))
    return out


# ---------------------------------------------------------------------------------------------- APS tie policies
def test_four_equal_classes_score_as_the_ruling_computes_under_every_policy():
    P = np.full((1, 4), 0.25)
    u = np.array([0.5])
    assert sc.aps_scores_all(P, u=u, tie_policy="stable-v1").tolist() == [[0.125, 0.375, 0.625, 0.875]]
    assert sc.aps_scores_all(P, u=u, tie_policy="strict-v1").tolist() == [[0.125] * 4]
    assert sc.aps_scores_all(P, u=u, tie_policy="block-v1").tolist() == [[0.5] * 4]


def test_block_aps_uses_the_mass_strictly_above_and_the_whole_blocks_mass():
    P = np.array([[0.1, 0.4, 0.1, 0.4], [0.7, 0.1, 0.1, 0.1]])
    s = sc.aps_scores_all(P, u=np.array([0.5, 0.5]), tie_policy="block-v1")
    assert np.allclose(s, [[0.9, 0.4, 0.9, 0.4], [0.35, 0.85, 0.85, 0.85]])


@pytest.mark.parametrize("p", [(0.25, 0.25, 0.25, 0.25), (0.7, 0.1, 0.1, 0.1), (0.1, 0.4, 0.1, 0.4),
                               (0.5, 0.25, 0.25), (0.2, 0.2, 0.2, 0.2, 0.1, 0.1)])
def test_ordered_and_block_aps_are_oracle_pivotal_and_strict_mass_is_not_in_general(p):
    grid = np.linspace(0.0, 1.0, 41)
    for policy in ("stable-v1", "block-v1"):
        assert np.allclose([_oracle_cdf(p, t, policy) for t in grid], grid, atol=1e-12)
    if p == (0.7, 0.1, 0.1, 0.1):
        assert not np.allclose([_oracle_cdf(p, t, "strict-v1") for t in grid], grid, atol=1e-6)


def test_the_strict_mass_counterexample_of_ruling_0f7f6db1_section_12_1():
    q = 11 / 15                                 # the strict-mass population threshold for 90 percent marginal coverage
    a, b = _oracle_cdf((0.25,) * 4, q, "strict-v1"), _oracle_cdf((0.7, 0.1, 0.1, 0.1), q, "strict-v1")
    assert a == 1.0 and abs(b - 0.8) < 1e-12 and abs((a + b) / 2 - 0.9) < 1e-12
    for policy in ("stable-v1", "block-v1"):     # at the same marginal level the pivotal policies cover both at 0.9
        assert abs(_oracle_cdf((0.25,) * 4, 0.9, policy) - 0.9) < 1e-12
        assert abs(_oracle_cdf((0.7, 0.1, 0.1, 0.1), 0.9, policy) - 0.9) < 1e-12


def test_raps_rank_follows_the_tie_policy():
    P = np.array([[0.4, 0.2, 0.2, 0.2]])
    assert sc._aps_ranks(P, "stable-v1").tolist() == [[1, 2, 3, 4]]      # ordered h + j
    assert sc._aps_ranks(P, "strict-v1").tolist() == [[1, 2, 2, 2]]      # competition h + 1
    assert sc._aps_ranks(P, "block-v1").tolist() == [[1, 4, 4, 4]]       # end of block h + m
    s = sc.raps_scores_all(P, randomize=False, k_reg=1, lam=0.1, tie_policy="block-v1")
    assert np.allclose(s[0, 1:], s[0, 1]) and s[0, 1] > s[0, 0]


@pytest.mark.parametrize("k_reg, lam", [(0, -1.0), (1, float("nan")), (1, float("inf")), (True, 0.1), (-1, 0.1),
                                        (1.5, 0.1), (1, True), (1, "0.1")])
def test_raps_refuses_a_penalty_that_could_reverse_the_probability_order(k_reg, lam):
    P = np.array([[0.75, 0.25]])
    with pytest.raises(ValueError):
        sc.raps_scores_all(P, randomize=False, k_reg=k_reg, lam=lam)
    with pytest.raises(ValueError):
        sc.raps_scores_true(P, np.array([0]), randomize=False, k_reg=k_reg, lam=lam)
    with pytest.raises(ValueError):
        SplitConformalClassifier(score="raps", k_reg=k_reg, lam=lam)
    with pytest.raises(ValueError):
        MondrianConformalClassifier(score="raps", k_reg=k_reg, lam=lam)


def test_owner_witness_negative_lambda_no_longer_reorders():
    with pytest.raises(ValueError, match="non-negative"):
        sc.raps_scores_all(np.array([[0.75, 0.25]]), randomize=False, k_reg=0, lam=-1.0)
    s = sc.raps_scores_all(np.array([[0.75, 0.25]]), randomize=False, k_reg=0, lam=0.0)
    assert s[0, 0] < s[0, 1]


# -------------------------------------------------------------------------------------- calibration-score boundary
@pytest.mark.parametrize("scores", [[0.2, np.nan], [0.2, np.inf], [-np.inf, 0.3], [[0.1, 0.2]], ["0.1", "0.2"],
                                    [True, False]])
def test_conformal_quantile_refuses_scores_that_are_not_one_finite_real_vector(scores):
    with pytest.raises(ValueError):
        conformal_quantile(np.array(scores), 0.5)


def test_owner_witness_nan_threshold_is_refused_and_finite_scores_still_work():
    with pytest.raises(ValueError, match="not finite"):
        conformal_quantile(np.array([0.2, np.nan]), 0.5)
    assert conformal_quantile(np.array([0.2, 0.4]), 0.5) == 0.4


def test_owner_witness_true_label_randomization_cannot_broadcast():
    P = np.array([[0.75, 0.25], [0.25, 0.75]])
    with pytest.raises(ValueError, match="one value per row"):
        sc.aps_scores_true(P, np.array([0, 1]), u=np.zeros((2, 1)))
    with pytest.raises(ValueError, match="lie in"):
        sc.aps_scores_all(P, u=np.array([-1.0, -1.0]))


# ------------------------------------------------------------------------------------------ transactional state
def test_a_failed_split_refit_leaves_an_explicitly_unfitted_object():
    P = np.tile(np.array([[0.75, 0.25], [0.25, 0.75]]), (5, 1))
    m = SplitConformalClassifier(alpha=0.1, score="lac").fit(P, np.tile([0, 1], 5))
    assert m.q_hat_ is not None and m.K_ == 2
    with pytest.raises(ValueError):
        m.fit(np.empty((0, 3)), np.empty((0,), dtype=np.int64))
    assert (m.q_hat_, m.K_, m.rank_, m.n_cal_) == (None, None, None, None)
    with pytest.raises(RuntimeError, match="fit"):
        m.predict_set(np.array([[0.3, 0.3, 0.4]]))


def test_a_failed_mondrian_refit_leaves_an_explicitly_unfitted_object_and_a_refit_clears_the_unseen_tally():
    P = np.tile(np.array([[0.75, 0.25], [0.25, 0.75]]), (30, 1))
    y = np.tile([0, 1], 30)
    strata = np.array(["a", "b"] * 30, dtype=object)
    m = MondrianConformalClassifier(score="lac", group_mode="stratum", min_group=5).fit(P, y, strata)
    m.predict_set(P[:2], np.array(["new", "new"], dtype=object))
    assert m.unseen_at_predict_ == {("s", "new"): 2}
    m.fit(P, y, strata)
    assert m.unseen_at_predict_ == {}
    with pytest.raises(ValueError):
        m.fit(P, y, None)                       # stratum mode without strata
    assert m.K_ is None and m.q_pooled_ is None and m.q_by_group_ == {} and m.threshold_provenance_ == {}
    with pytest.raises(RuntimeError, match="fit"):
        m.predict_set(P[:2], np.array(["a", "a"], dtype=object))


def test_an_ordinal_refit_decides_degenerate_labels_afresh_and_a_failed_refit_is_unfitted():
    P = _probs(200, 5, 11)
    m = OrdinalConformalClassifier(allow_degenerate_labels=True)
    m.fit(P, np.array([0, 4] * 100))
    assert m.degenerate_labels_ is True
    m.fit(P, np.arange(200) % 5)
    assert m.degenerate_labels_ is False and m.q_hat_ is not None
    with pytest.raises(ValueError):
        m.fit(P[:, :4] / P[:, :4].sum(1, keepdims=True), np.array([0.5] * 200))
    assert (m.q_hat_, m.K_, m.n_cal_, m.rank_, m.classes_seen_) == (None, None, None, None, None)


# --------------------------------------------------------------------------------------------- ordinal boundary
@pytest.mark.parametrize("bad", [np.array([[True, False, False]]), np.array([["0.2", "0.3", "0.5"]]),
                                 np.array([[0.2, 0.3, 0.5]], dtype=object)])
def test_ordinal_probabilities_are_qualified_before_any_conversion(bad):
    with pytest.raises(ValueError, match="real numbers"):
        ordinal.ordinal_scores_all(bad)


def test_ordinal_randomization_and_report_labels_use_the_shared_validators():
    P = _probs(4, 3, 12)
    with pytest.raises(ValueError, match="one value per row"):
        ordinal.ordinal_scores_all(P, u=np.full((4, 1), 0.5), randomize=True)
    with pytest.raises(ValueError):
        ordinal.ordinal_scores_all(P, u=np.full(4, np.nan), randomize=True)
    sets = np.ones((4, 3), dtype=bool)
    with pytest.raises(ValueError, match="fractional"):
        ordinal.distance_to_set(sets, np.array([0.7, 1, 2, 0]))
    with pytest.raises(ValueError, match="fractional"):
        ordinal.ordinal_report(sets, np.array([0.7, 1, 2, 0]), 0.1)
    off = np.array([[0.2, 0.3, 0.5 + 5e-7]])                    # inside the old 1e-6, outside the shared 1e-7
    with pytest.raises(ValueError, match="sum to 1"):
        ordinal.ordinal_scores_all(off)


# ------------------------------------------------------------------- RISK-DENOMINATOR-UNBOUND-1, repair completed
def test_risk_evidence_cannot_be_changed_after_validation():
    events = R.BinaryEvents(0, 1, eligible=("a",))
    for name, value in (("trials", 1000), ("events", 0), ("eligible", ("a", "b"))):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(events, name, value)
    with pytest.raises(AttributeError):
        del events.trials
    losses = R.BoundedLosses(0.0, 1)
    with pytest.raises(AttributeError, match="immutable"):
        losses.units = 10 ** 6
    assert R.control_risk([0.5], [events], 0.1, 0.05, unit="variant", bound="clopper_pearson")["index_hat"] is None
    assert R.control_risk([0.5], [losses], 0.1, 0.05, unit="family")["index_hat"] is None


def test_risk_evidence_copies_and_pickles_through_the_validating_constructor():
    events = R.BinaryEvents(2, 3, eligible=("a", "b", "c"))
    losses = R.BoundedLosses(0.25, 4)
    for obj in (events, losses):
        assert copy.copy(obj) == obj if isinstance(obj, R.BinaryEvents) else copy.copy(obj).units == 4
        assert pickle.loads(pickle.dumps(obj)).__reduce__() == obj.__reduce__()
    assert copy.deepcopy(events) == events
    assert Fraction(1, 3) != events.risk        # a float risk, unchanged semantics (2 / 3)
    assert events.risk == 2 / 3
