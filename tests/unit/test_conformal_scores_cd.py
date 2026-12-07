"""The set-cd repair of the shared conformal score boundary: the probability simplex (CONFORMAL-PROBABILITY-SIMPLEX-1),
the APS randomization domain, and the declared APS tie policies (CONFORMAL-APS-TIE-ORDER-1; owner rulings of 2026-12-06,
choice (c) and ruling 0f7f6db1: 'stable-v1' the conventional ordered baseline and default, 'strict-v1' a separately
identified comparator, 'block-v1' a qualification candidate, 'legacy' kept for historical scores).

Measured on main 42b30a91: scores._validate accepted [0.8, 0.8]; four tied classes received exclusive masses
0, 0.25, 0.5 and 0.75 in np.argsort's default order (not stable: 2,000 of 2,000 rows of 40 tied classes differed from
the stable order) while the docstring promised the mass of classes STRICTLY above. Author: Monzia Moodie."""
from __future__ import annotations

import numpy as np
import pytest

from genomic_variant_classifier.conformal import scores as sc
from genomic_variant_classifier.conformal.mondrian import MondrianConformalClassifier
from genomic_variant_classifier.conformal.ordinal import OrdinalConformalClassifier, ordinal_scores_true
from genomic_variant_classifier.conformal.split import SplitConformalClassifier
from genomic_variant_classifier.prediction_contract import _ROW_SUM_ATOL


def _probs(n, K, seed):
    rng = np.random.default_rng(seed)
    P = np.exp(rng.normal(size=(n, K)))
    return P / P.sum(1, keepdims=True)


# CONFORMAL-PROBABILITY-SIMPLEX-1 ------------------------------------------------------------------------------------
def test_a_row_that_does_not_sum_to_one_is_refused_everywhere():
    bad = np.array([[0.8, 0.8], [0.5, 0.5]])
    with pytest.raises(ValueError, match="sum to one"):
        sc._validate(bad)
    for fn in (sc.lac_scores_all, sc.aps_scores_all, sc.raps_scores_all):
        with pytest.raises(ValueError):
            fn(bad)
    for model in (SplitConformalClassifier(score="lac"), MondrianConformalClassifier(score="lac")):
        with pytest.raises(ValueError):
            model.fit(bad, np.array([0, 1]))
    ok = np.array([[0.3, 0.7 + 0.5 * _ROW_SUM_ATOL]])
    assert sc.ROW_SUM_ATOL == _ROW_SUM_ATOL and sc._validate(ok).shape == (1, 2)   # one tolerance authority
    with pytest.raises(ValueError):
        sc._validate(np.array([[0.3, 0.7 + 2 * _ROW_SUM_ATOL]]))


def test_a_supplied_randomization_must_be_one_value_in_the_unit_interval_per_row():
    P = _probs(4, 3, 1)
    for u in (np.full(3, 0.5), np.full(4, np.nan), np.array([0.1, 0.2, 1.5, 0.3]), np.full((4, 1), 0.5),
              np.array(["0.5"] * 4)):
        with pytest.raises(ValueError):
            sc.aps_scores_all(P, u=u)
        with pytest.raises(ValueError):
            sc.aps_scores_true(P, np.zeros(4, dtype=int), u=u)
    assert sc.aps_scores_all(P, u=np.array([0.0, 1.0, 0.5, 0.25])).shape == (4, 3)


def test_a_fractional_ordinal_label_is_refused_not_truncated():
    P = _probs(6, 5, 2)
    with pytest.raises(ValueError, match="fractional"):
        ordinal_scores_true(P, np.array([0.7, 1, 2, 3, 4, 0]))
    with pytest.raises(ValueError, match="fractional"):
        OrdinalConformalClassifier().fit(P, np.array([0.7, 1, 2, 3, 4, 0]))


# CONFORMAL-APS-TIE-ORDER-1 ------------------------------------------------------------------------------------------
def test_four_tied_classes_under_each_policy():
    P = np.full((1, 4), 0.25)
    assert sc._aps_exclusive_mass(P, "strict-v1").tolist() == [[0.0, 0.0, 0.0, 0.0]]
    assert sc._aps_exclusive_mass(P, "stable-v1").tolist() == [[0.0, 0.25, 0.5, 0.75]]   # declared class order
    legacy_order = np.argsort(-P, axis=1)[0]
    expected = np.empty(4)
    expected[legacy_order] = [0.0, 0.25, 0.5, 0.75]
    assert sc._aps_exclusive_mass(P, "legacy")[0].tolist() == expected.tolist()          # the historical order
    assert sc._aps_ranks(P, "strict-v1").tolist() == [[1, 1, 1, 1]]
    assert sc._aps_ranks(P, "stable-v1").tolist() == [[1, 2, 3, 4]]


def test_a_partial_tie_shares_the_mass_strictly_above():
    P = np.array([[0.4, 0.2, 0.2, 0.2]])
    assert np.allclose(sc._aps_exclusive_mass(P, "strict-v1"), [[0.0, 0.4, 0.4, 0.4]])
    assert np.allclose(sc._aps_exclusive_mass(P, "stable-v1"), [[0.0, 0.4, 0.6, 0.8]])
    assert sc._aps_ranks(P, "strict-v1").tolist() == [[1, 2, 2, 2]]


def test_without_ties_the_three_policies_are_bit_identical():
    P = _probs(2000, 7, 3)
    u = np.random.default_rng(4).uniform(size=2000)
    y = np.random.default_rng(5).integers(0, 7, 2000)
    outs = [(sc.aps_scores_all(P, u=u, tie_policy=t), sc.raps_scores_true(P, y, u=u, lam=0.1, tie_policy=t))
            for t in sc.TIE_POLICIES]
    for a, b in outs[1:]:
        assert np.array_equal(a, outs[0][0]) and np.array_equal(b, outs[0][1])


def test_stable_ordered_aps_is_the_default_and_the_symmetric_policies_keep_a_full_tie_together():
    assert sc.DEFAULT_TIE_POLICY == "stable-v1" and not hasattr(sc, "SUCCESSOR_TIE_POLICY")
    m = SplitConformalClassifier(score="aps", randomize=False)
    assert m.tie_policy == "stable-v1" and MondrianConformalClassifier().tie_policy == "stable-v1"
    rng = np.random.default_rng(6)
    Pc = _probs(500, 4, 7)
    y = rng.integers(0, 4, 500)
    for policy in ("strict-v1", "block-v1"):
        sets = SplitConformalClassifier(score="aps", randomize=False, tie_policy=policy).fit(Pc, y).predict_set(
            np.full((3, 4), 0.25))
        assert all(row.all() or not row.any() for row in sets)
    with pytest.raises(ValueError, match="tie_policy"):
        SplitConformalClassifier(tie_policy="auto")
    with pytest.raises(ValueError):
        sc.aps_scores_all(Pc, tie_policy="stable")
