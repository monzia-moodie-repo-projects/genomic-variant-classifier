"""The set-cd repair of grouped conformal (GROUPED-CONFORMAL-BOUNDARY-1; owner rulings 8c4fbb16 section 8 and b90a0592
sections 18 and 19): assignment regions with exact coordinate projections, empty-region and universal-region semantics, the
exact binary count image, one score realization for regions and coverage, and the input boundary.

Every projection and count image is checked against exhaustive enumeration of the K ** m assignments. Measured on main
42b30a91 the old module cast labels with np.asarray(y, dtype=int), grouped with pandas groupby (which drops a missing
group identity), drew different random streams for the sets (seed + 1) and the coverage (seed + 2), and returned a
common-class set. Author: Monzia Moodie."""
from __future__ import annotations

import inspect
import itertools
from fractions import Fraction

import numpy as np
import pytest

from genomic_variant_classifier.conformal import grouped as G


def _region(scores, threshold, rule, q=0.9):
    level = None if rule in ("max", "mean") else G._level(q)
    return G.GroupRegion("g", tuple(range(len(scores))), np.asarray(scores, dtype=float), threshold, rule,
                         *(level or (None, None)))


def _enumerate(region):
    m, K = region.scores.shape
    return [y for y in itertools.product(range(K), repeat=m) if region.contains(list(y))]


def test_the_mean_region_does_not_factorize_and_its_count_image_is_exact():
    r = _region([[0.0, 1.0], [0.0, 1.0]], Fraction(1, 2), "mean")
    assert r.contains([0, 1]) and r.contains([1, 0]) and not r.contains([1, 1])
    assert r.projection().all() and r.count_set() == (0, 1)
    with pytest.raises(ValueError, match="factorize"):
        r.member_sets()


@pytest.mark.parametrize("rule", G.EXACT_RULES)
def test_projection_and_count_image_equal_exhaustive_enumeration(rule):
    rng = np.random.default_rng({"max": 1, "mean": 2, "inverse_cdf": 3}[rule])
    checked = empty = 0
    for _ in range(300):
        m, K = int(rng.integers(1, 6)), int(rng.choice([2, 2, 3]))
        scores = rng.integers(0, 5, size=(m, K)) / 4.0                 # ties and exact boundary cases on purpose
        threshold = rng.integers(0, 5) / 4.0
        if rule == "mean":
            threshold = Fraction(int(rng.integers(0, 9)), 8)
        r = _region(scores, threshold, rule, q=float(rng.choice([0.25, 0.5, 0.9, 1.0])))
        members = _enumerate(r)
        assert r.is_empty == (not members)
        expected = np.zeros((m, K), dtype=bool)
        for y in members:
            expected[np.arange(m), y] = True
        assert np.array_equal(r.projection(), expected)
        if K == 2:
            assert r.count_set() == tuple(sorted({sum(y) for y in members}))
        checked += 1
        empty += not members
    assert checked == 300 and empty > 0                                   # empty regions were exercised


def test_an_empty_max_region_projects_to_nothing_although_some_member_scores_pass():
    r = _region([[0.1, 0.9], [0.95, 0.99]], 0.5, "max")                  # member 2 cannot conform
    assert r.is_empty and not r.projection().any() and r.count_set() == ()
    assert (r.scores <= 0.5).any()                                        # the old per-member display was nonempty


def test_the_historical_quantile_rule_is_evaluated_but_never_projected():
    r = _region([[0.1, 0.9], [0.2, 0.8]], 0.5, "quantile")
    assert r.contains([0, 0]) is True
    for call in (r.projection, r.count_set):
        with pytest.raises(ValueError, match="historical 'quantile'"):
            call()


def _data(n_groups, per_group, seed, first=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n_groups * per_group)
    P = np.column_stack([1 - p, p])
    y = (rng.uniform(size=p.size) < p).astype(int)
    return P, y, np.repeat([f"g{first + i}" for i in range(n_groups)], per_group)


def test_a_rank_above_the_number_of_groups_is_an_explicit_universal_region():
    P, y, g = _data(5, 3, 1)
    m = G.GroupedConformalClassifier(alpha=0.1, score="lac").fit(P, y, g)
    assert m.rank_ == 6 and m.state_ == "universal" and m.q_hat_ == np.inf and m.record()["threshold"] is None
    Pt, _, gt = _data(2, 3, 2, first=100)
    for r in m.predict_region(Pt, gt).values():
        assert r.state == "universal" and r.projection().all() and r.count_set() == (0, 1, 2, 3)


def test_regions_and_coverage_come_from_one_realization():
    P, y, g = _data(200, 4, 3)
    Pt, yt, gt = _data(100, 4, 4, first=1000)
    m = G.GroupedConformalClassifier(alpha=0.1, score="aps", group_agg="max", seed=11).fit(P, y, g)
    regions = m.predict_region(Pt, gt)
    covered = [r.contains(yt[list(r.rows)]) for r in regions.values()]
    assert m.group_coverage(Pt, yt, gt) == float(np.mean(covered))
    true = m.group_true_score(Pt, yt, gt)
    assert [bool(v <= m.threshold_) for v in true.values] == covered
    assert "seed + 2" not in inspect.getsource(G)


def test_the_input_boundary():
    P, y, g = _data(20, 3, 5)
    with pytest.raises(ValueError):
        G.GroupedConformalClassifier().fit(P, np.where(y == 1, 0.7, 0.0), g)          # a fractional label
    for bad in (None, float("nan"), " "):
        g2 = g.astype(object)
        g2[4] = bad
        with pytest.raises(ValueError, match="group identity"):
            G.GroupedConformalClassifier().fit(P, y, g2)
    with pytest.raises(ValueError, match="sum to one"):
        G.GroupedConformalClassifier().fit(P * 0.9, y, g)
    with pytest.raises(ValueError, match="score"):
        G.GroupedConformalClassifier(score="raps")
    m = G.GroupedConformalClassifier(score="lac").fit(P, y, g)
    with pytest.raises(ValueError, match="calibration group"):
        m.predict_region(P[:3], g[:3])
    with pytest.raises(ValueError, match="class axis"):
        m.predict_region(P[:3], ["new"] * 3, classes=("P", "B"))
    assert m.predict_region(P[:3], ["new"] * 3, classes=(0, 1))["new"].size == 3
    with pytest.raises(ValueError):
        m.fit(P, y[:-1], g)                                                        # a failed fit ...
    assert m.state_ is None and m.threshold_ is None and m.rank_ is None           # ... leaves no fitted state
    with pytest.raises(RuntimeError):
        m.predict_region(P[:3], ["new"] * 3)


def test_the_common_class_output_is_gone():
    assert not hasattr(G.GroupedConformalClassifier, "predict_group_set")
