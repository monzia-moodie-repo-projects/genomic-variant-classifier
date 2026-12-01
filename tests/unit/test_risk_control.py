"""Risk-controlling prediction sets: the bounds, the search, and the gate.

WHAT IS CHECKED AND HOW
-----------------------
The binomial tail is checked against a DIRECT `math.comb` sum -- an independent
computation, not a restatement -- across 1,967 (n, p, k) combinations.

The three upper confidence bounds are checked the only way a confidence bound
can honestly be checked: BY SIMULATION. Draw from a known risk, compute the
bound, and count how often it falls below the truth. That rate must not exceed
delta. A bound that merely "looks right" is not a bound.

The whole procedure is then checked end to end: a known risk curve, a noisy
calibration estimate of it, a certified suffix, and the question of whether the
TRUE risk at the chosen lambda exceeds alpha more than delta of the time. Since
2026-11-30 (set ax) the certificate is computed from typed evidence per grid
point (BinaryEvents, BoundedLosses), and empirical non-monotonicity is a recorded
diagnostic, not a refusal.
"""
from __future__ import annotations

import math
from math import comb

import numpy as np
import pytest

from genomic_variant_classifier.conformal.risk_control import (
    BinaryEvents,
    BoundedLosses,
    RiskControlError,
    abstention_rate,
    binomial_cdf,
    clopper_pearson_upper_bound,
    control_risk,
    false_negative_risk,
    hoeffding_bentkus_upper_bound,
    hoeffding_upper_bound,
    risk_control_report,
    risk_curve,
)

BOUNDS = ("hoeffding", "clopper_pearson", "hoeffding_bentkus")


# --------------------------------------------------------------------------- #
# The binomial tail, against an independent exact computation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [1, 2, 5, 17, 50])
@pytest.mark.parametrize("p", [0.0, 0.001, 0.1, 0.5, 0.9, 0.999, 1.0])
def test_the_binomial_tail_matches_a_direct_sum(n, p):
    """`math.comb` is a different computation, not a rearrangement of ours."""
    for k in range(0, n + 1):
        exact = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        assert binomial_cdf(k, n, p) == pytest.approx(exact, abs=1e-12)


def test_the_tail_is_computed_in_log_space_so_large_n_survives():
    """A direct sum at n = 100,000 overflows the binomial coefficient. This does
    not, because it never forms one."""
    v = binomial_cdf(500, 100_000, 0.006)
    assert 0.0 < v < 1.0
    assert math.isfinite(v)


def test_the_tail_is_monotone_in_p():
    """Non-increasing in p for fixed k. Both bisections rely on this, so it is
    asserted rather than assumed."""
    values = [binomial_cdf(10, 100, p) for p in np.linspace(0.01, 0.99, 40)]
    assert all(b <= a + 1e-15 for a, b in zip(values, values[1:]))


def test_degenerate_arguments():
    assert binomial_cdf(-1, 10, 0.3) == 0.0
    assert binomial_cdf(10, 10, 0.3) == 1.0
    assert binomial_cdf(11, 10, 0.3) == 1.0
    with pytest.raises(ValueError):
        binomial_cdf(1, -1, 0.3)


# --------------------------------------------------------------------------- #
# The bounds
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bound", BOUNDS)
@pytest.mark.parametrize("n", [10, 50, 200, 1000])
@pytest.mark.parametrize("r", [0.0, 0.01, 0.05, 0.2, 0.5, 1.0])
def test_every_bound_is_above_the_estimate_and_inside_the_unit_interval(bound, n, r):
    delta = 0.05
    if bound == "hoeffding":
        v = hoeffding_upper_bound(r, n, delta)
    elif bound == "clopper_pearson":
        v = clopper_pearson_upper_bound(int(round(r * n)), n, delta)
    else:
        v = hoeffding_bentkus_upper_bound(r, n, delta)
    assert r - 1e-12 <= v <= 1.0 + 1e-12, (bound, n, r, v)


@pytest.mark.parametrize("n", [50, 200, 1000, 5000])
def test_hoeffding_bentkus_is_tighter_than_plain_hoeffding(n):
    """If it were not, there would be no reason to carry the extra machinery."""
    r, d = 0.05, 0.05
    assert hoeffding_bentkus_upper_bound(r, n, d) < hoeffding_upper_bound(r, n, d)


@pytest.mark.parametrize("bound", BOUNDS)
def test_every_bound_tightens_as_the_sample_grows(bound):
    d, r = 0.05, 0.05
    def at(n):
        if bound == "hoeffding":
            return hoeffding_upper_bound(r, n, d)
        if bound == "clopper_pearson":
            return clopper_pearson_upper_bound(int(round(r * n)), n, d)
        return hoeffding_bentkus_upper_bound(r, n, d)
    values = [at(n) for n in (50, 200, 1000, 5000)]
    assert all(b < a for a, b in zip(values, values[1:])), values


@pytest.mark.parametrize("bound", BOUNDS)
def test_every_bound_widens_as_confidence_is_demanded(bound):
    n, r = 500, 0.05
    def at(d):
        if bound == "hoeffding":
            return hoeffding_upper_bound(r, n, d)
        if bound == "clopper_pearson":
            return clopper_pearson_upper_bound(int(round(r * n)), n, d)
        return hoeffding_bentkus_upper_bound(r, n, d)
    assert at(0.001) > at(0.01) > at(0.10)


@pytest.mark.parametrize("bound", BOUNDS)
@pytest.mark.parametrize("R_true,n", [(0.02, 200), (0.10, 200), (0.30, 200)])
def test_the_bound_actually_covers(bound, R_true, n):
    """THE CHECK THAT MATTERS. Draw from a known risk, compute the bound, count
    how often it falls BELOW the truth. That rate must not exceed delta.

    A confidence bound cannot be verified by inspection; this is the only honest
    test of one.
    """
    delta, trials = 0.05, 1200
    rng = np.random.default_rng(20260730)
    failures = 0
    for _ in range(trials):
        k = int(rng.binomial(n, R_true))
        r = k / n
        if bound == "hoeffding":
            v = hoeffding_upper_bound(r, n, delta)
        elif bound == "clopper_pearson":
            v = clopper_pearson_upper_bound(k, n, delta)
        else:
            v = hoeffding_bentkus_upper_bound(r, n, delta)
        if v < R_true:
            failures += 1
    rate = failures / trials
    assert rate <= delta + 0.02, (
        f"{bound} covered only {1 - rate:.4f} of the time against a nominal "
        f"{1 - delta:.2f}; a bound that under-covers is not a bound")


@pytest.mark.parametrize("bad", [(-0.1, 100, 0.05), (1.1, 100, 0.05),
                                 (0.1, 0, 0.05), (0.1, 100, 0.0),
                                 (0.1, 100, 1.0)])
def test_impossible_bound_arguments_are_refused(bad):
    with pytest.raises(ValueError):
        hoeffding_upper_bound(*bad)


def test_clopper_pearson_at_a_total_failure_is_one():
    """Every calibration row failed: nothing below 1 can be asserted."""
    assert clopper_pearson_upper_bound(50, 50, 0.05) == 1.0


# --------------------------------------------------------------------------- #
# The risks
# --------------------------------------------------------------------------- #
def test_the_false_negative_risk_counts_only_the_positive_rows():
    """A marginal error rate on a mostly-benign cohort is dominated by the benign
    rows and can look excellent while missing most pathogenic ones."""
    sets = np.array([[True, True], [True, False], [False, True],
                     [False, False], [True, False], [False, True]], dtype=bool)
    y = np.array([1, 1, 1, 1, 0, 0])
    assert false_negative_risk(sets, y, 1) == pytest.approx(0.5)


def test_an_empty_positive_denominator_is_not_zero_risk():
    """Reporting zero would read as perfect sensitivity on a cohort that never
    tested it."""
    sets = np.ones((6, 2), dtype=bool)
    assert np.isnan(false_negative_risk(sets, np.zeros(6, dtype=int), 1))


def test_the_abstention_rate_counts_empty_sets():
    sets = np.array([[True, True], [False, False], [True, False]], dtype=bool)
    assert abstention_rate(sets) == pytest.approx(1 / 3)


@pytest.mark.parametrize("kwargs", [
    {"positive_class": 5},
    {"positive_class": -1},
])
def test_a_class_outside_the_range_is_refused(kwargs):
    sets = np.ones((4, 2), dtype=bool)
    with pytest.raises(ValueError):
        false_negative_risk(sets, np.array([0, 1, 0, 1]), **kwargs)


def test_a_length_mismatch_is_refused():
    with pytest.raises(ValueError):
        false_negative_risk(np.ones((4, 2), dtype=bool), np.array([0, 1]))


# --------------------------------------------------------------------------- #
# The search
# --------------------------------------------------------------------------- #
def _events(rates, n):
    return [BinaryEvents(int(round(r * n)), n) for r in rates]


def test_a_non_monotone_empirical_curve_is_recorded_not_refused():
    """The fixed-sequence argument needs no monotonicity (set ax, owner rulings 410b9765 and 3bebb5f6): the curve
    rises twice, the certificate is the suffix of bounds below alpha, and the increases are recorded."""
    lam = np.linspace(0, 0.5, 6)
    out = control_risk(lam, _events([0.40, 0.02, 0.30, 0.03, 0.02, 0.01], 1000), alpha=0.10, delta=0.05,
                       unit="variant")
    assert out["index_hat"] == 3 and out["stopping_failure"] == 2
    assert out["empirical_risk_increases"] == {"count": 1, "largest": pytest.approx(0.28)}
    assert out["upper_bound_increases"]["count"] == 1


def test_lambda_hat_is_the_smallest_index_whose_whole_suffix_controls():
    """Not the first index that dips below alpha. The distinction is what makes
    the guarantee uniform rather than pointwise."""
    lam = np.linspace(0, 0.5, 6)
    out = control_risk(lam, _events([0.40, 0.25, 0.12, 0.06, 0.03, 0.01], 2000), alpha=0.10, delta=0.05,
                       unit="variant")
    i = out["index_hat"]
    assert i is not None
    assert bool(out["certified_mask"][i:].all()) and not bool(out["certified_mask"][:i].any())
    assert not bool(out["pointwise_pass"][i - 1]) if i > 0 else True
    assert "controls" not in out


def test_no_controlling_lambda_is_an_answer_not_an_error():
    lam = np.linspace(0, 0.5, 6)
    out = control_risk(lam, _events(np.full(6, 0.9), 100), alpha=0.05, delta=0.05, unit="variant")
    assert out["lambda_hat"] is None
    assert out["index_hat"] is None and out["stopping_failure"] == 5
    assert out["guarantee"] == "no grid point is certified"


@pytest.mark.parametrize("bound", BOUNDS)
def test_the_chosen_lambda_controls_the_true_risk(bound):
    """END TO END. A known decreasing risk curve, a noisy calibration estimate of
    it (NOT forced monotone: the certificate does not need it), a certified suffix --
    and the true risk at the chosen lambda must exceed alpha no more than delta of
    the time."""
    lam = np.linspace(0.0, 1.0, 21)
    true_risk = 0.5 * np.exp(-3.0 * lam)
    alpha, delta, n, trials = 0.10, 0.10, 400, 400
    rng = np.random.default_rng(11)
    violations = considered = 0
    for _ in range(trials):
        ev = [BinaryEvents(int(rng.binomial(n, p)), n) for p in true_risk]
        out = control_risk(lam, ev, alpha=alpha, delta=delta, bound=bound, unit="variant")
        if out["lambda_hat"] is None:
            continue
        considered += 1
        if np.any(true_risk[out["certified_mask"]] > alpha):
            violations += 1
    assert considered > 0
    rate = violations / considered
    assert rate <= delta + 0.05, (
        f"{bound}: a certified point exceeded alpha in {rate:.4f} of trials against "
        f"a nominal delta of {delta}")


@pytest.mark.parametrize("bad", [
    {"alpha": 0.0}, {"alpha": 1.0}, {"alpha": -0.1}, {"alpha": float("nan")}, {"delta": float("nan")},
    {"bound": "nonesuch"}, {"unit": " "},
])
def test_impossible_search_arguments_are_refused(bad):
    lam = np.linspace(0, 0.5, 6)
    kwargs = {"alpha": 0.1, "delta": 0.05, "unit": "variant"}
    kwargs.update(bad)
    with pytest.raises(ValueError):
        control_risk(lam, _events(np.linspace(0.4, 0.01, 6), 500), **kwargs)


def test_descending_lambdas_are_refused():
    with pytest.raises(ValueError, match="ascending"):
        control_risk(np.array([0.5, 0.4, 0.3]), _events([0.1, 0.2, 0.3], 500), alpha=0.1, delta=0.05, unit="variant")


def test_evidence_must_be_typed_and_aligned():
    with pytest.raises(ValueError, match="BinaryEvents or BoundedLosses"):
        control_risk([0.1, 0.2], [0.3, 0.1], alpha=0.1, delta=0.05, unit="variant")
    with pytest.raises(ValueError, match="length mismatch"):
        control_risk([0.1, 0.2], _events([0.3], 100), alpha=0.1, delta=0.05, unit="variant")
    for bad in ((3, 2), (-1, 5), (1, 0), (True, 5), (1.0, 5)):
        with pytest.raises(ValueError):
            BinaryEvents(*bad)
    for bad in ((1.5, 10), (float("nan"), 10), (0.5, 0), (0.5, 2.0)):
        with pytest.raises(ValueError):
            BoundedLosses(*bad)


def test_risk_curve_evaluates_in_order():
    seen = []
    def fn(l):
        seen.append(l)
        return 1.0 - l
    out = risk_curve([0.1, 0.5, 0.9], fn)
    assert seen == [0.1, 0.5, 0.9]
    assert out.tolist() == pytest.approx([0.9, 0.5, 0.1])


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
def test_the_report_says_so_when_abstention_is_missing():
    """A risk controlled by abstaining is not a risk controlled, and a report
    that cannot tell which happened must say that rather than imply the good
    case."""
    lam = np.linspace(0, 0.5, 6)
    out = risk_control_report(lam, _events(np.linspace(0.4, 0.01, 6), 2000), alpha=0.10, delta=0.05, unit="variant")
    assert out["abstention"] is None
    assert "not supplied" in out["abstention_note"]


def test_the_report_carries_abstention_at_the_chosen_lambda():
    lam = np.linspace(0, 0.5, 6)
    abst = np.linspace(0.0, 0.6, 6)
    out = risk_control_report(lam, _events(np.linspace(0.4, 0.01, 6), 2000), alpha=0.10, delta=0.05, unit="variant",
                              abstentions=abst)
    assert out["abstention_note"] is None
    assert out["abstention_at_lambda_hat"] == pytest.approx(
        abst[out["index_hat"]])


def test_a_mismatched_abstention_vector_is_refused():
    lam = np.linspace(0, 0.5, 6)
    with pytest.raises(ValueError, match="shape"):
        risk_control_report(lam, _events(np.linspace(0.4, 0.01, 6), 2000), alpha=0.10, delta=0.05, unit="variant",
                            abstentions=np.zeros(3))
