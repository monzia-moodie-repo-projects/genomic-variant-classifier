"""The set-ax repair of conformal/risk_control.py, tested through its normal callers (owner rulings 410b9765 and 3bebb5f6,
2026-11-30). Each test is the inversion of a registered defect's witness, which this repair removed together with its
registration in docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json. Author: Monzia Moodie."""
from __future__ import annotations

import inspect
import math
from itertools import product

import numpy as np
import pytest

from genomic_variant_classifier.conformal import risk_control as rc


def _ev(rates, n):
    return [rc.BinaryEvents(int(round(r * n)), n) for r in rates]


# RISK-CONTROLS-POINTWISE-MASK-1 -------------------------------------------------------------------------------------
def test_a_pointwise_pass_beyond_a_stopping_failure_is_not_certified():
    out = rc.risk_control_report([0.1, 0.2, 0.3], _ev([0.050, 0.054, 0.030], 400), 0.077, 0.10, unit="variant",
                                 bound="hoeffding_bentkus")
    assert out["pointwise_pass"].tolist() == [True, False, True]
    assert out["certified_mask"].tolist() == [False, False, True]
    assert (out["index_hat"], out["stopping_failure"]) == (2, 1)
    assert "controls" not in out and out["schema"] == "gvc.risk-control/2"


def test_the_ruling_example_certifies_only_the_last_point():
    """Upper bounds [0.04, 0.14, 0.03] against alpha 0.10 (ruling 410b9765, section 1)."""
    out = rc.control_risk([1, 2, 3], [rc.BoundedLosses(0.0, 937), rc.BoundedLosses(0.10, 937), rc.BoundedLosses(0.0, 1665)],
                          0.10, 0.05, unit="variant", bound="hoeffding")
    assert out["upper_bounds"].round(2).tolist() == [0.04, 0.14, 0.03]
    assert out["certified_mask"].tolist() == [False, False, True]


def test_the_certified_mask_equals_the_fixed_sequence_decision_on_every_pattern():
    """The proof obligation through the normal caller: for every pass pattern on grids of 1 to 8 points and every
    good/bad configuration, a false certificate implies the largest bad point passed. 87,380 configurations."""
    checked = 0
    for size in range(1, 9):
        for passed in product((False, True), repeat=size):
            ev = [rc.BinaryEvents(0, 1000) if p else rc.BinaryEvents(500, 1000) for p in passed]
            out = rc.control_risk(np.arange(size, dtype=float), ev, 0.10, 0.05, unit="variant", bound="clopper_pearson")
            assert out["pointwise_pass"].tolist() == list(passed)
            cert = out["certified_mask"].tolist()
            start = size
            while start and passed[start - 1]:
                start -= 1
            assert cert == [i >= start for i in range(size)]
            for bad in product((False, True), repeat=size):
                if any(c and b for c, b in zip(cert, bad)):
                    assert passed[max(i for i, b in enumerate(bad) if b)]
                checked += 1
    assert checked == 87_380


def test_equality_with_alpha_is_not_a_pass():
    out = rc.control_risk([0.0], [rc.BinaryEvents(5, 5)], 0.5, 0.05, unit="variant", bound="clopper_pearson")
    assert out["upper_bounds"][0] == 1.0
    lo = rc.hoeffding_upper_bound(0.0, 100, 0.05)
    out = rc.control_risk([0.0], [rc.BoundedLosses(0.0, 100)], lo, 0.05, unit="variant", bound="hoeffding")
    assert out["index_hat"] is None


# RISK-NONFINITE-GRID-TOLERANCE-1 ------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_lambda_is_refused(bad):
    with pytest.raises(ValueError, match="non-finite"):
        rc.control_risk([0.1, bad, 0.3], _ev([0.05, 0.05, 0.02], 2000), 0.055, 0.10, unit="variant")


def test_there_is_no_tolerance_to_disable_anything():
    params = inspect.signature(rc.control_risk).parameters
    assert "monotone_tolerance" not in params and "n" not in params
    assert not hasattr(rc, "NonMonotoneRiskError")


# RISK-DENOMINATOR-UNBOUND-1 -----------------------------------------------------------------------------------------
def _cohort(n_pos=10, n_neg=0):
    ids = [f"p{i}" for i in range(n_pos)] + [f"n{i}" for i in range(n_neg)]
    y = np.array([1] * n_pos + [0] * n_neg)
    sets = np.ones((n_pos + n_neg, 2), dtype=bool)          # every positive covered
    return ids, y, sets


def test_the_false_negative_denominator_is_the_eligible_positives():
    ids, y, sets = _cohort(10)
    ev = rc.positive_class_events(ids, y, sets)
    assert (ev.events, ev.trials, ev.eligible) == (0, 10, tuple(sorted(ids)))
    out = rc.risk_control_report([0.5], [ev], 0.10, 0.05, unit="variant", bound="clopper_pearson")
    assert math.isclose(out["upper_bounds"][0], 1 - 0.05 ** (1 / 10), rel_tol=1e-9)        # 0.258866
    assert out["index_hat"] is None                         # ten covered positives cannot certify a 0.10 risk


def test_ineligible_negatives_leave_the_evidence_invariant_and_a_covered_positive_adds_one_trial():
    base = rc.positive_class_events(*_cohort(10))
    wide = rc.positive_class_events(*_cohort(10, 9_990))
    assert wide == base
    a = rc.control_risk([0.5], [base], 0.10, 0.05, unit="variant", bound="clopper_pearson")
    b = rc.control_risk([0.5], [wide], 0.10, 0.05, unit="variant", bound="clopper_pearson")
    assert a["upper_bounds"].tolist() == b["upper_bounds"].tolist() and b["trials"] == [10]
    assert rc.positive_class_events(*_cohort(11)).trials == 11


def test_the_aggregator_refuses_bad_identities_and_an_empty_endpoint():
    ids, y, sets = _cohort(3)
    for bad_ids in (["a", "a", "b"], ["a", " ", "b"], ["a", "b"]):
        with pytest.raises(ValueError):
            rc.positive_class_events(bad_ids, y, sets)
    with pytest.raises(ValueError, match="empty denominator"):
        rc.positive_class_events(["a", "b"], np.array([0, 0]), np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        rc.BinaryEvents(0, 3, eligible=("a", "b"))


# RISK-GRADED-AS-BINARY-1 --------------------------------------------------------------------------------------------
def test_graded_losses_whose_sum_is_whole_are_not_binary_events():
    graded = rc.bounded_unit_losses([0.5, 0.5])
    with pytest.raises(rc.NonBinaryRiskError):
        rc.control_risk([0.0], [graded], 0.5, 0.05, unit="family", bound="clopper_pearson")
    out = rc.control_risk([0.0], [graded], 0.5, 0.05, unit="family", bound="hoeffding_bentkus")
    assert out["trials"] == [2] and out["events"] == [None]


@pytest.mark.parametrize("bad", [[], [0.5, 1.2], [np.nan], [[0.1, 0.2]], ["0.5"]])
def test_unit_losses_are_validated(bad):
    with pytest.raises(ValueError):
        rc.bounded_unit_losses(bad)


# RISK-SET-MEMBERSHIP-COERCION-1 -------------------------------------------------------------------------------------
def test_probabilities_are_not_prediction_sets():
    with pytest.raises(ValueError, match="not a prediction set"):
        rc.false_negative_risk(np.array([[0.99, 0.01]]), np.array([1]))
    with pytest.raises(ValueError):
        rc.abstention_rate(np.array([[0.99, 0.01]]))


def test_a_non_integral_label_is_refused():
    with pytest.raises(ValueError):
        rc.false_negative_risk(np.array([[True, False]]), np.array([1.9]))


def test_integer_zero_one_membership_remains_a_documented_representation():
    assert rc.false_negative_risk(np.array([[1, 0], [1, 1]]), np.array([1, 1])) == 0.5
    assert rc.abstention_rate(np.array([[0, 0], [1, 0]])) == 0.5


# RISK-ABSTENTION-RANGE-1 --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [1.7, -0.1, np.nan])
def test_an_impossible_abstention_rate_is_refused(bad):
    with pytest.raises(ValueError, match="abstention"):
        rc.risk_control_report([0.1, 0.2, 0.3], _ev([0.05, 0.05, 0.02], 2000), 0.055, 0.10, unit="variant",
                               abstentions=np.array([bad] * 3))


# RISK-HB-INVERSION-DOCSTRING-1 --------------------------------------------------------------------------------------
def test_the_hoeffding_bentkus_documentation_states_the_max_form():
    doc = rc.hoeffding_bentkus_upper_bound.__doc__
    assert "MAX form" in doc and "NOT the tighter of the two" in doc
    assert "the tighter of a" not in doc.lower()
    assert "max(g_hoeffding, g_bentkus)" in rc.BOUND_VERSIONS["hoeffding_bentkus"]
    # the measured numerical algorithm is kept: r_hat 0, n 100 gives 0.03917 against Clopper-Pearson's 0.02951
    assert rc.hoeffding_bentkus_upper_bound(0.0, 100, 0.05) == pytest.approx(0.039170, abs=5e-6)
    assert rc.clopper_pearson_upper_bound(0, 100, 0.05) == pytest.approx(0.029513, abs=5e-6)


# RISK-MONOTONE-GATE-REFUSES-VALID-1 ---------------------------------------------------------------------------------
def test_a_valid_certificate_on_a_non_monotone_curve_is_issued_and_the_increase_recorded():
    out = rc.risk_control_report([0.1, 0.2, 0.3], _ev([0.001, 0.002, 0.001], 100_000), 0.10, 0.10, unit="variant",
                                 abstentions=np.array([0.0, 0.1, 0.2]))
    assert out["index_hat"] == 0 and out["certified_mask"].tolist() == [True, True, True]
    assert out["empirical_risk_increases"] == {"count": 1, "largest": pytest.approx(0.001)}
    assert out["abstention_at_lambda_hat"] == 0.0


def test_the_certificate_records_what_it_rests_on():
    out = rc.control_risk([0.1, 0.2], _ev([0.3, 0.01], 1000), 0.10, 0.05, unit="family", bound="clopper_pearson",
                          grid_reference="sha256:" + "a" * 64)
    assert out["unit"] == "family" and out["grid"]["reference"] == "sha256:" + "a" * 64
    assert out["grid"]["size"] == 2 and len(out["grid"]["sha256_float64_le"]) == 64
    assert out["bound_version"] == rc.BOUND_VERSIONS["clopper_pearson"]
    assert (out["alpha"], out["delta"], out["trials"], out["events"]) == (0.10, 0.05, [1000, 1000], [300, 10])
    with pytest.raises(ValueError):
        rc.control_risk([0.1], _ev([0.01], 100), 0.10, 0.05, unit="variant", grid_reference=" ")
