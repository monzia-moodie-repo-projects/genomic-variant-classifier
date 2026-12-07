"""The set-cd rank authority (CONFORMAL-RANK-NUMERIC-POLICY-1; owner ruling b90a0592, sections 5 to 7.1): one exact,
versioned rank for every conformal consumer, the policy and the rank actually used recorded beside each threshold.

The grid is the ruling's: calibration sizes 9, 19, 99 and 999 against every alpha with denominator 10, 20, 100 or 1,000,
deduplicated (the 999 values j / 1000), 3,996 cases. Measured on main 42b30a91 the binary64 formula selected a higher rank
than the exact decimal value in 230 cases and a lower one in none; Fraction(float(alpha)) differs in 547. Author: Monzia
Moodie."""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from genomic_variant_classifier.conformal import calibrate as CAL
from genomic_variant_classifier.conformal import rank_policy as RP
from genomic_variant_classifier.conformal.grouped import GroupedConformalClassifier
from genomic_variant_classifier.conformal.mondrian import MondrianConformalClassifier
from genomic_variant_classifier.conformal.ordinal import OrdinalConformalClassifier
from genomic_variant_classifier.conformal.split import SplitConformalClassifier, conformal_quantile, conformal_rank

REPO = Path(__file__).resolve().parents[2]
SIZES = (9, 19, 99, 999)
GRID = [(n, j) for n in SIZES for j in range(1, 1000)]


def _exact(n: int, alpha: Fraction) -> int:
    return math.ceil((n + 1) * (1 - alpha))


def _legacy(n: int, alpha: float) -> int:
    return int(np.ceil((n + 1) * (1.0 - alpha)))


def test_the_grid_reproduces_the_measured_discrepancies_and_the_decimal_policy_has_none():
    assert len(GRID) == 3996
    decimal_diff = legacy_higher = legacy_lower = fraction_of_float_diff = 0
    for n, j in GRID:
        text = f"0.{j:03d}"
        exact = _exact(n, Fraction(j, 1000))
        decimal_diff += RP.rank(n, RP.DecimalAlpha.parse(text)) != exact
        legacy = RP.rank(n, RP.LegacyBinary64Alpha(float(text)))
        assert legacy == _legacy(n, float(text))                              # the historical evaluation, bit for bit
        legacy_higher += legacy > exact
        legacy_lower += legacy < exact
        fraction_of_float_diff += _exact(n, Fraction(float(text))) != exact
    assert (decimal_diff, legacy_higher, legacy_lower, fraction_of_float_diff) == (0, 230, 0, 547)


@pytest.mark.parametrize("n, text, exact, legacy", [(9, "0.7", 3, 4), (19, "0.7", 6, 7), (19, "0.85", 3, 4),
                                                    (19, "0.95", 1, 2), (99, "0.41", 59, 60)])
def test_the_rulings_examples(n, text, exact, legacy):
    assert RP.rank(n, text) == RP.rank(n, float(text)) == conformal_rank(n, text) == exact
    assert RP.rank(n, RP.LegacyBinary64Alpha(float(text))) == legacy


def test_a_float_is_read_through_its_shortest_decimal_representation():
    assert RP.as_alpha(0.1) == RP.DecimalAlpha(100_000) == RP.DecimalAlpha.parse("0.100000")
    assert RP.as_alpha(1e-05) == RP.DecimalAlpha(10) and RP.as_alpha(np.float64(0.25)) == RP.DecimalAlpha(250_000)
    with pytest.raises(ValueError, match="six decimal places"):
        RP.as_alpha(1 / 60)
    for bad in (0.0, 1.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            RP.as_alpha(bad)
    for bad in (Fraction(1, 10), Fraction(0.1), True, 1, None):
        with pytest.raises(TypeError):
            RP.as_alpha(bad)
    for bad in ("0.1234567", ".1", "0,1", "1e-1", " 0.1", "0.1 ", "1.0"):
        with pytest.raises(ValueError):
            RP.DecimalAlpha.parse(bad)


def test_a_derived_allocation_is_exact_and_carries_its_rule():
    a = RP.DerivedAlpha.bonferroni(RP.DecimalAlpha.parse("0.05"), 3)
    assert a.fraction == Fraction(1, 60) and a.record() == {
        "rank_policy": "exact-rational-v1", "alpha_numerator": 1, "alpha_denominator": 60,
        "allocation": "bonferroni(0.05, m=3)"}
    assert RP.rank(59, a) == 59 and RP.rank(58, a) == 59 > 58               # exact: ceil(60 x 59 / 60) = 59
    w = RP.DerivedAlpha.share(a, 1, 4)
    assert w.fraction == Fraction(1, 240) and w.allocation == "share(1/60, w=1/4)"
    for args in ((2, 4, "r"), (0, 3, "r"), (3, 3, "r"), (1, 3, " ")):
        with pytest.raises(ValueError):
            RP.DerivedAlpha(*args)
    with pytest.raises(TypeError):
        RP.DerivedAlpha.bonferroni(0.05, 3)


def test_the_integer_rank_agrees_with_exact_rational_arithmetic_at_any_size():
    for n in (1, 2, 10**6 + 3, 10**16):
        for j in (1, 7, 500_000, 999_999):
            assert RP.rank(n, RP.DecimalAlpha(j)) == _exact(n, Fraction(j, RP.SCALE))
    with pytest.raises(ValueError):
        RP.rank(0, "0.1")
    with pytest.raises(ValueError):
        RP.rank(True, "0.1")


def test_every_consumer_records_the_policy_and_the_rank_it_used():
    P = np.tile([0.9, 0.1], (9, 1)) + np.linspace(0, 0.05, 9)[:, None] * [[-1, 1]]
    y = np.zeros(9, dtype=int)
    split = SplitConformalClassifier(alpha="0.7", score="lac").fit(P, y)
    assert (split.rank_, split.n_cal_, split.alpha_policy_.policy) == (3, 9, "decimal-micro-v1")
    assert split.q_hat_ == np.sort(1 - P[:, 0])[2]
    legacy = SplitConformalClassifier(alpha=RP.LegacyBinary64Alpha(0.7), score="lac").fit(P, y)
    assert legacy.rank_ == 4 and legacy.q_hat_ == np.sort(1 - P[:, 0])[3]
    mond = MondrianConformalClassifier(alpha="0.7", score="lac", small_group_rule="classwise").fit(P, y)
    assert mond.threshold_provenance_[("c", 0)]["rank"] == 3
    assert conformal_quantile(np.arange(9.0), RP.DerivedAlpha.bonferroni(RP.DecimalAlpha.parse("0.7"), 1)) == 2.0
    with pytest.raises(ValueError):
        SplitConformalClassifier(alpha=1 / 60)
    with pytest.raises(ValueError, match="alpha"):
        OrdinalConformalClassifier(alpha=1.5)
    g = GroupedConformalClassifier(alpha="0.7", score="lac").fit(P, y, [f"g{i}" for i in range(9)])
    assert g.record()["rank"] == 3 and g.record()["alpha"]["rank_policy"] == "decimal-micro-v1"


def test_the_calibration_method_and_document_carry_the_policy_and_the_rank_actually_used():
    rng = np.random.default_rng(3)
    genes = np.repeat([f"GENE{i}" for i in range(40)], 10)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.15, 400), 0, 1)
    P = np.column_stack([1 - p, p])
    for alpha, policy in ((0.1, "decimal-micro-v1"), (RP.LegacyBinary64Alpha(0.1), "legacy-binary64-v1"),
                          (RP.DerivedAlpha.bonferroni(RP.DecimalAlpha.parse("0.2"), 2), "exact-rational-v1")):
        method = CAL.CalibrationMethod(alpha=alpha)
        assert method.record()["alpha_policy"]["rank_policy"] == policy
        out = CAL._procedure(P, y, genes, None, None, method)
        assert out["split"]["rank_policy"] == policy
        assert out["split"]["rank"] == RP.rank(out["split"]["n_cal"], method.alpha_policy)
    with pytest.raises(CAL.CalibrationRefused):
        CAL.CalibrationMethod(alpha=1 / 60)
    assert CAL.SCIENTIFIC_SCHEMA == "gvc.conformal-calibration/3"
    assert CAL.HISTORICAL_SCIENTIFIC_SCHEMAS == {"gvc.conformal-calibration/2": "legacy-binary64-v1"}


def test_the_reader_names_the_policy_of_a_historical_document(tmp_path):
    doc = {"schema": "gvc.conformal-calibration/2", "substrate": {"bound": True}, "use": {"purpose": "historical_replay"},
           "method": {"alpha": 0.1}}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert CAL.read_historical_calibration_summary(path) == doc                # returned as read, unauthenticated
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.read_calibration_summary(path)                                     # never scientific evidence by itself
    assert exc.value.code == "historical_document"
    assert CAL._alpha_policy_text(doc).startswith("legacy-binary64-v1 (schema gvc.conformal-calibration/2")
    for schema in ("gvc.conformal-forensic-inspection/1", "gvc.conformal-forensic-inspection/2"):
        path.write_text(json.dumps({**doc, "schema": schema}), encoding="utf-8")
        with pytest.raises(CAL.CalibrationRefused) as exc:
            CAL.read_calibration_summary(path)
        assert exc.value.code == "forensic_document"


def test_the_command_keeps_the_alpha_text_and_refuses_an_undeclared_precision(monkeypatch, capsys, tmp_path):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    sys.modules.pop("run_conformal_calibration", None)
    import run_conformal_calibration as R
    a = R._parser().parse_args(["--run-dir", "x", "--outdir", "y", "--alpha", "0.10"])
    assert a.alpha == "0.10" and a.rank_policy == "decimal-micro-v1"
    assert R.main(["--run-dir", str(tmp_path), "--role", "val", "--purpose", "method_development", "--alpha",
                   "0.1234567", "--outdir", str(tmp_path / "o")]) == 2
    assert "decimal text" in capsys.readouterr().out and not (tmp_path / "o").exists()
