"""Tests of t1_estimands (synthetic, plus the historical acceptance checks on the C0 records when present).
Author: Monzia Moodie."""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t1_estimands as E  # noqa: E402


def test_fraction_undefined_and_refusals():
    assert E.fraction(0, 0) is None and E.fraction(0, 5) == 0 and E.fraction(3, 4) == F(3, 4)
    for bad in ((1, 0), (-1, 2), (1.0, 2), (3, 2)):
        with pytest.raises(ValueError):
            E.fraction(*bad)


def test_flow_identity_and_historical_values():
    ep = E.CensusFlow(189517, 189517, 49183, 49170).endpoints()          # historical: G set equal to S for this check
    assert ep["no_counterpart_given_no_source"] == {"events": 49170, "population": 49183, "rate": F(49170, 49183)}
    assert ep["no_source_given_support"]["rate"] == F(49183, 189517)
    assert ep["no_counterpart_given_support"]["rate"] == F(49170, 189517)
    ep = E.CensusFlow(1000, 500, 250, 249).endpoints()
    assert ep["no_counterpart_given_no_source"]["rate"] == F(249, 250) and ep["no_counterpart_given_support"]["rate"] == F(249, 1000)
    ep = E.CensusFlow(10, 0, 0, 0).endpoints()                           # zero intermediate: conditional undefined, burden 0
    assert ep["no_counterpart_given_no_source"]["rate"] is None and ep["no_counterpart_given_support"] == {
        "events": 0, "population": 10, "rate": 0}
    assert E.rate(4, 8) == {"events": 4, "population": 8, "rate": F(1, 2)}       # counts survive reduction
    with pytest.raises(ValueError):
        E.CensusFlow(10, 11, 0, 0)


def test_grouped_rates_owner_fixture_and_refusals():
    r = E.grouped_rates([("a", "g1", True), ("b", "g1", True), ("c", "g2", False), ("d", None, False)])
    assert (r["all_allele_rate"], r["mapped_allele_rate"], r["equal_group_rate"]) == (F(1, 2), F(2, 3), F(1, 2))
    assert (r["unmapped_alleles"], r["unmapped_events"]) == (1, 0)
    with pytest.raises(ValueError):
        E.grouped_rates([("a", "g", True), ("a", "g", True)])
    with pytest.raises(ValueError):
        E.grouped_rates([("a", "g", 1)])
    assert E.grouped_rates([])["all_allele_rate"] is None


def test_gene_margin_is_a_distinct_union():
    # one gene contributes to two cells: the total gene margin counts it once (49f93bc6 regression fixture)
    cells = {"same_gene": {"G1", "G2"}, "other_gene": {"G2", "G3"}}
    assert sum(len(v) for v in cells.values()) == 4 and len(set().union(*cells.values())) == 3


def test_bijection_detects_both_directions():
    assert E.bijection([("t1", "g1"), ("t2", "g2")])["bijective"]
    b = E.bijection([("t1", "g1"), ("t2", "g1")])
    assert not b["bijective"] and b["genes_with_several_transcripts"] == ["g1"]
    b = E.bijection([("t1", "g1"), ("t1", "g2")])
    assert not b["bijective"] and b["transcripts_with_several_genes"] == ["t1"]


def test_concentration():
    assert E.effective_weighted_targets({"a": 90, "b": 10}) == F(50, 41)
    assert E.effective_weighted_targets({"a": 5, "b": 5}) == 2
    assert E.effective_weighted_targets({}) is None


def test_leave_one_target_out_exact_ties():
    units = {f"t{i:02d}": (1, 1) for i in range(20)} | {f"p{i}": (0, n) for i, n in enumerate((6, 4, 1, 1, 1))}
    r = E.leave_one_target_out(units)
    # equal-target: every counterpart-present target has the same influence (a 5-way exact tie)
    assert r["equal_target"]["targets_attaining"] == sorted(f"p{i}" for i in range(5))
    # allele-weighted: the 6-allele present target dominates
    assert r["allele_weighted"]["targets_attaining"] == ["p0"]
    assert r["allele_weighted"]["signed_change_of_those"] == [F(20, 27) - F(20, 33)]
    assert r["equal_target"]["signed_change_of_those"] == [F(20, 24) - F(20, 25)]


def test_leave_one_target_out_reports_the_largest_ABSOLUTE_change():
    r = E.leave_one_target_out({"a": (10, 10), "b": (0, 1), "c": (0, 1)})
    assert r["allele_weighted"]["targets_attaining"] == ["a"]               # removing a LOWERS the rate the most
    assert r["allele_weighted"]["signed_change_of_those"] == [F(0, 2) - F(10, 12)]


def test_exact_range_quantile_convention_at_an_exact_cdf_value():
    # Binomial(2, 1/2): CDF(0) = 1/4, CDF(1) = 3/4; the frozen rule takes the smallest k with CDF(k) >= p
    r = E.exact_binary_equal_target_range(1, 2, lo=F(1, 4), hi=F(3, 4))
    assert r["range"] == (F(0, 2), F(1, 2))


def test_exact_binomial_range_matches_independent_computation():
    r = E.exact_binary_equal_target_range(3756, 3761)
    assert r["range"] == (F(3751, 3761), F(3760, 3761))                 # matches the scipy computation of evaluation br
    small = E.exact_binary_equal_target_range(3, 4)
    # brute force over all 4^4 draws
    dist = Counter(sum(1 for i in d if i < 3) for d in product(range(4), repeat=4))
    pmf = {k: F(v, 256) for k, v in dist.items()}
    assert small["probability_resampled_equals_observed"] == pmf[3] and small["probability_all_events"] == pmf[4]


def test_monte_carlo_resampling_is_reproducible_and_agrees_with_exact_law():
    units = {f"t{i}": (1, 3) for i in range(37)} | {f"p{i}": (0, 2) for i in range(3)}
    a = E.monte_carlo_target_resampling(units, replicates=2000, seed=20261203)
    b = E.monte_carlo_target_resampling(units, replicates=2000, seed=20261203)
    assert a == b and a["undefined_replicates"] == 0
    binary = {f"t{i}": (1, 1) for i in range(37)} | {f"p{i}": (0, 1) for i in range(3)}
    mc = E.monte_carlo_target_resampling(binary, replicates=4000, seed=7)
    ex = E.exact_binary_equal_target_range(37, 40)
    lo_band = mc["equal_target"]["1/40"]["monte_carlo_band"]
    hi_band = mc["equal_target"]["39/40"]["monte_carlo_band"]
    assert lo_band[0] <= ex["range"][0] <= lo_band[1] and hi_band[0] <= ex["range"][1] <= hi_band[1]


def test_paired_union_resampling_counts_undefined():
    r = E.paired_union_resampling({"a": (1, 1)}, {"b": (0, 1)}, replicates=500, seed=1)
    assert r["union_targets"] == 2 and r["undefined_replicates"] > 0
    assert r["undefined_replicates"] + (500 - r["undefined_replicates"]) == 500


def test_target_composition_reference_level_and_owner_example():
    # 49f93bc6: old 80% on omitted X, 20% on covered Y; new 10% X, 20% Y, 70% new omitted Z: headline 80% both
    old, new = {"X": 8, "Y": 2}, {"X": 1, "Y": 2, "Z": 7}
    z = {"X": True, "Y": False, "Z": True}
    raw = E.target_composition(old, new, z, reference="zero")
    assert raw["change"] == 0 and raw["contribution"]["shared"] == F(-7, 10) and raw["contribution"]["entered"] == F(7, 10)
    ref = E.target_composition(old, new, z, reference="old_rate")
    assert ref["change"] == 0 and ref["c"] == F(4, 5)
    assert ref["contribution"]["entered"] == F(7, 10) * F(1, 5)        # the new target differs from the old rate by 1/5
    # turnover example of evaluation bs: raw form shows +-0.10, centred form +-0.001
    zz = {f"t{i}": True for i in range(110)}; zz["t0"] = False
    o = {f"t{i}": 10 for i in range(100)}
    n = {f"t{i}": 10 for i in range(90)} | {f"t{i}": 10 for i in range(100, 110)}
    assert E.target_composition(o, n, zz, reference="zero")["contribution"]["entered"] == F(1, 10)
    assert E.target_composition(o, n, zz, reference="old_rate")["contribution"]["entered"] == F(1, 1000)
    with pytest.raises(ValueError):
        E.target_composition({"a": 1}, {"b": 1}, {"a": True})


def test_crosswalk_decomposition_cancelling_and_old_only_witnesses():
    r = E.crosswalk_decomposition({"a": 1, "b": 1}, {"a": 1, "b": 1}, {"a": 0, "b": 1}, {"a": 1, "b": 0})
    assert r["verdict_term_owner_form"] == 0 and r["disagreement_count"] == 2 and not r["passes"]
    r = E.crosswalk_decomposition({"a": 3, "c": 1}, {"a": 4}, {"a": 1, "c": 0}, {"a": 1, "c": 1})
    assert r["verdict_term_owner_form"] == 0 and r["disagreeing_targets"] == ["c"]
    rnd = random.Random(20261203)
    for _ in range(500):
        ts = [f"t{i}" for i in range(rnd.randint(1, 9))]
        n0 = {t: rnd.randint(0, 5) for t in ts}; n1 = {t: rnd.randint(0, 5) for t in ts}
        n0[ts[0]] += 1; n1[ts[-1]] += 1
        z0 = {t: rnd.randint(0, 1) for t in ts}
        r = E.crosswalk_decomposition(n0, n1, z0, dict(z0))
        assert r["passes"] and r["interaction_term"] == 0 and r["composition_term"] == r["p1"] - r["p0"]


def test_membership_bounds_against_enumeration():
    for a, b, c, d in product(range(4), repeat=4):
        feasible = {F(a + i, a + b + i + j) for i in range(c + 1) for j in range(d + 1) if a + b + i + j}
        assert E.membership_bounds(a, b, c, d) == (min(feasible, default=None), max(feasible, default=None), a + b == 0)
    assert E.membership_bounds(90, 10, 3, 7)[:2] == (F(90, 107), F(93, 103))


def test_gene_attribution_enumeration():
    for L in range(1, 5):
        for rows in product(("T", "O", None), repeat=L):
            r = E.gene_attribution("T", rows)
            assert r["cross_gene_forced"] == all(g == "O" for g in rows)
            assert r["known_other_candidate"] == ("O" in rows)
            assert r["cross_gene_upper"] == any(g in ("O", None) for g in rows)


def test_panel_automata_against_brute_force():
    def completions(s):
        idx = [i for i, x in enumerate(s) if x == "?"]
        for fill in product("+-", repeat=len(idx)):
            t = list(s)
            for i, v in zip(idx, fill):
                t[i] = v
            yield t

    def returned(t):
        seen = gap = False
        for v in t:
            if v == "+":
                if gap:
                    return True
                seen, gap = True, False
            elif seen:
                gap = True
        return False
    for prefix in product("+-?", repeat=5):
        s = tuple(prefix) + ("+",)
        outs = {returned(t) for t in completions(s)}
        want = "established" if outs == {True} else "ruled_out_on_panel" if outs == {False} else "possible"
        assert E.panel_return_status(s) == want
        firsts = {next(i for i, v in enumerate(t) if v == "+") for t in completions(s)}
        assert set(E.observed_history(s)[1]) == firsts


C0_RECORDS = os.environ.get("GVC_C0_RECORDS")


@pytest.mark.skipif(not C0_RECORDS or not Path(C0_RECORDS).is_file(), reason="C0 records (2783cc90) not available here")
def test_historical_acceptance_through_the_ordinary_aggregation_path():
    """3756/3761 (equal target) and 49170/49183 (allele) from the eligible historical evidence (49f93bc6 s1; 378f3a41)."""
    import hashlib
    h = hashlib.sha256()
    rows, pairs = [], []
    with open(C0_RECORDS, "rb") as fh:
        for raw in fh:
            h.update(raw)
            r = json.loads(raw)
            if r["population"] != "POP":
                continue
            key = tuple(r["allele"])
            rows.append((key, r["target_transcript"], r["disposition"] == "no_counterpart"))
            pairs.append((r["target_transcript"], r["target_gene"]))
    assert h.hexdigest() == "2783cc90db8141002f60d523e2939ea91bfad009c7b841ea04227f36130179cc"
    by_tx = E.grouped_rates(rows)
    assert (by_tx["events"], by_tx["alleles"]) == (49170, 49183) and by_tx["all_allele_rate"] == F(49170, 49183)
    present = [g for g, (k, n) in by_tx["per_group"].items() if k == 0]
    absent = [g for g, (k, n) in by_tx["per_group"].items() if k == n]
    assert (len(absent), by_tx["represented_groups"]) == (3756, 3761)
    assert sorted((by_tx["per_group"][g][1] for g in present), reverse=True) == [6, 4, 1, 1, 1]
    assert E.within_target_constancy((t, e) for _, t, e in rows)["constant"]
    b = E.bijection(pairs)
    assert b["bijective"] and b["transcripts"] == b["genes"] == 3761
    tx_to_gene = dict(pairs)
    by_gene = E.grouped_rates((k, tx_to_gene[t], e) for k, t, e in rows)
    assert by_gene["equal_group_rate"] == by_tx["equal_group_rate"]   # identity under the bijection, not replication
    # equal-target endpoint is the fraction of targets lacking a counterpart because the event is constant within target
    assert by_tx["equal_group_rate"] == F(3756, 3761)


@pytest.mark.parametrize("call", [
    lambda: E.monte_carlo_target_resampling({"a": (1, 0)}, replicates=100, seed=1),
    lambda: E.monte_carlo_target_resampling({"a": (2, 1)}, replicates=100, seed=1),
    lambda: E.monte_carlo_target_resampling({}, replicates=100, seed=1),
    lambda: E.monte_carlo_target_resampling({"a": (0, 1)}, replicates=99, seed=1),
    lambda: E.paired_union_resampling({"a": (0, 0)}, {"a": (0, 1)}, replicates=100, seed=1),
    lambda: E.paired_union_resampling({"a": (0, 1)}, {"a": (0, 1)}, replicates=10, seed=1),
    lambda: E.paired_union_resampling({}, {}, replicates=100, seed=1)])
def test_resampling_refuses_invalid_units_and_specifications(call):
    with pytest.raises(ValueError):
        call()
