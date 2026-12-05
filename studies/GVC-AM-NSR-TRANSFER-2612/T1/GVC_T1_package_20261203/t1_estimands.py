"""Estimands of study GVC-AM-NSR-TRANSFER-2612 (T1): exact census arithmetic and the declared sensitivity analyses.
Author: Monzia Moodie.

Every rate is an exact fraction of integer counts (fractions.Fraction); a zero denominator gives None ("undefined"), never 0.
Rulings implemented: 9262298a (nested flow S >= G >= N >= C and its product identity), 403b48c9 (membership identification
bounds), 49f93bc6 (grouped rates, target composition, cross-gene attribution, R3 panel automata), 378f3a41 (per-target
crosswalk disagreement check, concentration diagnostic), the 12:57 ruling of 2026-12-03 (reporting order: exact primary,
leave-one-target-out first sensitivity, uniform target resampling secondary), evaluation br R1-R4 and evaluation bs section 3
(declared reference level for attributions). Inputs are qualified memberships; parsing, identity and authorization belong to
the study entry point. Nothing here reads a December row.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

SCHEMA = "gvc.transfer.estimands/1"


def fraction(events: int, population: int) -> Fraction | None:
    """Exact rate; None when the population is empty (an undefined rate stays visible as None)."""
    for v in (events, population):
        if type(v) is not int or v < 0:
            raise ValueError("counts are nonnegative integers")
    if events > population:
        raise ValueError("events exceed the population")
    return Fraction(events, population) if population else None


def rate(events: int, population: int) -> dict:
    """A reported rate keeps its integer numerator and denominator (a Fraction alone would reduce 4/8 to 1/2)."""
    return {"events": events, "population": population, "rate": fraction(events, population)}


def as_text(x: Fraction | None) -> str | None:
    """Serialise an exact rate as 'numerator/denominator' (no float ever reaches a record)."""
    return None if x is None else f"{x.numerator}/{x.denominator}"


# --------------------------------------------------------------------------------------------------- nested flow (9262298a)
@dataclass(frozen=True)
class CensusFlow:
    """S: eligible nuclear alleles with score-free legacy allele support; G: S with a chosen target and a matching reference
    base; N: G adjudicated no_source_row; C: N with no_counterpart."""

    supported: int
    target_and_reference: int
    no_source: int
    no_counterpart: int

    def __post_init__(self):
        counts = (self.supported, self.target_and_reference, self.no_source, self.no_counterpart)
        if any(type(v) is not int or v < 0 for v in counts):
            raise ValueError("expected nonnegative integer counts")
        if any(parent < child for parent, child in zip(counts, counts[1:])):
            raise ValueError("child population exceeds its parent")

    def endpoints(self) -> dict:
        s, g, n, c = self.supported, self.target_and_reference, self.no_source, self.no_counterpart
        out = {"target_and_reference_given_support": rate(g, s),
               "no_source_given_target_and_reference": rate(n, g),
               "no_counterpart_given_no_source": rate(c, n),              # primary explanatory fraction C/N
               "no_source_given_support": rate(n, s),                     # absence burden N/S
               "no_counterpart_given_support": rate(c, s),                # attributable burden C/S
               "counterpart_but_no_row_given_support": rate(n - c, s)}
        if s and g and n:                                                 # the exact product identity, verified
            if out["no_counterpart_given_support"]["rate"] != (out["target_and_reference_given_support"]["rate"]
                                                               * out["no_source_given_target_and_reference"]["rate"]
                                                               * out["no_counterpart_given_no_source"]["rate"]):
                raise AssertionError("C/S != (G/S)(N/G)(C/N)")
        return out


# ------------------------------------------------------------------------------------------------- R5 weighting (49f93bc6)
def grouped_rates(rows: Iterable[tuple]) -> dict:
    """One row per denominator allele: (allele_key, group_or_None, event: bool). Unmapped alleles are supplied and counted."""
    keys, counts, hits, total_hits = set(), Counter(), Counter(), 0
    for key, group, event in rows:
        if key is None or key in keys or type(event) is not bool:
            raise ValueError("invalid key, duplicate allele, or nonboolean event")
        keys.add(key)
        total_hits += int(event)
        if group is not None:
            counts[group] += 1
            hits[group] += int(event)
    total, mapped, mapped_hits = len(keys), sum(counts.values()), sum(hits.values())
    macro = (sum((Fraction(hits[g], counts[g]) for g in counts), Fraction(0)) / len(counts)) if counts else None
    return {"alleles": total, "events": total_hits, "mapped_alleles": mapped, "mapped_events": mapped_hits,
            "unmapped_alleles": total - mapped, "unmapped_events": total_hits - mapped_hits,
            "represented_groups": len(counts),
            "all_allele_rate": fraction(total_hits, total), "mapped_allele_rate": fraction(mapped_hits, mapped),
            "equal_group_rate": macro, "per_group": {g: (hits[g], counts[g]) for g in sorted(counts)}}


def bijection(pairs: Iterable[tuple[str, str]]) -> dict:
    """Transcript-gene cardinalities on the endpoint population: both directions must be one-to-one for the
    equal-transcript and equal-gene estimates to be one quantity (an identity check, not two replications)."""
    t2g, g2t = {}, {}
    for t, g in pairs:
        t2g.setdefault(t, set()).add(g)
        g2t.setdefault(g, set()).add(t)
    return {"transcripts": len(t2g), "genes": len(g2t),
            "transcripts_with_several_genes": sorted(t for t, v in t2g.items() if len(v) > 1),
            "genes_with_several_transcripts": sorted(g for g, v in g2t.items() if len(v) > 1),
            "bijective": all(len(v) == 1 for v in t2g.values()) and all(len(v) == 1 for v in g2t.values())}


def within_target_constancy(rows: Iterable[tuple[str, bool]]) -> dict:
    """(target, event) per allele: targets whose alleles disagree on the event (a mixed target is a diagnostic)."""
    seen: dict[str, set] = {}
    for t, e in rows:
        seen.setdefault(t, set()).add(e)
    mixed = sorted(t for t, v in seen.items() if len(v) > 1)
    return {"targets": len(seen), "mixed_targets": mixed, "constant": not mixed}


# ----------------------------------------------------- concentration and leave-one-target-out (378f3a41; 12:57; br R2)
def effective_weighted_targets(counts: Mapping[str, int]) -> Fraction | None:
    """(sum n)^2 / sum n^2: how concentrated an allele-weighted result is across targets. Not an effective sample size."""
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("nonnegative integer counts")
    s1, s2 = sum(counts.values()), sum(n * n for n in counts.values())
    return Fraction(s1 * s1, s2) if s2 else None


def check_target_units(units: Mapping[str, tuple[int, int]]) -> None:
    """Every target unit is (events, alleles) with integer 0 <= events <= alleles and alleles > 0."""
    for t, (e, n) in units.items():
        if type(e) is not int or type(n) is not int or not 0 <= e <= n or n == 0:
            raise ValueError(f"target {t}: expected 0 <= events <= alleles, alleles > 0")


def leave_one_target_out(units: Mapping[str, tuple[int, int]]) -> dict:
    """units: target -> (events, alleles). For both endpoints (allele-weighted ratio of sums; equal-target mean of target
    fractions) every leave-one-out value is exact; the largest absolute change is reported with the SET of targets attaining
    it (ties are exact, never broken by floating point)."""
    check_target_units(units)
    E, N, T = sum(e for e, _ in units.values()), sum(n for _, n in units.values()), len(units)
    base_a = fraction(E, N)
    fr = {t: Fraction(e, n) for t, (e, n) in units.items()}
    base_t = (sum(fr.values(), Fraction(0)) / T) if T else None
    out = {}
    for name, base, value in (
            ("allele_weighted", base_a, lambda t: fraction(E - units[t][0], N - units[t][1])),
            ("equal_target", base_t, lambda t: (sum(fr.values(), Fraction(0)) - fr[t]) / (T - 1) if T > 1 else None)):
        deltas = {}
        undefined = []
        for t in sorted(units):
            v = value(t)
            if v is None or base is None:
                undefined.append(t)
            else:
                deltas[t] = v - base
        big = max((abs(d) for d in deltas.values()), default=None)
        out[name] = {"base": base, "largest_absolute_change": big,
                     "targets_attaining": sorted(t for t, d in deltas.items() if abs(d) == big) if big is not None else [],
                     "signed_change_of_those": sorted({deltas[t] for t, d in deltas.items() if abs(d) == big}),
                     "undefined_leave_outs": undefined}
    return out


# ------------------------------------------------------------- secondary sensitivity: uniform target resampling (12:57)
def quantile_rule(p: Fraction, m: int) -> int:
    """Frozen quantile convention: the smallest order statistic index k (1-based) with k/m >= p (inverse CDF, type 1)."""
    if not 0 < p < 1 or m < 1:
        raise ValueError("p in (0,1), m >= 1")
    k = -(-p.numerator * m // p.denominator)        # ceil(p*m) exactly
    return max(1, k)


def exact_binary_equal_target_range(event_targets: int, targets: int, lo=Fraction(1, 40), hi=Fraction(39, 40)) -> dict:
    """Equal-target endpoint whose target fractions are all 0 or 1 (counterpart absence is constant within a target):
    drawing `targets` targets uniformly with replacement gives K ~ Binomial(targets, event_targets/targets) event draws and
    the resampled mean is K/targets EXACTLY -- the range is computed from the binomial law with exact rationals, no Monte
    Carlo error, no seed (evaluation br R1)."""
    if type(event_targets) is not int or type(targets) is not int or not 0 <= event_targets <= targets or targets == 0:
        raise ValueError("0 <= event_targets <= targets, targets > 0")
    m, q = targets, Fraction(event_targets, targets)
    from math import comb
    pmf = [comb(m, k) * q ** k * (1 - q) ** (m - k) for k in range(m + 1)]
    cdf, acc = [], Fraction(0)
    for v in pmf:
        acc += v
        cdf.append(acc)

    def inv(p):
        return next(k for k, c in enumerate(cdf) if c >= p)
    k_lo, k_hi = inv(lo), inv(hi)
    return {"law": f"Binomial({m}, {event_targets}/{m}) / {m}", "range": (Fraction(k_lo, m), Fraction(k_hi, m)),
            "probability_resampled_equals_observed": pmf[event_targets], "probability_all_events": pmf[m],
            "probability_no_events": pmf[0], "quantile_convention": "smallest k with CDF(k) >= p",
            "levels": (lo, hi)}


def monte_carlo_target_resampling(units: Mapping[str, tuple[int, int]], *, replicates: int, seed: int,
                                  lo=Fraction(1, 40), hi=Fraction(39, 40)) -> dict:
    """Allele-weighted (ratio of summed events to summed alleles) and equal-target (mean of target fractions) statistics
    over uniform draws of whole targets with replacement. numpy PCG64 generator, declared seed and replicate count; every
    replicate statistic is exact (Fraction); quantiles by the frozen inverse-CDF rule; the Monte Carlo uncertainty of each
    reported quantile is the order-statistic band (k +/- 2 sqrt(B p (1-p))), reported beside it.
    Exact and fast: a draw is reduced to integer counts per target (numpy, int64); the allele-weighted statistic is
    Fraction(sum of counts x events, sum of counts x alleles); the equal-target statistic groups targets by their distinct
    exact fraction, so each replicate adds one Fraction per distinct value instead of one per drawn target."""
    import numpy as np
    if type(replicates) is not int or replicates < 100 or type(seed) is not int:
        raise ValueError("replicates >= 100 (int), integer seed")
    check_target_units(units)
    if not units:
        raise ValueError("no target to resample")
    names = sorted(units)
    ev = np.array([units[t][0] for t in names], dtype=np.int64)
    al = np.array([units[t][1] for t in names], dtype=np.int64)
    values = sorted({Fraction(units[t][0], units[t][1]) for t in names})
    position = {v: i for i, v in enumerate(values)}
    vindex = np.array([position[Fraction(units[t][0], units[t][1])] for t in names], dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    m = len(names)
    a_stats, t_stats, undefined = [], [], 0
    for _ in range(replicates):
        idx = rng.integers(0, m, size=m)
        counts = np.bincount(idx, minlength=m)
        E = int(counts @ ev)
        N = int(counts @ al)
        if N == 0:
            undefined += 1
            continue
        a_stats.append(Fraction(E, N))
        per_value = np.zeros(len(values), dtype=np.int64)
        np.add.at(per_value, vindex, counts)
        t_stats.append(sum((int(c) * v for c, v in zip(per_value, values) if c), Fraction(0)) / m)

    def summarize(stats):
        if not stats:
            return None
        s = sorted(stats)
        B = len(s)
        res = {}
        for p in (lo, hi):
            k = quantile_rule(p, B)
            half = int(2 * (B * float(p) * (1 - float(p))) ** 0.5) + 1
            res[as_text(p)] = {"value": s[k - 1], "order_statistic": k,
                               "monte_carlo_band": (s[max(0, k - 1 - half)], s[min(B - 1, k - 1 + half)])}
        return res
    return {"generator": "numpy.random.PCG64", "seed": seed, "replicates": replicates, "undefined_replicates": undefined,
            "allele_weighted": summarize(a_stats), "equal_target": summarize(t_stats),
            "quantile_convention": "smallest order statistic k with k/B >= p"}


def paired_union_resampling(old: Mapping[str, tuple[int, int]], new: Mapping[str, tuple[int, int]], *, replicates: int,
                            seed: int) -> dict:
    """Old-to-new contrast with shared target identity preserved (evaluation br R3): the unit is a target of the UNION,
    carrying (e0, n0, e1, n1) with zeros where absent; each draw computes both allele-weighted rates and their difference from
    the same multiset; a replicate with a zero denominator on either side is counted as undefined, never dropped silently.
    Sums are exact integer dot products of the draw's per-target counts (numpy, int64)."""
    import numpy as np
    if type(replicates) is not int or replicates < 100 or type(seed) is not int:
        raise ValueError("replicates >= 100 (int), integer seed")
    check_target_units(old)
    check_target_units(new)
    union = sorted(set(old) | set(new))
    if not union:
        raise ValueError("no target to resample")
    rows = np.array([(old.get(t, (0, 0)) + new.get(t, (0, 0))) for t in union], dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    diffs, undefined = [], 0
    for _ in range(replicates):
        idx = rng.integers(0, len(union), size=len(union))
        e0, n0, e1, n1 = (int(x) for x in np.bincount(idx, minlength=len(union)) @ rows)
        if n0 == 0 or n1 == 0:
            undefined += 1
            continue
        diffs.append(Fraction(e1, n1) - Fraction(e0, n0))
    diffs.sort()
    B = len(diffs)
    q = {as_text(p): diffs[quantile_rule(p, B) - 1] for p in (Fraction(1, 40), Fraction(39, 40))} if B else None
    return {"union_targets": len(union), "replicates": replicates, "undefined_replicates": undefined, "quantiles": q,
            "generator": "numpy.random.PCG64", "seed": seed}


# ------------------------------------------------- target composition with a declared reference level (49f93bc6; bs s3)
def target_composition(old: Mapping[str, int], new: Mapping[str, int], z: Mapping[str, bool], *,
                       reference: str = "old_rate") -> dict:
    """p_new - p_old = sum_t (w_new,t - w_old,t)(z_t - c) for every constant c, because the weight changes sum to zero.
    The total is invariant; per-target and per-group contributions are not, so the reference level is DECLARED:
    'old_rate' (c = p_old, the frozen T1 choice: a target contributes only if its weight changed AND its verdict differs from
    the reference rate) or 'zero' (c = 0, the raw form). Turnover masses are reported as composition descriptors."""
    for counts in (old, new):
        if any(type(n) is not int or n <= 0 for n in counts.values()):
            raise ValueError("expected positive integer target counts")
    n_old, n_new = sum(old.values()), sum(new.values())
    if not n_old or not n_new:
        return None
    targets = sorted(old.keys() | new.keys())
    for t in targets:
        if type(z.get(t)) is not bool:
            raise ValueError(f"missing or invalid crosswalk verdict for {t}")
    p_old = sum((Fraction(old[t], n_old) for t in old if z[t]), Fraction(0))
    p_new = sum((Fraction(new[t], n_new) for t in new if z[t]), Fraction(0))
    c = {"old_rate": p_old, "zero": Fraction(0)}[reference]
    parts = {"shared": Fraction(0), "entered": Fraction(0), "exited": Fraction(0)}
    mass = {"shared": [0, 0], "entered": [0, 0], "exited": [0, 0]}
    count = Counter()
    per_target = {}
    for t in targets:
        w0, w1 = Fraction(old.get(t, 0), n_old), Fraction(new.get(t, 0), n_new)
        cat = "shared" if t in old and t in new else "entered" if t in new else "exited"
        contrib = (w1 - w0) * (int(z[t]) - c)
        parts[cat] += contrib
        per_target[t] = contrib
        mass[cat][0] += old.get(t, 0)
        mass[cat][1] += new.get(t, 0)
        count[cat] += 1
    if sum(parts.values()) != p_new - p_old:
        raise AssertionError("group contributions do not sum to the observed change")
    return {"reference_level": reference, "c": c, "p_old": p_old, "p_new": p_new, "change": p_new - p_old,
            "contribution": parts, "targets": dict(count),
            "allele_mass_old_new": {k: tuple(v) for k, v in mass.items()},
            "turnover_mass": {"entered_share_of_new": Fraction(mass["entered"][1], n_new),
                              "exited_share_of_old": Fraction(mass["exited"][0], n_old)},
            "per_target": per_target}


def crosswalk_decomposition(n0: Mapping[str, int], n1: Mapping[str, int], z0: Mapping[str, int],
                            z1: Mapping[str, int]) -> dict:
    """Owner form (378f3a41): p1 - p0 = sum (w1 - w0) z0 + sum w1 (z1 - z0), verdicts resolved on the UNION; plus the
    three-term form (br R4): sum dw z0 + sum w0 dz + sum dw dz. With zero per-target disagreements every convention gives
    the composition term p1 - p0. Reports the disagreement count, the disagreeing targets and both signed components."""
    union = sorted(set(n0) | set(n1))
    missing = [t for t in union if t not in z0 or t not in z1]
    if missing:
        raise ValueError(f"verdict missing on the union for {missing[:5]}")
    N0, N1 = sum(n0.values()), sum(n1.values())
    if not N0 or not N1:
        raise ValueError("an empty population has no rate")
    w0 = {t: Fraction(n0.get(t, 0), N0) for t in union}
    w1 = {t: Fraction(n1.get(t, 0), N1) for t in union}
    p0 = sum(w0[t] * z0[t] for t in union)
    p1 = sum(w1[t] * z1[t] for t in union)
    comp = sum((w1[t] - w0[t]) * z0[t] for t in union)
    verdict_new_w = sum(w1[t] * (z1[t] - z0[t]) for t in union)
    verdict_old_w = sum(w0[t] * (z1[t] - z0[t]) for t in union)
    inter = sum((w1[t] - w0[t]) * (z1[t] - z0[t]) for t in union)
    dis = sorted(t for t in union if z1[t] != z0[t])
    if not (p1 - p0 == comp + verdict_new_w == comp + verdict_old_w + inter):
        raise AssertionError("decomposition identity failed")
    return {"p0": p0, "p1": p1, "composition_term": comp, "verdict_term_owner_form": verdict_new_w,
            "verdict_term_old_weights": verdict_old_w, "interaction_term": inter,
            "disagreement_count": len(dis), "disagreeing_targets": dis, "passes": not dis}


# --------------------------------------------------------------------------- unresolved membership (403b48c9 section 4)
def membership_bounds(events: int, others: int, possible_events: int, possible_others: int):
    """Identification bounds over all optional inclusions of possible members (each with a known binary event):
    [a/(a+b+d), (a+c)/(a+b+c)]; returns (lower, upper, empty_population_feasible)."""
    counts = events, others, possible_events, possible_others
    if any(type(v) is not int or v < 0 for v in counts):
        raise ValueError("expected four nonnegative integer counts")
    certain = events + others
    if certain + possible_events + possible_others == 0:
        return None, None, True
    lower_den, upper_den = certain + possible_others, certain + possible_events
    lower = Fraction(events, lower_den) if lower_den else Fraction(1)
    upper = Fraction(events + possible_events, upper_den) if upper_den else Fraction(0)
    return lower, upper, certain == 0


# --------------------------------------------------------------------- cross-gene attribution (49f93bc6 section 3)
def gene_attribution(target_gene: str, candidate_genes: Iterable) -> dict:
    """One allele, its complete exact-allele candidate rows with reconciled (unversioned) gene IDs (None = unresolved)."""
    if not isinstance(target_gene, str) or not target_gene:
        raise ValueError("resolved target gene required")
    rows = tuple(candidate_genes)
    if not rows:
        raise ValueError("no candidate row; use the upstream disposition")
    if any(g is not None and (not isinstance(g, str) or not g) for g in rows):
        raise ValueError("invalid candidate gene identity")
    same, unknown = rows.count(target_gene), rows.count(None)
    other = len(rows) - same - unknown
    return {"same_rows": same, "other_rows": other, "unresolved_rows": unknown,
            "cross_gene_forced": other == len(rows), "known_other_candidate": other > 0,
            "cross_gene_upper": other + unknown > 0}


# ---------------------------------------------------------------------------------------- R3 panel (49f93bc6 s2, s4)
def observed_history(states) -> tuple[int, tuple[int, ...]]:
    """'+' definite presence, '-' qualified absence, '?' unevaluable; December-positive (last '+'). Returns the first
    definite positive index and the feasible first-presence indices (unknown months before it, then it)."""
    states = tuple(states)
    if not states or states[-1] != "+" or set(states) - {"+", "-", "?"}:
        raise ValueError("expected a December-positive history on the fixed grid")
    first = states.index("+")
    return first, tuple(i for i in range(first) if states[i] == "?") + (first,)


def panel_return_status(states, months: int = 6) -> str:
    """Exact reappearance classification over every completion of unknown months: established / possible /
    ruled_out_on_panel."""
    states = tuple(states)
    if len(states) != months or states[-1] != "+" or set(states) - set("+-?"):
        raise ValueError("expected a December-positive panel history of the declared length")
    possibilities = {(False, False, False)}
    for observation in states:
        successors = set()
        for seen, gap, returned in possibilities:
            for value in ("+-" if observation == "?" else observation):
                if value == "+":
                    successors.add((True, False, returned or gap))
                else:
                    successors.add((seen, seen or gap, returned))
        possibilities = successors
    outcomes = {r for _, _, r in possibilities}
    return "established" if outcomes == {True} else "ruled_out_on_panel" if outcomes == {False} else "possible"
