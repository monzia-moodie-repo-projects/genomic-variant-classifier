"""Grouped conformal prediction: the GROUP is the exchangeable unit, and the output is an ASSIGNMENT REGION over the
group's members (from scratch, numpy).

Variant-level conformal treats each variant as the exchangeable unit. When deployment is gene-disjoint, or a clinical
question is posed about a gene or sample set, the exchangeable unit is the GROUP: one calibration score per group, the
rank taken over groups. A group's score is an aggregation A of its members' nonconformity scores, and the calibrated
statement is about the group's JOINT label assignment:

    C_g = { y in [K]^m : A(s_1(y_1), ..., s_m(y_m)) <= q_hat },    P(Y_g in C_g) >= 1 - alpha for a new exchangeable group.

WHAT CHANGED IN SET CD (GROUPED-CONFORMAL-BOUNDARY-1; owner rulings 8c4fbb16 section 8 and b90a0592 sections 18-19)
====================================================================================================================
The previous `predict_group_set` returned, per group, the classes k for which assigning k to EVERY member conforms (the
"common class" diagonal of C_g). That is not the region the coverage statement is about: under the maximum the region is
the product of the members' sets, and under the mean it does not factorize at all (two members with s(B) = 0 and
s(P) = 1 at threshold 0.5: (B,P) and (P,B) conform, (P,P) does not; no product of member sets represents that). It also
cast labels with np.asarray(y, dtype=int) (0.7 became class 0), grouped with pandas groupby (a missing group identity was
dropped), and drew one random stream for the sets and another for the coverage it reported, so the coverage measured
another event than the sets displayed. Now:

* the inputs pass the shared score boundary (scores._validate: finite, in [0, 1], rows summing to one; class_labels:
  integer class indices, never truncated); every observation has a qualified group identity (None, NaN and blank text
  are refused); a prediction group that was a calibration group is refused (it is not a new exchangeable unit);
* `predict_region` returns one GroupRegion per group: `contains(assignment)` for any complete assignment, the EXACT
  coordinate projection (label k at member i is possible iff A(m_1, .., s_i(k), .., m_m) <= q_hat, m_j the member's
  minimum score; a region whose minimum completion fails is EMPTY and every projection is empty), and for a binary class
  axis the exact image of the region under the count of class-1 members (`count_set`, O(m log m));
* `member_sets` exists only for the maximum, the one rule whose region is a product;
* an infinite threshold (rank above the number of calibration groups) is an explicit universal region;
* the predicted regions and the coverage use ONE score realization (one draw of the APS randomization per prediction
  block), so `group_coverage` measures the event the regions display;
* the rank over groups comes from the one rank authority (rank_policy) and is recorded with its policy (`record`).

AGGREGATION RULES
    'max'          A = the largest member score; the region is the product of the members' sets.
    'mean'         A = the mean, computed EXACTLY (rational arithmetic on the binary64 scores), so the threshold, the
                   membership test and the projections agree to the last bit.
    'inverse_cdf'  A = the k-th smallest member score, k = ceil(q * m): the empirical inverse cumulative distribution
                   function at level q (exact); the region needs at least k member scores at or below the threshold.
    'quantile'     the historical numpy.quantile linear interpolation, kept for the replay of historical thresholds. Its
                   binary64 evaluation is not established to be coordinatewise monotone, so its projection and count
                   image are refused rather than reported; `contains` evaluates it exactly as it was.

WHAT THIS DOES NOT ESTABLISH: that the declared groups are the units the deployment population is exchangeable in (the
caller's population and split authorities decide that), or any probability for the assignments inside a region (a region
is set-valued; a joint predictive law is a different object).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from itertools import accumulate
from typing import Any

import numpy as np
import pandas as pd

from .rank_policy import SCALE, as_alpha, rank as _rank
from .scores import (_validate, class_labels, lac_scores_true, lac_scores_all, aps_scores_true, aps_scores_all,
                     SUCCESSOR_TIE_POLICY, require_tie_policy)

RULES = ("max", "mean", "inverse_cdf", "quantile")
EXACT_RULES = ("max", "mean", "inverse_cdf")
SCORES = ("lac", "aps")


def _level(q: Any) -> tuple[Fraction, float]:
    """A quantile level in (0, 1] of at most six decimal places, read through its shortest decimal representation."""
    if isinstance(q, (bool, np.bool_)) or type(q) not in (float, int, np.float64):
        raise ValueError(f"the quantile level is a real number in (0, 1]; got {q!r}")
    if not math.isfinite(q):
        raise ValueError(f"the quantile level must be finite; got {q!r}")
    scaled = Decimal(repr(float(q))) * SCALE
    if scaled != scaled.to_integral_value() or not 0 < int(scaled) <= SCALE:
        raise ValueError(f"the quantile level must lie in (0, 1] with at most six decimal places; got {q!r}")
    return Fraction(int(scaled), SCALE), float(q)


def _ceil(x: Fraction) -> int:
    return -(-x.numerator // x.denominator)


def _aggregate(values, rule: str, level: Fraction | None, level_float: float | None):
    """A group's score under `rule`: a float for max, inverse_cdf and the legacy quantile, an exact Fraction for the mean."""
    if rule == "max":
        return max(float(v) for v in values)
    if rule == "mean":
        return sum((Fraction(float(v)) for v in values), Fraction(0)) / len(values)
    if rule == "inverse_cdf":
        return sorted(float(v) for v in values)[_ceil(level * len(values)) - 1]
    if rule == "quantile":
        return float(np.quantile(np.asarray(values, dtype=float), level_float))
    raise ValueError(f"unknown aggregation rule {rule!r}")


def _group_ids(groups: Any, n: int) -> np.ndarray:
    arr = np.asarray(groups, dtype=object)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"groups must hold one identity per row ({n}); got shape {arr.shape}")
    for v in arr:
        if v is None or isinstance(v, (bool, np.bool_)) or (isinstance(v, (float, np.floating)) and v != v) or (
                isinstance(v, str) and not v.strip()):
            raise ValueError(f"every observation needs a qualified group identity; got {v!r}")
        try:
            hash(v)
        except TypeError as exc:
            raise ValueError(f"a group identity must be hashable; got {v!r}") from exc
    return arr


def _members(groups: np.ndarray) -> dict:
    """{group: row positions}, in first-appearance order; no identity is dropped."""
    out: dict = {}
    for i, g in enumerate(groups.tolist()):
        out.setdefault(g, []).append(i)
    return out


@dataclass(frozen=True)
class GroupRegion:
    """The conformal assignment region of one group (see the module docstring)."""

    group: Any
    rows: tuple
    scores: np.ndarray = field(repr=False)
    threshold: Any                      # float, an exact Fraction (mean) or None (universal region)
    rule: str
    level: Fraction | None = None
    level_float: float | None = None

    def __post_init__(self) -> None:
        s = np.array(self.scores, dtype=float)
        s.setflags(write=False)
        object.__setattr__(self, "scores", s)

    @property
    def state(self) -> str:
        return "universal" if self.threshold is None else "finite"

    @property
    def size(self) -> int:
        return self.scores.shape[0]

    def _a(self, values) -> Any:
        return _aggregate(values, self.rule, self.level, self.level_float)

    def contains(self, assignment) -> bool:
        """Whether one complete assignment (one class index per member, in row order) lies in the region."""
        y = class_labels(assignment, self.size, self.scores.shape[1])
        if self.threshold is None:
            return True
        return bool(self._a(self.scores[np.arange(self.size), y]) <= self.threshold)

    @property
    def is_empty(self) -> bool:
        """No assignment conforms: the minimum completion (each member's smallest score) fails the threshold."""
        if self.threshold is None:
            return False
        return bool(self._a(self.scores.min(axis=1)) > self.threshold)

    def _exact(self, what: str) -> None:
        if self.rule not in EXACT_RULES:
            raise ValueError(f"{what} is refused for the historical 'quantile' rule: its binary64 evaluation is not "
                             "established to be coordinatewise monotone; use 'inverse_cdf'")

    def projection(self) -> np.ndarray:
        """(m, K) boolean: label k is possible for member i in SOME assignment of the region. Exact; an empty region
        projects to all False."""
        self._exact("the projection")
        m, K = self.scores.shape
        if self.threshold is None:
            out = np.ones((m, K), dtype=bool)
        elif self.is_empty:
            out = np.zeros((m, K), dtype=bool)
        elif self.rule == "max":
            out = self.scores <= self.threshold
        elif self.rule == "mean":
            minima = [Fraction(float(v)) for v in self.scores.min(axis=1)]
            total, budget = sum(minima, Fraction(0)), m * self.threshold
            out = np.array([[total - minima[i] + Fraction(float(s)) <= budget for s in self.scores[i]]
                            for i in range(m)], dtype=bool)
        else:                                                         # inverse_cdf: at least k scores <= threshold
            k = _ceil(self.level * m)
            low = self.scores.min(axis=1) <= self.threshold
            base = int(low.sum())
            out = (base - low.astype(int))[:, None] + (self.scores <= self.threshold).astype(int) >= k
        out = np.array(out, dtype=bool)
        out.setflags(write=False)
        return out

    def member_sets(self) -> np.ndarray:
        """The per-member sets whose product IS the region: defined for the maximum only."""
        if self.rule != "max":
            raise ValueError(f"the {self.rule!r} region does not factorize into member sets; use contains(), "
                             "projection() or count_set()")
        return self.projection()

    def count_set(self) -> tuple:
        """For a binary class axis, the exact set of class-1 member counts sum_i 1{y_i = 1} over the region. Class 1
        is column 1 of the fitted class axis (a caller-verified class order)."""
        self._exact("the count image")
        m, K = self.scores.shape
        if K != 2:
            raise ValueError(f"the count image needs a binary class axis; this region has {K} classes")
        if self.threshold is None:
            return tuple(range(m + 1))
        if self.is_empty:
            return ()
        q = self.threshold
        a, b = self.scores[:, 0], self.scores[:, 1]
        if self.rule == "max":
            lo, hi = int((a > q).sum()), int((b <= q).sum())
            return tuple(range(lo, hi + 1))
        if self.rule == "mean":
            base = sum((Fraction(float(v)) for v in a), Fraction(0))
            deltas = sorted(Fraction(float(y)) - Fraction(float(x)) for x, y in zip(a, b))
            budget = m * q
        else:
            k = _ceil(self.level * m)
            base, budget = int((a > q).sum()), m - k
            deltas = sorted(int(y > q) - int(x > q) for x, y in zip(a, b))
        return tuple(r for r, cost in enumerate(accumulate(deltas, initial=base)) if cost <= budget)


class GroupedConformalClassifier:
    """Group-level split conformal over a probability model; the output is an assignment region per group.

    score: 'lac' | 'aps'.  group_agg: one of RULES.  q: the level of 'inverse_cdf' and of the legacy 'quantile'.
    alpha: any alpha the rank authority accepts (rank_policy.as_alpha).  tie_policy: APS ties (scores.TIE_POLICIES).
    """

    def __init__(self, alpha=0.1, score: str = "aps", group_agg: str = "max", q: float = 0.9,
                 randomize: bool = True, seed: int = 0, tie_policy: str = SUCCESSOR_TIE_POLICY):
        self.alpha_policy_ = as_alpha(alpha)
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}; got {score!r}")
        if group_agg not in RULES:
            raise ValueError(f"unknown aggregator {group_agg!r}; one of {RULES}")
        self.level_, self.level_float_ = _level(q) if group_agg in ("inverse_cdf", "quantile") else (None, None)
        if type(seed) is not int:
            raise ValueError("seed must be an int")
        self.alpha, self.score, self.group_agg, self.q = alpha, score, group_agg, q
        self.randomize, self.seed, self.tie_policy = bool(randomize), seed, require_tie_policy(tie_policy)
        self._reset()

    def _reset(self) -> None:
        self.q_hat_: float | None = None
        self.threshold_ = None
        self.state_: str | None = None
        self.rank_: int | None = None
        self.K_: int | None = None
        self.classes_: tuple | None = None
        self.n_groups_cal_: int | None = None
        self.calibration_groups_: frozenset = frozenset()

    # ------------------------------------------------------------------------------------------------------- scores
    def _scores_all(self, P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Every class's nonconformity score from ONE realization of the per-row randomization."""
        if self.score == "lac":
            return lac_scores_all(P)
        u = rng.uniform(size=P.shape[0]) if self.randomize else None
        return aps_scores_all(P, u=u, randomize=self.randomize, tie_policy=self.tie_policy)

    def _true(self, P: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.score == "lac":
            return lac_scores_true(P, y)
        u = rng.uniform(size=len(y)) if self.randomize else None
        return aps_scores_true(P, y, u=u, randomize=self.randomize, tie_policy=self.tie_policy)

    def _classes(self, classes: Any, K: int) -> tuple:
        if classes is None:
            return tuple(range(K))
        out = tuple(classes)
        if len(out) != K or len(set(out)) != K or any(c is None for c in out):
            raise ValueError(f"classes must name the {K} columns once each, in column order; got {classes!r}")
        return out

    # ---------------------------------------------------------------------------------------------------------- fit
    def fit(self, P_cal: np.ndarray, y_cal: np.ndarray, groups_cal: np.ndarray, *, classes: Any = None):
        """Calibrate at the GROUP level: one aggregated true-label score per calibration group, the rank over groups.
        A failed fit leaves no fitted state."""
        self._reset()
        P = _validate(P_cal)
        n, K = P.shape
        if n == 0:
            raise ValueError("empty calibration set")
        y = class_labels(y_cal, n, K)
        groups = _group_ids(groups_cal, n)
        names = self._classes(classes, K)
        s = self._true(P, y, np.random.default_rng(self.seed))
        members = _members(groups)
        group_scores = sorted(_aggregate(s[idx], self.group_agg, self.level_, self.level_float_)
                              for idx in members.values())
        G = len(group_scores)
        k = _rank(G, self.alpha_policy_)
        threshold = None if k > G else group_scores[k - 1]
        self.K_, self.classes_, self.n_groups_cal_, self.rank_ = K, names, G, k
        self.calibration_groups_ = frozenset(members)
        self.threshold_, self.state_ = threshold, ("universal" if threshold is None else "finite")
        self.q_hat_ = np.inf if threshold is None else float(threshold)
        return self

    def record(self) -> dict:
        """What the fitted threshold rests on: the unit, the rank actually used and its policy."""
        if self.state_ is None:
            raise RuntimeError("call fit() first")
        return {"unit": "group", "calibration_groups": self.n_groups_cal_, "rank": self.rank_,
                "alpha": self.alpha_policy_.record(), "aggregation": self.group_agg,
                "level": (None if self.level_ is None else str(self.level_)), "score": self.score,
                "tie_policy": self.tie_policy, "state": self.state_,
                "threshold": (None if self.threshold_ is None else float(self.threshold_)),
                "threshold_exact": (None if self.threshold_ is None else str(Fraction(self.threshold_)))}

    # -------------------------------------------------------------------------------------------------- prediction
    def _block(self, P_test, groups_test, classes) -> tuple[np.ndarray, dict]:
        if self.state_ is None:
            raise RuntimeError("call fit() first")
        P = _validate(P_test)
        if P.shape[1] != self.K_:
            raise ValueError(f"P_test has {P.shape[1]} columns; the classifier was fitted on {self.K_} classes")
        if classes is not None and self._classes(classes, self.K_) != self.classes_:
            raise ValueError(f"the class axis {tuple(classes)!r} is not the fitted one {self.classes_!r}")
        groups = _group_ids(groups_test, P.shape[0])
        members = _members(groups)
        seen = [g for g in members if g in self.calibration_groups_]
        if seen:
            raise ValueError(f"{len(seen)} prediction group(s) were calibration groups (e.g. {seen[0]!r}); a calibration "
                             "group is not a new exchangeable unit")
        return self._scores_all(P, np.random.default_rng(self.seed + 1)), members

    def _regions(self, S: np.ndarray, members: dict) -> dict:
        return {g: GroupRegion(g, tuple(idx), S[idx], self.threshold_, self.group_agg, self.level_, self.level_float_)
                for g, idx in members.items()}

    def predict_region(self, P_test: np.ndarray, groups_test: np.ndarray, *, classes: Any = None) -> dict:
        """{group: GroupRegion} for every prediction group, from one realization of the scores."""
        S, members = self._block(P_test, groups_test, classes)
        return self._regions(S, members)

    def group_true_score(self, P_test: np.ndarray, y_test: np.ndarray, groups_test: np.ndarray) -> pd.Series:
        """The aggregated TRUE-assignment score per group, from the same realization as predict_region (as float, for
        display; coverage is decided exactly by GroupRegion.contains)."""
        S, members = self._block(P_test, groups_test, None)
        y = class_labels(y_test, S.shape[0], S.shape[1])
        s = S[np.arange(len(y)), y]
        return pd.Series({g: float(_aggregate(s[idx], self.group_agg, self.level_, self.level_float_))
                          for g, idx in members.items()}, dtype=float)

    def group_coverage(self, P_test: np.ndarray, y_test: np.ndarray, groups_test: np.ndarray) -> float:
        """Empirical group-level coverage: the fraction of prediction groups whose region contains the group's true
        assignment. Should be >= 1 - alpha under exchangeability of groups."""
        S, members = self._block(P_test, groups_test, None)
        y = class_labels(y_test, S.shape[0], S.shape[1])
        regions = self._regions(S, members)
        return float(np.mean([r.contains(y[list(r.rows)]) for r in regions.values()]))
