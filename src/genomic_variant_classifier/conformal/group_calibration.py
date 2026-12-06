"""Group-aware conformal calibration: the calibration unit is a declared biological group, not a row (set cd).

Owner rulings 0f7f6db1 (section 30) and 9e4b64f3 (2026-12-06) repair CONFORMAL-CALIBRATION-UNIT-MISMATCH-1: the scientific
calibration path subdivided by gene but ranked calibration ROWS, so two genes of 100 rows sharing one score took rank 181
of 200 and covered a new gene with probability 2/3. A group, its members and the coverage target are now declared, and
the numerical method is named for the target it serves. Three properties are kept apart (ruling 9e4b64f3, section 20):
the biological grouping (which outer unit is exchangeable), the sampling target (which coverage event is claimed) and the
calibration method (how the threshold is computed). No method or target is a default.

METHODS AND THEIR TARGETS (a group g has n_g eligible members with scores s_gi; G calibration groups)

    group-hcp-member-v1         new_group_uniform_member: P(a uniformly chosen member of a new group is covered)
                                >= 1 - alpha. Hierarchical conformal prediction (Lee, Barber and Willett,
                                arXiv:2306.06342, Theorem 1): every member weighted 1/n_g, one unit of mass at +inf,
                                q = inf{q : M(q) >= (G + 1)(1 - alpha)} with M(q) = sum_g #{i : s_gi <= q} / n_g.
                                The preferred method for this target. No integer rank exists; the exact masses are
                                reported instead.
    group-random-member-v1      new_group_uniform_member, the independent reference comparator: one member per group
                                selected from the membership alone (select_members, recorded), ordinary rank over G.
    group-max-v1                new_group_all_members: P(every member of a new group is covered) >= 1 - alpha; the
                                group score is max_i s_gi; ordinary rank over G. HCP is never wider (ruling 9e4b64f3,
                                section 10.1).
    group-fraction-v1           new_group_member_fraction: P(V_new >= 1 - beta) >= 1 - alpha, V the covered fraction;
                                the group score is the ceil((1 - beta) n_g)-th smallest score, computed exactly;
                                beta = 0 is the maximum.
    group-class-bearing-hcp-v1  class_bearing_group_uniform_class_member (class k): a new group that contains class k,
                                then a uniformly chosen class-k member; class-k members weighted 1/n_gk over the
                                class-bearing groups, one unit at +inf.
    group-member-conditional-class-cap-v1
                                new_group_uniform_member_given_class (class k): a new group, a uniformly chosen member,
                                conditional on its class being k; class-k members weighted 1/n_g (the WHOLE group's
                                size), one unit at +inf bounding the unknown test-class mass (the ruling's weighted
                                leave-one-group-out argument, section 16.1).
    group-random-member-mondrian-v1
                                new_group_uniform_member_given_class (class k), the comparator: one member per group
                                selected BEFORE its class is looked at, then the class-k selections ranked.

The two class targets are different estimands: in the ruling's exact eleven-group counterexample one procedure covers the
first at 10/11 and the second at 1/11 (section 14), so no result names one as the other.

ALPHA AND ARITHMETIC. alpha is an exact declared or derived allocation (rank_policy.DecimalAlpha or DerivedAlpha; a
legacy binary64 alpha is refused here). Integer ranks come from the one rank authority (rank_policy.rank). HCP masses are
exact rationals summed by group-size bucket, sum over sizes n of (count of covered scores in groups of size n) / n, so the
number of rational terms is the number of distinct group sizes; the threshold is found by binary search over the observed
scores and both its sufficiency and the insufficiency of its predecessor are checked exactly. Scores and thresholds are
binary64 values of the score authority (LAC here), compared exactly; nothing is rounded.

VALIDITY. Each guarantee is marginal over the calibration groups and the new group and needs the declared groups to be
exchangeable as whole objects (identity disjointness alone does not establish it). HCP's guarantee for a uniformly chosen
member needs group exchangeability only, not exchangeability within a group. None of these is a calibration-conditional
statement (see training_conditional_rank) and none is a batch statement over several new groups.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from .rank_policy import _DECIMAL_TEXT, DecimalAlpha, DerivedAlpha, as_alpha, rank as _rank

logger = logging.getLogger(__name__)

__all__ = [
    "HCP", "RANDOM_MEMBER", "MAX", "FRACTION", "CLASS_BEARING", "CLASS_MEMBER_CAP", "RANDOM_MEMBER_CLASS",
    "ROW_HISTORICAL", "METHODS", "METHOD_TARGET", "SAMPLING_TARGETS", "CLASS_METHODS", "SELECTION_POLICY",
    "GroupFrame", "SelectionManifest", "GroupThreshold", "exact_alpha", "exact_beta", "select_members",
    "calibrate_groups", "coverage_profile", "class_coverage", "training_conditional_rank",
]

ROW_HISTORICAL = "row-historical-replay-v1"
HCP = "group-hcp-member-v1"
RANDOM_MEMBER = "group-random-member-v1"
MAX = "group-max-v1"
FRACTION = "group-fraction-v1"
CLASS_BEARING = "group-class-bearing-hcp-v1"
CLASS_MEMBER_CAP = "group-member-conditional-class-cap-v1"
RANDOM_MEMBER_CLASS = "group-random-member-mondrian-v1"

METHOD_TARGET = {
    HCP: "new_group_uniform_member",
    RANDOM_MEMBER: "new_group_uniform_member",
    MAX: "new_group_all_members",
    FRACTION: "new_group_member_fraction",
    CLASS_BEARING: "class_bearing_group_uniform_class_member",
    CLASS_MEMBER_CAP: "new_group_uniform_member_given_class",
    RANDOM_MEMBER_CLASS: "new_group_uniform_member_given_class",
}
METHODS = tuple(METHOD_TARGET)
SAMPLING_TARGETS = tuple(dict.fromkeys(METHOD_TARGET.values()))
CLASS_METHODS = (CLASS_BEARING, CLASS_MEMBER_CAP, RANDOM_MEMBER_CLASS)
_SCALAR = (RANDOM_MEMBER, MAX, FRACTION, RANDOM_MEMBER_CLASS)          # one score per contributing group: integer rank
_RANDOM = (RANDOM_MEMBER, RANDOM_MEMBER_CLASS)
SELECTION_POLICY = "gvc.random-member.v1: member index = SHA-256(policy, seed, group) as a 128-bit integer mod n_g over " \
                   "the group's members in sorted order; membership only, never labels or scores"


# --------------------------------------------------------------------------------------------------------- inputs
def exact_alpha(alpha: Any) -> tuple[Any, Fraction]:
    """(declared alpha object, its exact value). Only an exact declared or derived allocation is accepted."""
    a = as_alpha(alpha)
    if type(a) not in (DecimalAlpha, DerivedAlpha):
        raise ValueError("group calibration takes an exact alpha (DecimalAlpha or DerivedAlpha); a legacy binary64 "
                         "alpha belongs to the historical row replay")
    return a, a.fraction


def exact_beta(beta: Any) -> Fraction:
    """The tolerated uncovered fraction within a group: decimal text '0' or '0.d' (one to six digits), in [0, 1)."""
    if type(beta) is not str or not (beta == "0" or _DECIMAL_TEXT.fullmatch(beta)):
        raise ValueError(f"beta must be decimal text '0' or '0.d' with one to six digits; got {beta!r}")
    return Fraction(beta)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class GroupFrame:
    """A calibration frame: one row per eligible member, its group, its member identity, its true class and its
    nonconformity score of the true class. Arrays are copied and made read-only."""

    scores: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    members: np.ndarray
    classes: tuple

    @classmethod
    def build(cls, scores: Any, labels: Any, groups: Any, members: Any, classes: Any) -> "GroupFrame":
        s = np.asarray(scores)
        if s.dtype.kind != "f" or s.ndim != 1 or not s.size:
            raise ValueError("scores must be a non-empty one-dimensional float vector")
        if not np.isfinite(s).all():
            raise ValueError("a score is not finite")
        n = s.size
        y = np.asarray(labels)
        if y.ndim != 1 or len(y) != n or y.dtype.kind not in "iu":
            raise ValueError("labels must be one integer class index per row")
        classes = tuple(classes)
        if len(classes) < 2 or len(set(classes)) != len(classes) or any(
                isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) for c in classes):
            raise ValueError("classes must be at least two distinct integer class indices")
        if not set(np.unique(y).tolist()) <= set(int(c) for c in classes):
            raise ValueError("a label lies outside the declared class universe")
        g = np.asarray(groups, dtype=object)
        m = np.asarray(members, dtype=object)
        if g.shape != (n,) or m.shape != (n,):
            raise ValueError("groups and members must hold one identity per row")
        if not all(_text(v) for v in g):
            raise ValueError("a group identity is missing or blank: an unknown group is not a group")
        if not all(_text(v) for v in m) or len(set(m.tolist())) != n:
            raise ValueError("member identities must be non-blank and unique (a member belongs to one group)")
        out = cls(s.astype(np.float64).copy(), y.astype(np.int64).copy(), g.copy(), m.copy(),
                  tuple(int(c) for c in classes))
        for arr in (out.scores, out.labels, out.groups, out.members):
            arr.setflags(write=False)
        return out

    def group_index(self) -> dict:
        """{group: row indices}, groups in sorted order."""
        order = sorted(set(self.groups.tolist()))
        rows: dict = {k: [] for k in order}
        for i, k in enumerate(self.groups.tolist()):
            rows[k].append(i)
        return {k: np.asarray(v, dtype=np.int64) for k, v in rows.items()}

    def roster_sha256(self) -> str:
        """Canonical digest of the membership (group, member) pairs, independent of row order."""
        pairs = sorted(zip(self.groups.tolist(), self.members.tolist()))
        h = hashlib.sha256(b"gvc.group-roster.v1\n")
        for gname, mname in pairs:
            h.update(gname.encode("utf-8") + b"\x1f" + mname.encode("utf-8") + b"\n")
        return h.hexdigest()


# -------------------------------------------------------------------------------------------- random-member selection
@dataclass(frozen=True)
class SelectionManifest:
    """One recorded member per group, chosen from the membership alone (SELECTION_POLICY)."""

    seed: int
    roster_sha256: str
    pairs: tuple
    sha256: str

    def selected(self) -> dict:
        return dict(self.pairs)


def _pick(seed: int, group: str, n: int) -> int:
    digest = hashlib.sha256(f"gvc.random-member.v1\x1f{seed}\x1f{group}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big") % n


def select_members(frame: GroupFrame, *, seed: int) -> SelectionManifest:
    """Select one member per group, independently of labels and scores, invariant to row order. The seed must be
    declared before the calibration outcomes are seen; its custody is the experiment contract's, not this function's."""
    if type(frame) is not GroupFrame:
        raise ValueError("a GroupFrame is required")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative int")
    by_group: dict = {}
    for gname, mname in zip(frame.groups.tolist(), frame.members.tolist()):
        by_group.setdefault(gname, []).append(mname)
    pairs = tuple((gname, sorted(ms)[_pick(seed, gname, len(ms))]) for gname, ms in sorted(by_group.items()))
    h = hashlib.sha256(f"gvc.random-member-selection.v1\x1f{seed}\x1f{frame.roster_sha256()}\n".encode("utf-8"))
    for gname, mname in pairs:
        h.update(gname.encode("utf-8") + b"\x1f" + mname.encode("utf-8") + b"\n")
    return SelectionManifest(seed, frame.roster_sha256(), pairs, h.hexdigest())


# ------------------------------------------------------------------------------------------------------ threshold
@dataclass(frozen=True)
class GroupThreshold:
    """A calibrated group threshold with its exact masses. Immutable; checked for internal consistency on creation."""

    method: str
    sampling_target: str
    alpha_policy: str
    alpha: Fraction
    beta: Fraction | None
    class_id: int | None
    state: str
    value: float | None
    calibration_groups: int
    contributing_groups: int
    contributing_observations: int
    finite_mass: Fraction
    target_mass: Fraction
    rank: int | None
    rank_of: str
    roster_sha256: str
    selection_sha256: str | None

    def __post_init__(self) -> None:
        if self.method not in METHODS or METHOD_TARGET[self.method] != self.sampling_target:
            raise ValueError("the method and its sampling target disagree")
        if type(self.alpha) is not Fraction or not 0 < self.alpha < 1:
            raise ValueError("alpha must be an exact fraction in (0, 1)")
        if (self.method == FRACTION) != (self.beta is not None):
            raise ValueError("beta applies to group-fraction-v1 only")
        if (self.method in CLASS_METHODS) != (self.class_id is not None):
            raise ValueError("a class applies to the class methods only")
        if (self.method in _RANDOM) != (self.selection_sha256 is not None):
            raise ValueError("a selection manifest applies to the random-member methods only")
        if not (isinstance(self.calibration_groups, int) and self.calibration_groups >= 1
                and isinstance(self.contributing_groups, int) and 0 <= self.contributing_groups <= self.calibration_groups
                and isinstance(self.contributing_observations, int)
                and self.contributing_observations >= self.contributing_groups):
            raise ValueError("inconsistent support counts")
        if (type(self.finite_mass) is not Fraction or type(self.target_mass) is not Fraction or self.finite_mass < 0
                or self.target_mass != (self.finite_mass + 1) * (1 - self.alpha)):
            raise ValueError("inconsistent calibration mass: target must be (finite mass + 1)(1 - alpha)")
        universal = self.target_mass > self.finite_mass
        if universal != (self.state == "always_include") or self.state not in ("finite", "always_include"):
            raise ValueError("the threshold state does not follow from the masses")
        if universal and self.value is not None:
            raise ValueError("a universal threshold carries no value")
        if not universal and (type(self.value) is not float or not math.isfinite(self.value)):
            raise ValueError("a finite threshold is a finite float")
        if self.method in _SCALAR:
            if type(self.rank) is not int or self.rank != math.ceil(self.target_mass):
                raise ValueError("the integer rank must be ceil(target mass)")
        elif self.rank is not None:
            raise ValueError("a weighted method has no integer rank")

    def includes(self, scores: Any) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(s).all():
            raise ValueError("a score is not finite")
        return np.ones(s.shape, dtype=bool) if self.value is None else s <= self.value

    def record(self) -> dict:
        def frac(x):
            return None if x is None else f"{x.numerator}/{x.denominator}"
        return {"method": self.method, "sampling_target": self.sampling_target, "alpha_policy": self.alpha_policy,
                "alpha_exact": frac(self.alpha), "beta_exact": frac(self.beta), "class_id": self.class_id,
                "state": self.state, "threshold": self.value,
                "threshold_hex": None if self.value is None else float(self.value).hex(),
                "calibration_groups": self.calibration_groups, "contributing_groups": self.contributing_groups,
                "contributing_observations": self.contributing_observations,
                "finite_mass_exact": frac(self.finite_mass), "target_mass_exact": frac(self.target_mass),
                "finite_mass": float(self.finite_mass), "target_mass": float(self.target_mass),
                "rank": self.rank, "rank_of": self.rank_of, "roster_sha256": self.roster_sha256,
                "selection_sha256": self.selection_sha256}


def _bucket_mass(dens: np.ndarray) -> Fraction:
    """Exact sum of 1/d over the given denominators: sum over distinct d of count(d)/d."""
    if not dens.size:
        return Fraction(0)
    values, counts = np.unique(dens, return_counts=True)
    return sum((Fraction(int(c), int(v)) for v, c in zip(values, counts)), Fraction(0))


def _weighted_threshold(scores: np.ndarray, dens: np.ndarray, alpha: Fraction) -> tuple[float | None, Fraction, Fraction]:
    """(threshold or None, finite mass, target mass) for atoms of weight 1/dens and one unit of mass at +inf. Exact."""
    total = _bucket_mass(dens)
    target = (total + 1) * (1 - alpha)
    if target > total:
        return None, total, target
    order = np.argsort(scores, kind="stable")
    ss, dd = scores[order], dens[order]
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])         # last sorted position of each distinct score
    lo, hi = -1, len(ends) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _bucket_mass(dd[: ends[mid] + 1]) >= target:
            hi = mid
        else:
            lo = mid
    if _bucket_mass(dd[: ends[hi] + 1]) < target or (hi > 0 and _bucket_mass(dd[: ends[hi - 1] + 1]) >= target):
        raise ArithmeticError("the weighted threshold is not the smallest sufficient observed score")
    return float(ss[ends[hi]]), total, target


def calibrate_groups(frame: GroupFrame, *, method: str, alpha: Any, beta: Any = None, class_id: Any = None,
                     selection: SelectionManifest | None = None) -> GroupThreshold:
    """The threshold of one declared method (see the module docstring); no default method, target, beta or class."""
    if type(frame) is not GroupFrame:
        raise ValueError("a GroupFrame is required")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}")
    a_obj, a = exact_alpha(alpha)
    b = exact_beta(beta) if method == FRACTION else None
    if method != FRACTION and beta is not None:
        raise ValueError("beta applies to group-fraction-v1 only")
    if method in CLASS_METHODS:
        if isinstance(class_id, (bool, np.bool_)) or not isinstance(class_id, (int, np.integer)) \
                or int(class_id) not in frame.classes:
            raise ValueError(f"declare the class (one of {frame.classes}); got {class_id!r}")
        class_id = int(class_id)
    elif class_id is not None:
        raise ValueError("a class applies to the class methods only")
    if method in _RANDOM:
        if type(selection) is not SelectionManifest or selection.roster_sha256 != frame.roster_sha256():
            raise ValueError("a random-member method needs the selection manifest recorded for this exact roster")
        chosen = set(selection.selected().values())
    elif selection is not None:
        raise ValueError("a selection manifest applies to the random-member methods only")
    index = frame.group_index()
    G = len(index)
    s_all, y_all = frame.scores, frame.labels
    group_scores: list = []
    w_scores, w_dens = [], []
    n_rows = 0
    for gname, rows in index.items():
        n_g = len(rows)
        if method in _RANDOM:
            rows = rows[[frame.members[i] in chosen for i in rows]]
            if len(rows) != 1:
                raise ArithmeticError("the selection manifest must name exactly one member of every group")
        if method in CLASS_METHODS:
            rows = rows[y_all[rows] == class_id]
        if not len(rows):
            continue
        n_rows += len(rows)
        s = np.sort(s_all[rows])
        if method == MAX:
            group_scores.append(float(s[-1]))
        elif method == FRACTION:
            group_scores.append(float(s[math.ceil((1 - b) * n_g) - 1]))
        elif method in _RANDOM:
            group_scores.append(float(s[0]))
        else:
            w_scores.append(s)
            den = n_g if method in (HCP, CLASS_MEMBER_CAP) else len(rows)
            w_dens.append(np.full(len(rows), den, dtype=np.int64))
    contributing = len(group_scores) if method in _SCALAR else len(w_scores)
    common = dict(method=method, sampling_target=METHOD_TARGET[method], alpha_policy=a_obj.policy, alpha=a, beta=b,
                  class_id=class_id, calibration_groups=G, contributing_groups=contributing,
                  contributing_observations=n_rows, roster_sha256=frame.roster_sha256(),
                  selection_sha256=selection.sha256 if method in _RANDOM else None)
    if method in _SCALAR:
        finite = Fraction(contributing)
        target = (finite + 1) * (1 - a)
        k = _rank(contributing, a_obj) if contributing else math.ceil(target)
        value = None if k > contributing else sorted(group_scores)[k - 1]
        return GroupThreshold(**common, state="always_include" if value is None else "finite", value=value,
                              finite_mass=finite, target_mass=target, rank=k,
                              rank_of="one score per contributing group")
    if contributing:
        value, finite, target = _weighted_threshold(np.concatenate(w_scores), np.concatenate(w_dens), a)
    else:
        value, finite, target = None, Fraction(0), 1 - a
    return GroupThreshold(**common, state="always_include" if value is None else "finite", value=value,
                          finite_mass=finite, target_mass=target, rank=None,
                          rank_of="exact weighted mass over contributing groups (no integer rank)")


# ------------------------------------------------------------------------------------------------------- coverage
def _f(x: Fraction | None) -> dict | None:
    return None if x is None else {"exact": f"{x.numerator}/{x.denominator}", "value": float(x)}


def coverage_profile(covered: Any, groups: Any, *, beta: Any = None) -> dict:
    """Four estimands of the same issued regions (ruling 9e4b64f3, section 26): row-weighted, group-member (the mean
    within-group covered fraction), group-all and, when beta is declared, group-fraction. A missing group refuses."""
    c = np.asarray(covered)
    g = np.asarray(groups, dtype=object)
    if c.dtype.kind != "b" or c.ndim != 1 or not c.size or g.shape != c.shape:
        raise ValueError("covered must be a non-empty boolean vector with one group identity per row")
    if not all(_text(v) for v in g):
        raise ValueError("a group identity is missing or blank: refused, never dropped from the denominator")
    b = None if beta is None else exact_beta(beta)
    counts: dict = {}
    for gname, ok in zip(g.tolist(), c.tolist()):
        hit, n = counts.get(gname, (0, 0))
        counts[gname] = (hit + int(ok), n + 1)
    fractions = [Fraction(h, n) for h, n in counts.values()]
    G = len(fractions)
    out = {"rows": int(c.size), "groups": G,
           "row_weighted": _f(Fraction(int(c.sum()), int(c.size))),
           "group_member": _f(sum(fractions, Fraction(0)) / G),
           "group_all": _f(Fraction(sum(v == 1 for v in fractions), G)),
           "beta_exact": None if b is None else f"{b.numerator}/{b.denominator}",
           "group_fraction": None if b is None else _f(Fraction(sum(v >= 1 - b for v in fractions), G))}
    return out


def class_coverage(covered: Any, labels: Any, groups: Any, class_id: int) -> dict:
    """The two class-conditional estimands of the same issued regions, never one in place of the other: class-bearing
    (mean over groups containing class k of the covered fraction of their class-k members) and member-conditional
    (sum_g covered class-k / n_g divided by sum_g n_gk / n_g)."""
    c = np.asarray(covered)
    y = np.asarray(labels)
    g = np.asarray(groups, dtype=object)
    if c.dtype.kind != "b" or c.ndim != 1 or y.shape != c.shape or g.shape != c.shape or y.dtype.kind not in "iu":
        raise ValueError("covered, labels and groups must align")
    if not all(_text(v) for v in g):
        raise ValueError("a group identity is missing or blank")
    stats: dict = {}
    for gname, ok, lab in zip(g.tolist(), c.tolist(), y.tolist()):
        n, nk, hk = stats.get(gname, (0, 0, 0))
        stats[gname] = (n + 1, nk + int(lab == class_id), hk + int(lab == class_id and ok))
    bearing = [(nk, hk) for n, nk, hk in stats.values() if nk]
    num = sum((Fraction(hk, n) for n, nk, hk in stats.values()), Fraction(0))
    den = sum((Fraction(nk, n) for n, nk, hk in stats.values()), Fraction(0))
    return {"class_id": int(class_id), "class_bearing_groups": len(bearing),
            "class_bearing": None if not bearing else _f(sum((Fraction(h, k) for k, h in bearing), Fraction(0))
                                                         / len(bearing)),
            "member_conditional": None if not den else _f(num / den)}


def training_conditional_rank(G: int, epsilon: Any, delta: Any) -> int | None:
    """The smallest rank k such that P(F(T_(k)) >= 1 - epsilon) >= 1 - delta, i.e. P(Binomial(G, 1 - epsilon) <= k - 1)
    >= 1 - delta; None when no k <= G suffices. A calibration-conditional (probably approximately correct) statement,
    separate from the marginal guarantee; exact integer arithmetic.

    ASSUMPTION (owner ruling 04a8a30e, section 19): the G scalar group scores are independent and identically distributed
    conditional on the frozen proper-training information, F their common continuous distribution function (ties make
    the statement conservative). Finite exchangeability alone does NOT give the binomial law: 1,001 exchangeable strata
    split uniformly into 1,000 calibration groups and one target make this rank (916 at epsilon 0.1, delta 0.05) cover
    the target with probability 916/1001 < 0.95 (test_the_binomial_rank_needs_iid_scores_not_exchangeability_alone). A
    randomized split of a sealed finite frame is a different target with an exact hypergeometric rank (951 there; the
    statistical qualification unit)."""
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive int")
    e, d = exact_alpha(epsilon)[1], exact_alpha(delta)[1]
    p = 1 - e
    cdf, term = Fraction(0), (1 - p) ** G
    for k in range(1, G + 1):                       # cdf = P(Bin(G, p) <= k - 1)
        cdf += term
        if cdf >= 1 - d:
            return k
        term = term * Fraction(G - (k - 1), k) * p / (1 - p)
    return None
