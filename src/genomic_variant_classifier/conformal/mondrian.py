"""Mondrian (group-conditional) conformal classification, from scratch.

Standard split conformal guarantees only MARGINAL coverage P(y in set) >= 1 - alpha. In a
clinical setting that is not enough: marginal coverage can be met while the rare/important class
(pathogenic) is systematically under-covered, because the abundant class dominates the calibration
quantile. Mondrian conformal fixes this by computing a SEPARATE conformal threshold within each
group g, guaranteeing coverage >= 1 - alpha WITHIN every group.

Two grouping modes (composable):
  * class-conditional: group = the true class label. Guarantees per-class coverage. This is the
    clinically essential default (pathogenic coverage not traded away for benign).
  * stratum-conditional: group = a categorical stratum (e.g. ClinVar review status, gene-
    constraint decile, SNV/indel, molecular consequence). Guarantees coverage within each stratum.

The two can be combined (group = (class, stratum)). What a group below the support floor receives is a
DECLARED rule (`small_group_rule`, set ax 2026-11-30, owner rulings 410b9765 and 3bebb5f6):
  * 'pooled_fallback' (the historical rule): the pooled threshold. A pooled threshold does NOT establish
    class-conditional coverage for that group; it is recorded as such.
  * 'classwise': the within-group finite-sample order statistic at any support (rank ceil((n+1)(1-alpha))),
    and 'always_include' when that rank exceeds the support or the group is absent -- conservative inclusion.
`threshold_provenance_` names, for every class of the fitted class axis (absent classes included) or every seen
stratum group, its threshold source, support, rank (with `rank_of`: the group's own scores, or the pooled calibration
set for a pooled fallback) and state; a tagged state replaces any reliance on an infinite threshold in machine-readable
output. Input lengths are checked before any pairing, and the bucket counts must add up
to the calibration count (MONDRIAN-STRATA-TRUNCATION-1); labels must be class indices on the fitted axis and a
prediction matrix must have the fitted column count (CONFORMAL-CLASS-UNIVERSE-1). Every rank and threshold comes from
the one rank authority under the declared alpha's policy (rank_policy; set cd, CONFORMAL-RANK-NUMERIC-POLICY-1), and APS
and RAPS take the declared tie policy (scores.TIE_POLICIES; default 'stable-v1', ruling 0f7f6db1). fit() is transactional
(ruling 0f7f6db1, section 18): the object is made explicitly unfitted first (thresholds, provenance, counts and the
unseen-group tally of an earlier fit are cleared) and every fitted attribute is published together at the end, so a
failed refit never leaves one attempt's class axis beside another's thresholds. Equal scores of tied classes can still
fall on different sides of different classwise thresholds: a tie-equivariant score does not make a tie-closed region
(ruling 0f7f6db1, section 20); no closure is applied here.
"""
from __future__ import annotations

import numpy as np

from .rank_policy import as_alpha
from .split import conformal_quantile, conformal_rank
from .scores import (_validate, class_labels, lac_scores_true, lac_scores_all,
                    aps_scores_true, aps_scores_all,
                    raps_scores_true, raps_scores_all, DEFAULT_TIE_POLICY, require_tie_policy,
                    require_raps_parameters)


class MondrianConformalClassifier:
    """Group-conditional split conformal.

    group_mode: 'class' | 'stratum' | 'class_stratum'.
    min_group: minimum calibration count for a group to get its own threshold; smaller groups
               fall back to the pooled threshold (recorded in fallback_groups_).
    """

    def __init__(self, alpha=0.1, score: str = "aps", group_mode: str = "class",
                 min_group: int = 50, randomize: bool = True, seed: int = 0,
                 k_reg: int = 1, lam: float = 0.0, small_group_rule: str = "pooled_fallback",
                 tie_policy: str = DEFAULT_TIE_POLICY):
        self.alpha_policy_ = as_alpha(alpha)        # refuses an alpha outside (0, 1) or of no declared policy
        self.tie_policy = require_tie_policy(tie_policy)
        if group_mode not in ("class", "stratum", "class_stratum"):
            raise ValueError("group_mode must be 'class'|'stratum'|'class_stratum'")
        if small_group_rule not in ("pooled_fallback", "classwise"):
            raise ValueError("small_group_rule must be 'pooled_fallback' or 'classwise'")
        if isinstance(min_group, bool) or not isinstance(min_group, (int, np.integer)) or min_group < 1:
            raise ValueError("min_group must be a positive integer")
        if score not in ("lac", "aps", "raps"):
            raise ValueError(f"unknown score {score!r}")
        require_raps_parameters(k_reg, lam)
        self.small_group_rule = small_group_rule
        self.threshold_provenance_: dict = {}
        self.unseen_at_predict_: dict = {}
        self.alpha = alpha
        self.score = score
        self.group_mode = group_mode
        self.min_group = min_group
        self.randomize = randomize
        self.seed = seed
        self.k_reg = k_reg
        self.lam = lam
        self.q_by_group_: dict = {}
        self.q_pooled_: float | None = None
        self.fallback_groups_: list = []
        self.group_counts_: dict = {}
        self.K_: int | None = None

    def _true_scores(self, P, y, rng):
        if self.score == "lac":
            return lac_scores_true(P, y)
        u = rng.uniform(size=len(y)) if self.randomize else None
        if self.score == "aps":
            return aps_scores_true(P, y, u=u, randomize=self.randomize, tie_policy=self.tie_policy)
        if self.score == "raps":
            return raps_scores_true(P, y, u=u, randomize=self.randomize, k_reg=self.k_reg, lam=self.lam,
                                    tie_policy=self.tie_policy)
        raise ValueError(f"unknown score {self.score!r}")

    def _all_scores(self, P, rng):
        if self.score == "lac":
            return lac_scores_all(P)
        u = rng.uniform(size=P.shape[0]) if self.randomize else None
        if self.score == "aps":
            return aps_scores_all(P, u=u, randomize=self.randomize, tie_policy=self.tie_policy)
        if self.score == "raps":
            return raps_scores_all(P, u=u, randomize=self.randomize, k_reg=self.k_reg, lam=self.lam,
                                   tie_policy=self.tie_policy)
        raise ValueError(f"unknown score {self.score!r}")

    def _strata(self, strata, n: int):
        if self.group_mode == "class":
            return None
        if strata is None:
            raise ValueError(f"group_mode={self.group_mode!r} requires strata")
        arr = np.asarray(strata, dtype=object)
        if arr.ndim != 1 or len(arr) != n:
            raise ValueError(f"strata must hold one entry per row ({n}); got {arr.shape}")
        if any(v is None or (isinstance(v, float) and v != v) for v in arr):
            raise ValueError("a stratum is missing (None or NaN): an unknown stratum is not a group")
        return arr

    def _group_keys(self, y, strata):
        y = np.asarray(y)
        if self.group_mode == "class":
            return [("c", int(v)) for v in y]
        if self.group_mode == "stratum":
            return [("s", v) for v in strata]
        return [("cs", int(a), b) for a, b in zip(y, strata)]

    def _threshold(self, vals, n_pooled: int):
        """(threshold, source, state, rank, rank_of) for one group's calibration scores under the declared small-group
        rule. `rank` is the order statistic the threshold actually took, in the set `rank_of` names: the group's own
        scores, or the pooled calibration set for a pooled fallback (never the group's rank beside a pooled value)."""
        n = len(vals)
        if n >= self.min_group or (self.small_group_rule == "classwise" and n > 0):
            q = conformal_quantile(np.asarray(vals), self.alpha_policy_)
            return (q, "within_group", "always_include" if q == np.inf else "finite",
                    conformal_rank(n, self.alpha_policy_), "group")
        if self.small_group_rule == "classwise":
            return (np.inf, "within_group", "always_include", None, None)    # absent group: conservative inclusion
        return (self.q_pooled_, "pooled_fallback", "always_include" if self.q_pooled_ == np.inf else "finite",
                conformal_rank(n_pooled, self.alpha_policy_), "pooled")

    def _unfit(self) -> None:
        self.K_, self.q_pooled_ = None, None
        self.q_by_group_, self.fallback_groups_, self.group_counts_, self.threshold_provenance_ = {}, [], {}, {}
        self.unseen_at_predict_ = {}

    def fit(self, P_cal, y_cal, strata_cal=None):
        self._unfit()                                         # explicitly unfitted until the end
        P_cal = _validate(P_cal)
        n, K = P_cal.shape
        y_cal = class_labels(y_cal, n, K)
        strata = self._strata(strata_cal, n)
        if n == 0:
            raise ValueError("empty calibration set")
        rng = np.random.default_rng(self.seed)
        s = self._true_scores(P_cal, y_cal, rng)
        q_pooled = conformal_quantile(s, self.alpha_policy_)
        keys = self._group_keys(y_cal, strata)
        buckets: dict = {}
        for score_val, key in zip(s, keys):
            buckets.setdefault(key, []).append(score_val)
        if sum(len(v) for v in buckets.values()) != n:
            raise RuntimeError("the group buckets do not account for every calibration observation")
        if self.group_mode == "class":                       # the declared class universe, absent classes included
            for k in range(K):
                buckets.setdefault(("c", k), [])
        q_by_group, fallback, counts, provenance = {}, [], {}, {}
        self.q_pooled_ = q_pooled                            # read by _threshold; cleared again if anything fails
        try:
            for key, vals in buckets.items():
                counts[key] = len(vals)
                q, source, state, rank, rank_of = self._threshold(vals, n)
                q_by_group[key] = q
                if source == "pooled_fallback":
                    fallback.append((key, len(vals)))
                provenance[key] = {
                    "support": len(vals), "threshold_source": source, "state": state, "rank": rank, "rank_of": rank_of,
                    "threshold": (None if q == np.inf else float(q)),
                    "class_absent": len(vals) == 0, "small_group_rule": self.small_group_rule,
                    "min_group": int(self.min_group)}
        except BaseException:
            self._unfit()
            raise
        # publish together (nothing below can raise)
        self.K_, self.q_by_group_, self.fallback_groups_, self.group_counts_ = K, q_by_group, fallback, counts
        self.threshold_provenance_ = provenance
        return self

    def _seen_or_unseen(self, key):
        """A group never seen in calibration receives the declared small-group rule's threshold, and is counted."""
        if key in self.q_by_group_:
            return self.q_by_group_[key]
        self.unseen_at_predict_[key] = self.unseen_at_predict_.get(key, 0) + 1
        return np.inf if self.small_group_rule == "classwise" else self.q_pooled_

    def predict_set(self, P_test, strata_test=None):
        """Boolean (n_test, K). For class-conditional grouping the threshold for candidate class k
        is that CLASS's own group threshold (this is the standard Mondrian-by-label construction:
        a class enters the set if its score is below the threshold calibrated on that class)."""
        if self.q_pooled_ is None:
            raise RuntimeError("call fit() first")
        P_test = _validate(P_test)
        n, K = P_test.shape
        if K != self.K_:
            raise ValueError(f"P_test has {K} columns; the classifier was fitted on {self.K_} classes")
        if self.group_mode != "class":
            strata_test = self._strata(strata_test, n)
        rng = np.random.default_rng(self.seed + 1)
        S = self._all_scores(P_test, rng)          # (n, K)
        out = np.zeros((n, K), dtype=bool)
        if self.group_mode == "class":
            # threshold per candidate class k = q for group ('c', k)
            qk = np.array([self.q_by_group_.get(("c", k), self.q_pooled_) for k in range(K)])
            out = S <= qk[None, :]
        elif self.group_mode == "stratum":
            for i in range(n):
                q = self._seen_or_unseen(("s", strata_test[i]))
                out[i] = S[i] <= q
        else:  # class_stratum: candidate class k in stratum s -> group ('cs', k, s)
            for i in range(n):
                st = strata_test[i]
                row_q = np.array([self._seen_or_unseen(("cs", k, st)) for k in range(K)])
                out[i] = S[i] <= row_q
        return out
