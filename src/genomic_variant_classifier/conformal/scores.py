"""Nonconformity score functions for conformal prediction (from scratch, numpy).

A nonconformity score s(x, y) is LOW when (x, y) conforms (model confident in y) and HIGH when it
does not. The conformal machinery thresholds these scores. All scores are multiclass-general so
the 5-class milestone (M2) reuses them unchanged.

Implemented:
  - LAC  (Least Ambiguous set-valued Classifier): s(x,y) = 1 - P[y].
  - APS  (Adaptive Prediction Sets, Romano-Sesia-Candes 2020): for the class at sorted rank r,
         s = (probability mass STRICTLY above r) + u * P[that class], with a single U(0,1) draw
         u PER SAMPLE (shared across candidate classes at prediction time). This exclusive-mass +
         per-row-u construction is what yields exact coverage; an inclusive cumsum or per-cell
         randomization subtly breaks exchangeability (verified empirically during development).
  - RAPS (Regularized APS, Angelopoulos et al. 2021): APS + lam * max(0, rank - k_reg).

CRITICAL CONVENTION: calibration (true-label) scores and prediction (all-class) scores MUST use
the identical rule and the identical per-row u, or class-conditional coverage drifts. Both paths
below share _aps_exclusive_mass() and _aps_ranks() to guarantee that.

TIES (set cd, CONFORMAL-APS-TIE-ORDER-1, owner ruling 2026-12-06, choice (c)). The exclusive mass used to be taken in
np.argsort(-P)'s order, whose default sort is not stable: four tied classes received masses 0, 0.25, 0.5 and 0.75 in an
order the sort chose, while the docstring promised "STRICTLY above" and "stable". A tie policy is now declared:

    'legacy'     the historical np.argsort(-P) order, kept for the replay of historical scores only
    'stable-v1'  a stable sort: tied classes follow the declared class order (lower index first)
    'strict-v1'  the documented definition: a class's exclusive mass is the mass of the classes STRICTLY more probable,
                 so tied classes share it (and share their RAPS rank, 1 + the number strictly more probable). The successor
                 and the default.

Without ties the three policies give bit-identical scores (the sorted order and its cumulative sum are the same).

THE PROBABILITY BOUNDARY (set cd, CONFORMAL-PROBABILITY-SIMPLEX-1). Every row must sum to one within the prediction
contract's tolerance (prediction_contract._ROW_SUM_ATOL, one authority): [0.8, 0.8] passed the entrywise range check and
was scored as a probability vector, which it is not. A supplied APS randomization u must be one finite value in [0, 1]
per row.
"""
from __future__ import annotations

import numpy as np

from ..prediction_contract import _ROW_SUM_ATOL as ROW_SUM_ATOL

TIE_POLICIES = ("legacy", "stable-v1", "strict-v1")
SUCCESSOR_TIE_POLICY = "strict-v1"


def require_tie_policy(value: str) -> str:
    """A declared tie policy, one of TIE_POLICIES (no default inferred from an unknown value)."""
    if value not in TIE_POLICIES:
        raise ValueError(f"tie_policy must be one of {TIE_POLICIES}; got {value!r}")
    return value


def _validate(P: np.ndarray) -> np.ndarray:
    """A probability matrix: real, two-dimensional, finite, every entry in [0, 1] (to 1e-9), every row summing to one
    within ROW_SUM_ATOL.

    A NaN used to pass the range check (comparisons with NaN are false) and reach the scores (CONFORMAL-PROBABILITY-NAN-1,
    repaired 2026-11-30, set ax); it is now refused, as is an infinity and a non-numeric matrix. A row that does not sum
    to one is refused too (CONFORMAL-PROBABILITY-SIMPLEX-1, set cd)."""
    P = np.asarray(P)
    if P.dtype.kind not in "fiu":
        raise ValueError(f"P must hold real numbers; got dtype {P.dtype}")
    P = P.astype(float)
    if P.ndim != 2:
        raise ValueError(f"P must be 2-D (n, K); got shape {P.shape}")
    if not np.isfinite(P).all():
        raise ValueError("P entries must be finite (a NaN or an infinity is not a probability)")
    if np.any(P < -1e-9) or np.any(P > 1 + 1e-9):
        raise ValueError("P entries must lie in [0, 1]")
    off = np.abs(P.sum(axis=1) - 1.0) if P.size else np.zeros(0)
    if np.any(off > ROW_SUM_ATOL):
        i = int(np.argmax(off))
        raise ValueError(f"P rows must sum to one (tolerance {ROW_SUM_ATOL}); row {i} sums to {P[i].sum()!r}")
    return P


def _validate_u(u, n: int) -> np.ndarray:
    """A supplied APS randomization: one finite real value in [0, 1] per row."""
    arr = np.asarray(u)
    if arr.dtype.kind not in "fiu" or isinstance(u, bool):
        raise ValueError(f"u must hold real numbers; got dtype {arr.dtype}")
    arr = arr.astype(float)
    if arr.shape != (n,):
        raise ValueError(f"u must hold one value per row ({n},); got shape {arr.shape}")
    if not np.isfinite(arr).all() or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("u values must be finite and lie in [0, 1]")
    return arr


def class_labels(y, n: int, K: int) -> np.ndarray:
    """True labels as class indices on the fitted class axis: one per row, integers (or floats holding integral values)
    in [0, K). A label of -1 or K would silently change the meaning of a class (CONFORMAL-CLASS-UNIVERSE-1)."""
    arr = np.asarray(y)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"y must be one-dimensional with one label per row ({n}); got shape {arr.shape}")
    if arr.dtype.kind == "f" and np.isfinite(arr).all() and (arr == np.floor(arr)).all():
        arr = arr.astype(np.int64)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"y must hold integer class indices; got dtype {arr.dtype}")
    if n and (arr.min() < 0 or arr.max() >= K):
        raise ValueError(f"y contains a class index outside [0, {K})")
    return arr.astype(np.int64)


# ---------------------------------------------------------------- LAC
def lac_scores_true(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    P = _validate(P)
    y = class_labels(y, P.shape[0], P.shape[1])
    return 1.0 - P[np.arange(len(y)), y]


def lac_scores_all(P: np.ndarray) -> np.ndarray:
    P = _validate(P)
    return 1.0 - P


# ---------------------------------------------------------------- APS core
def _descending(P: np.ndarray, policy: str) -> np.ndarray:
    if policy == "legacy":
        return np.argsort(-P, axis=1)
    return np.argsort(-P, axis=1, kind="stable")


def _aps_exclusive_mass(P: np.ndarray, tie_policy: str = SUCCESSOR_TIE_POLICY) -> np.ndarray:
    """For each (row, class), the probability mass above the class under the declared tie policy (see the module
    docstring): 'strict-v1' takes the mass of the classes STRICTLY more probable."""
    policy = require_tie_policy(tie_policy)
    n, K = P.shape
    order = _descending(P, policy)
    sorted_P = np.take_along_axis(P, order, axis=1)
    cum_excl_sorted = np.cumsum(sorted_P, axis=1) - sorted_P     # mass of the positions before each rank
    if policy == "strict-v1":
        for j in range(1, K):                                    # a tied run shares its first member's mass
            tied = sorted_P[:, j] == sorted_P[:, j - 1]
            cum_excl_sorted[:, j] = np.where(tied, cum_excl_sorted[:, j - 1], cum_excl_sorted[:, j])
    excl = np.empty_like(P)
    rows = np.arange(n)[:, None]
    excl[rows, order] = cum_excl_sorted
    return excl


def _aps_ranks(P: np.ndarray, tie_policy: str = SUCCESSOR_TIE_POLICY) -> np.ndarray:
    """1-based rank of each class within its row's descending order; under 'strict-v1', 1 + the number of classes
    strictly more probable (tied classes share a rank)."""
    policy = require_tie_policy(tie_policy)
    n, K = P.shape
    order = _descending(P, policy)
    sorted_ranks = np.tile(np.arange(1, K + 1), (n, 1))
    if policy == "strict-v1":
        sorted_P = np.take_along_axis(P, order, axis=1)
        for j in range(1, K):
            tied = sorted_P[:, j] == sorted_P[:, j - 1]
            sorted_ranks[:, j] = np.where(tied, sorted_ranks[:, j - 1], sorted_ranks[:, j])
    ranks = np.empty((n, K), dtype=int)
    rows = np.arange(n)[:, None]
    ranks[rows, order] = sorted_ranks
    return ranks


def aps_scores_true(P: np.ndarray, y: np.ndarray, u: np.ndarray | None = None,
                    rng: np.random.Generator | None = None, randomize: bool = True,
                    tie_policy: str = SUCCESSOR_TIE_POLICY) -> np.ndarray:
    """APS score of the TRUE label: rho_y + u * P[y]. u is one draw per row."""
    P = _validate(P)
    y = class_labels(y, P.shape[0], P.shape[1])
    n = len(y)
    excl = _aps_exclusive_mass(P, tie_policy)
    rho_true = excl[np.arange(n), y]
    p_true = P[np.arange(n), y]
    if not randomize:
        return rho_true + p_true            # deterministic (upper) variant
    if u is None:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.uniform(size=n)
    return rho_true + _validate_u(u, n) * p_true


def aps_scores_all(P: np.ndarray, u: np.ndarray | None = None,
                   rng: np.random.Generator | None = None, randomize: bool = True,
                   tie_policy: str = SUCCESSOR_TIE_POLICY) -> np.ndarray:
    """APS score for EVERY class: rho_k + u * P[k], with the SAME per-row u across classes."""
    P = _validate(P)
    n, K = P.shape
    excl = _aps_exclusive_mass(P, tie_policy)
    if not randomize:
        return excl + P
    if u is None:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.uniform(size=n)
    return excl + _validate_u(u, n)[:, None] * P


# ---------------------------------------------------------------- RAPS
def raps_scores_true(P: np.ndarray, y: np.ndarray, u: np.ndarray | None = None,
                     rng: np.random.Generator | None = None, randomize: bool = True,
                     k_reg: int = 1, lam: float = 0.0, tie_policy: str = SUCCESSOR_TIE_POLICY) -> np.ndarray:
    P = _validate(P)
    y = class_labels(y, P.shape[0], P.shape[1])
    base = aps_scores_true(P, y, u=u, rng=rng, randomize=randomize, tie_policy=tie_policy)
    ranks = _aps_ranks(P, tie_policy)[np.arange(len(y)), y]
    return base + lam * np.maximum(0, ranks - k_reg)


def raps_scores_all(P: np.ndarray, u: np.ndarray | None = None,
                    rng: np.random.Generator | None = None, randomize: bool = True,
                    k_reg: int = 1, lam: float = 0.0, tie_policy: str = SUCCESSOR_TIE_POLICY) -> np.ndarray:
    P = _validate(P)
    base = aps_scores_all(P, u=u, rng=rng, randomize=randomize, tie_policy=tie_policy)
    ranks = _aps_ranks(P, tie_policy)
    return base + lam * np.maximum(0, ranks - k_reg)
