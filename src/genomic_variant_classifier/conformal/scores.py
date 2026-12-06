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

TIES (set cd, CONFORMAL-APS-TIE-ORDER-1; owner rulings of 2026-12-06: answer (c) at 09:22 Eastern and ruling 0f7f6db1,
sections 10 to 15). The exclusive mass used to be taken in np.argsort(-P)'s order, whose default sort is not guaranteed
stable, while the docstring promised "STRICTLY above" and "stable". A tie policy is now declared. Changing it changes the
nonconformity score and the geometry of the prediction sets, so it is a methodological policy, not a sorting detail:

    'legacy'     the historical np.argsort(-P) order; for the replay of historical scores only
    'stable-v1'  ordered APS with a stable sort: tied classes follow the declared class order (lower index first). The
                 conventional ordered baseline and the DEFAULT. Under a perfectly specified model it is oracle-pivotal
                 (the true class's score is Uniform(0, 1)), like any fixed ordering.
    'strict-v1'  strict-mass APS, a separately identified COMPARATOR (not a successor): a class's exclusive mass is the
                 mass of the classes STRICTLY more probable, so tied classes share it, and u multiplies the class's own
                 probability. It is permutation-equivariant but not oracle-pivotal: for contexts (1/4,1/4,1/4,1/4) and
                 (0.7,0.1,0.1,0.1), equally frequent, its 90 percent population threshold 11/15 covers them 100 and 80
                 percent (ruling 0f7f6db1, section 12.1).
    'block-v1'   probability-block APS, a qualification candidate: H_y + u * M_y, with H_y the mass strictly above and
                 M_y the whole tie block's mass; tied classes receive equal scores and the oracle score is Uniform(0, 1).

Ties are exact binary64 equality (no tolerance). RAPS ranks follow the tie policy (ruling 0f7f6db1, section 14): the
ordered position h + j under 'legacy' and 'stable-v1', the competition rank h + 1 under 'strict-v1' and the end-of-block
rank h + m under 'block-v1' (h classes strictly more probable, m tied classes). Without ties every policy gives
bit-identical scores. Randomly permuted tied ranks need an observation-keyed randomization identity and belong to set cf.
RAPS refuses a negative or non-finite lambda and a k_reg that is not a non-negative integer: a negative penalty reverses
the probability order (main 42b30a91: lam=-1 scored [[0.75, 0.25]] as [[-0.25, -1.0]]).

THE PROBABILITY BOUNDARY (set cd, CONFORMAL-PROBABILITY-SIMPLEX-1). Every row must sum to one within the prediction
contract's tolerance (prediction_contract._ROW_SUM_ATOL, one authority): [0.8, 0.8] passed the entrywise range check and
was scored as a probability vector, which it is not. A supplied APS randomization u must be one finite value in [0, 1]
per row.
"""
from __future__ import annotations

import numpy as np

from ..prediction_contract import _ROW_SUM_ATOL as ROW_SUM_ATOL

TIE_POLICIES = ("legacy", "stable-v1", "strict-v1", "block-v1")
DEFAULT_TIE_POLICY = "stable-v1"


def require_tie_policy(value: str) -> str:
    """A declared tie policy, one of TIE_POLICIES (no default inferred from an unknown value)."""
    if value not in TIE_POLICIES:
        raise ValueError(f"tie_policy must be one of {TIE_POLICIES}; got {value!r}")
    return value


def require_raps_parameters(k_reg, lam) -> tuple[int, float]:
    """RAPS regularization: k_reg a non-negative integer (not a bool), lam a finite real number >= 0 (not a bool)."""
    if isinstance(k_reg, (bool, np.bool_)) or not isinstance(k_reg, (int, np.integer)) or int(k_reg) < 0:
        raise ValueError(f"k_reg must be a non-negative integer; got {k_reg!r}")
    if isinstance(lam, (bool, np.bool_)) or not isinstance(lam, (int, float, np.integer, np.floating)):
        raise ValueError(f"lam must be a real number; got {lam!r}")
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError(f"lam must be finite and non-negative (a negative penalty reverses the probability order); "
                         f"got {lam!r}")
    return int(k_reg), lam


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


def _tie_runs(sorted_P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each sorted position: the first and the last position of its run of exactly equal probabilities."""
    n, K = sorted_P.shape
    first = np.tile(np.arange(K), (n, 1))
    last = first.copy()
    for j in range(1, K):
        tied = sorted_P[:, j] == sorted_P[:, j - 1]
        first[:, j] = np.where(tied, first[:, j - 1], first[:, j])
    for j in range(K - 2, -1, -1):
        tied = sorted_P[:, j] == sorted_P[:, j + 1]
        last[:, j] = np.where(tied, last[:, j + 1], last[:, j])
    return first, last


def _aps_parts(P: np.ndarray, tie_policy: str = DEFAULT_TIE_POLICY) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(exclusive mass, randomized width, RAPS rank) of every (row, class) under the declared tie policy. The APS score
    is exclusive + u * width (u = 1 for the deterministic variant); see the module docstring for the policies."""
    policy = require_tie_policy(tie_policy)
    n, K = P.shape
    order = _descending(P, policy)
    sorted_P = np.take_along_axis(P, order, axis=1)
    cum_excl = np.cumsum(sorted_P, axis=1) - sorted_P             # mass of the positions before each rank
    width = sorted_P.copy()
    ranks = np.tile(np.arange(1, K + 1), (n, 1))
    if policy in ("strict-v1", "block-v1"):
        first, last = _tie_runs(sorted_P)
        cum_excl = np.take_along_axis(cum_excl, first, axis=1)      # the mass strictly above the tie block
        if policy == "strict-v1":
            ranks = first + 1                                       # competition rank h + 1
        else:
            width = sorted_P * (last - first + 1)                   # u multiplies the whole block's mass M_y = m * p
                                                                    # (exactly p when m = 1: no-tie bit identity)
            ranks = last + 1                                        # end-of-block rank h + m
    rows = np.arange(n)[:, None]
    excl, wid, rk = np.empty_like(P), np.empty_like(P), np.empty((n, K), dtype=int)
    excl[rows, order], wid[rows, order], rk[rows, order] = cum_excl, width, ranks
    return excl, wid, rk


def _aps_exclusive_mass(P: np.ndarray, tie_policy: str = DEFAULT_TIE_POLICY) -> np.ndarray:
    """For each (row, class), the probability mass above the class under the declared tie policy."""
    return _aps_parts(P, tie_policy)[0]


def _aps_ranks(P: np.ndarray, tie_policy: str = DEFAULT_TIE_POLICY) -> np.ndarray:
    """1-based RAPS rank of each class under the declared tie policy (ordered, competition or end-of-block)."""
    return _aps_parts(P, tie_policy)[2]


def aps_scores_true(P: np.ndarray, y: np.ndarray, u: np.ndarray | None = None,
                    rng: np.random.Generator | None = None, randomize: bool = True,
                    tie_policy: str = DEFAULT_TIE_POLICY) -> np.ndarray:
    """APS score of the TRUE label: rho_y + u * P[y]. u is one draw per row."""
    P = _validate(P)
    y = class_labels(y, P.shape[0], P.shape[1])
    n = len(y)
    excl, width, _ = _aps_parts(P, tie_policy)
    rho_true = excl[np.arange(n), y]
    p_true = width[np.arange(n), y]         # P[y], or the tie block's mass under 'block-v1'
    if not randomize:
        return rho_true + p_true            # deterministic (upper) variant
    if u is None:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.uniform(size=n)
    return rho_true + _validate_u(u, n) * p_true


def aps_scores_all(P: np.ndarray, u: np.ndarray | None = None,
                   rng: np.random.Generator | None = None, randomize: bool = True,
                   tie_policy: str = DEFAULT_TIE_POLICY) -> np.ndarray:
    """APS score for EVERY class: rho_k + u * P[k], with the SAME per-row u across classes."""
    P = _validate(P)
    n, K = P.shape
    excl, width, _ = _aps_parts(P, tie_policy)
    if not randomize:
        return excl + width
    if u is None:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.uniform(size=n)
    return excl + _validate_u(u, n)[:, None] * width


# ---------------------------------------------------------------- RAPS
def raps_scores_true(P: np.ndarray, y: np.ndarray, u: np.ndarray | None = None,
                     rng: np.random.Generator | None = None, randomize: bool = True,
                     k_reg: int = 1, lam: float = 0.0, tie_policy: str = DEFAULT_TIE_POLICY) -> np.ndarray:
    k_reg, lam = require_raps_parameters(k_reg, lam)
    P = _validate(P)
    y = class_labels(y, P.shape[0], P.shape[1])
    base = aps_scores_true(P, y, u=u, rng=rng, randomize=randomize, tie_policy=tie_policy)
    ranks = _aps_ranks(P, tie_policy)[np.arange(len(y)), y]
    return base + lam * np.maximum(0, ranks - k_reg)


def raps_scores_all(P: np.ndarray, u: np.ndarray | None = None,
                    rng: np.random.Generator | None = None, randomize: bool = True,
                    k_reg: int = 1, lam: float = 0.0, tie_policy: str = DEFAULT_TIE_POLICY) -> np.ndarray:
    k_reg, lam = require_raps_parameters(k_reg, lam)
    P = _validate(P)
    base = aps_scores_all(P, u=u, rng=rng, randomize=randomize, tie_policy=tie_policy)
    ranks = _aps_ranks(P, tie_policy)
    return base + lam * np.maximum(0, ranks - k_reg)
