"""Risk-controlling prediction sets: bound a CLINICAL risk, not just miscoverage.

Every other module in this package controls COVERAGE -- the probability that the
true label lands in the set. That is the right guarantee for a general classifier
and the wrong one for a clinical screen, where the quantity that matters is the
rate at which a genuinely pathogenic variant is NOT flagged. Coverage says
nothing about which errors happen; risk control names the error and bounds it.

    project_metrics.txt:909   Selective prediction   AURC and pathogenic FN rate after deferral
    project_metrics.txt:912   Five-tier safety       Catastrophic error rate

THE GUARANTEE: FIXED-SEQUENCE TESTING ON A FROZEN GRID (set ax, owner rulings 410b9765 and 3bebb5f6)
---------------------------------------------------------------------------------------------------
Take a finite grid of lambdas fixed before the calibration data are seen, ascending. Test from its LARGEST
index downward, accepting consecutive grid points while their pointwise (1 - delta) upper bounds lie strictly
below alpha; the certified set is that suffix, and lambda_hat is its smallest member. Fix the population risks.
If any grid point is bad (R_j > alpha), let j* be the largest bad index: every run that certifies a bad point
passed j*, so

    P(any certified grid point has R_j > alpha) <= P(U_j* < alpha < R_j*) <= delta.

No shape of the risk curve and no independence BETWEEN grid points is assumed; the guarantee covers the
certified members of the frozen grid only (no continuous interval between grid points, no guarantee
conditional on a certificate being issued). What it does need is a VALID pointwise bound at every grid point:
the right independent unit and an endpoint denominator derived from the eligible observations, which is why the
certificate is computed from typed evidence (BinaryEvents, BoundedLosses) and not from a free `n`. Dependence
among the observational units behind a bound can invalidate it; the report names the unit the caller declares.

NON-MONOTONICITY IS A RECORDED DIAGNOSTIC, NOT A REFUSAL (corrected 2026-11-30)
--------------------------------------------------------------------------------
This module used to RAISE when the empirical risk rose along the grid ("MONOTONICITY GATE"), calling the
guarantee void. The argument above does not need monotonicity, so that refusal withheld valid certificates
(RISK-MONOTONE-GATE-REFUSES-VALID-1). The report now counts the increases of the empirical risk and, separately,
of the upper bounds, and gives the largest of each.

THE BOUNDS, AND WHY THERE ARE THREE
-----------------------------------
hoeffding_upper_bound
    Closed form, valid for any loss bounded in [0, 1], and auditable by eye:
    r_hat + sqrt(log(1/delta) / (2n)). Loose, and the loosest bound is the one
    worth keeping when a reader needs to check the arithmetic without trusting
    an implementation.

clopper_pearson_upper_bound
    For a BINARY loss, which is what a false-negative rate is. Inverts the
    binomial tail rather than approximating it: it is the smallest R with
    P(Bin(n, R) <= k) <= delta. Because the binomial is discrete its coverage is
    AT LEAST 1 - delta and generally above it, so it is CONSERVATIVE. (Corrected
    2026-11-24: this paragraph said "neither conservative nor anticonservative".
    The exact coverage measured at delta = 0.10 was 0.907 to 1.000 over n in
    {20, 50, 200} and R in {0.01, 0.05, 0.10, 0.20}; tests/unit/
    test_conformal_reliability_1r.py recomputes it.) It is valid only for integer
    binary events: inside control_risk it accepts BinaryEvents only and refuses
    any other evidence (NonBinaryRiskError). It used to round r_hat * n to the
    nearest count (1.05 events became 1, an anticonservative bound) and then to
    accept any r_hat * n that was whole, so two graded losses of 0.5 passed as one
    event in two trials (RISK-GRADED-AS-BINARY-1, repaired 2026-11-30).

hoeffding_bentkus_upper_bound
    For a general [0, 1] loss, combining a Hoeffding-style relative-entropy tail
    and a Bentkus binomial tail. The inversion uses max(g_h, g_b) <= delta, so
    BOTH tails must pass: it is valid but conservative, and it is NOT "the
    tighter of the two" (the min form of Bates et al. 2021 is tighter; corrected
    2026-11-30, RISK-HB-INVERSION-DOCSTRING-1). A change of inversion is a
    separately versioned numerical review, never an in-place edit.

NO EXTERNAL DEPENDENCY, per this package's contract. The binomial tail is
computed in log space from `math.lgamma`, which is in the standard library, so
nothing here requires SciPy.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

__all__ = [
    "RiskControlError",
    "BinaryEvents",
    "BoundedLosses",
    "positive_class_events",
    "bounded_unit_losses",
    "BOUND_VERSIONS",
    "hoeffding_upper_bound",
    "clopper_pearson_upper_bound",
    "hoeffding_bentkus_upper_bound",
    "binomial_cdf",
    "false_negative_risk",
    "abstention_rate",
    "risk_curve",
    "control_risk",
    "risk_control_report",
    "NonBinaryRiskError",
    "predicted_class_deferral",
    "truth_class_routing",
]

_BOUNDS = ("hoeffding", "clopper_pearson", "hoeffding_bentkus")


class RiskControlError(RuntimeError):
    """Raised when a risk-control guarantee cannot be established."""


class NonBinaryRiskError(RiskControlError, ValueError):
    """Raised when the Clopper-Pearson bound is asked to bound anything other than
    integer binary events. The bound inverts a binomial tail, so it has no meaning
    for a graded loss -- even one whose sum happens to be a whole number (two family
    losses of 0.5 are not one event in two trials; RISK-GRADED-AS-BINARY-1)."""


# The numerical identity of each bound, recorded in every certificate. A change to a bound's computation is a new
# version, never an in-place edit of an issued certificate's meaning.
BOUND_VERSIONS = {
    "hoeffding": "gvc.risk-bound/hoeffding/1",
    "clopper_pearson": "gvc.risk-bound/clopper-pearson/1 (bisection on the exact binomial tail)",
    "hoeffding_bentkus": "gvc.risk-bound/hoeffding-bentkus/1 (inversion of max(g_hoeffding, g_bentkus) <= delta)",
}


def _exact_int(v, what: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{what} must be an integer; got {v!r}")
    return int(v)


class BinaryEvents:
    """A count of binary events (failures) among independent trials, as the endpoint's eligible observations give it.

    `eligible` is the sorted tuple of eligible observation identities when the aggregator that made this object
    knew them (positive_class_events); `trials` is ALWAYS their number then, so a denominator cannot be supplied
    apart from the observations that define it (RISK-DENOMINATOR-UNBOUND-1).

    IMMUTABLE (set cd, RISK-DENOMINATOR-UNBOUND-1 reopened as an incomplete repair, ruling 0f7f6db1, section 29): the
    set ax repair validated in __init__ but left the attributes assignable, so after BinaryEvents(0, 1, eligible=('a',))
    setting trials to 1000 made control_risk certify a grid point while eligible still named one observation. Every
    attribute is now fixed at construction; assignment and deletion raise.
    """

    __slots__ = ("events", "trials", "eligible")

    def __init__(self, events, trials, eligible=None):
        events = _exact_int(events, "events")
        trials = _exact_int(trials, "trials")
        if trials <= 0 or not 0 <= events <= trials:
            raise ValueError(f"need 0 <= events <= trials and trials > 0; got {events} of {trials}")
        if eligible is not None:
            eligible = tuple(eligible)
            if len(eligible) != trials or len(set(eligible)) != len(eligible):
                raise ValueError("the eligible identities must be exactly the trials, without duplicates")
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "trials", trials)
        object.__setattr__(self, "eligible", eligible)

    def __setattr__(self, name, value):
        raise AttributeError(f"BinaryEvents is immutable; {name} was fixed when its eligible observations were bound")

    def __delattr__(self, name):
        raise AttributeError(f"BinaryEvents is immutable; {name} cannot be deleted")

    def __reduce__(self):                      # copy and pickle rebuild through the validating constructor
        return (BinaryEvents, (self.events, self.trials, self.eligible))

    @property
    def risk(self) -> float:
        return self.events / self.trials

    def __eq__(self, other):
        return isinstance(other, BinaryEvents) and (self.events, self.trials, self.eligible) == (
            other.events, other.trials, other.eligible)

    def __repr__(self):
        return f"BinaryEvents(events={self.events}, trials={self.trials})"


class BoundedLosses:
    """The mean of per-unit losses in [0, 1] over `units` independent units (a graded or family-weighted risk).
    Immutable, like BinaryEvents (set cd, RISK-DENOMINATOR-UNBOUND-1 completed)."""

    __slots__ = ("mean", "units")

    def __init__(self, mean, units):
        if isinstance(mean, (bool, np.bool_)) or not isinstance(mean, (int, float, np.integer, np.floating)):
            raise ValueError(f"mean must be a real number; got {mean!r}")
        mean = float(mean)
        if not (math.isfinite(mean) and 0.0 <= mean <= 1.0):
            raise ValueError(f"mean must be finite and lie in [0, 1]; got {mean!r}")
        units = _exact_int(units, "units")
        if units <= 0:
            raise ValueError(f"units must be positive; got {units}")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "units", units)

    def __setattr__(self, name, value):
        raise AttributeError(f"BoundedLosses is immutable; {name} was fixed at construction")

    def __delattr__(self, name):
        raise AttributeError(f"BoundedLosses is immutable; {name} cannot be deleted")

    def __reduce__(self):
        return (BoundedLosses, (self.mean, self.units))

    @property
    def risk(self) -> float:
        return self.mean

    def __repr__(self):
        return f"BoundedLosses(mean={self.mean!r}, units={self.units})"


def positive_class_events(observation_ids, labels, sets, positive_class: int = 1) -> BinaryEvents:
    """False-negative events from bound observations: the eligible trials are exactly the observations whose label is
    `positive_class`; an event is one whose prediction set omits that class.

    Identities must be unique non-blank strings; labels and sets are validated by the coverage layer's shared
    validators (no coercion of probabilities into membership, no truncation of labels). Adding observations of
    another class changes nothing; adding a covered positive adds one trial. The function makes NO independence
    judgment: what it counts is exact, and whether those trials are independent Bernoulli trials is the caller's
    declared unit, recorded in the certificate.
    """
    from genomic_variant_classifier.conformal.coverage import _validate
    ids = list(observation_ids)
    if any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("observation identities must be non-blank strings")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate observation identity")
    sets, y = _validate(sets, labels)
    if len(ids) != len(y):
        raise ValueError(f"length mismatch: {len(ids)} identities vs {len(y)} labels")
    pc = _exact_int(positive_class, "positive_class")
    if not 0 <= pc < sets.shape[1]:
        raise ValueError(f"positive_class {pc} outside [0, {sets.shape[1]})")
    eligible = [i for i, lab in zip(ids, y.tolist()) if lab == pc]
    if not eligible:
        raise ValueError("no eligible observation: a rate over an empty denominator is not a risk")
    failures = int((~sets[y == pc, pc]).sum())
    return BinaryEvents(failures, len(eligible), tuple(sorted(eligible)))


def bounded_unit_losses(unit_losses) -> BoundedLosses:
    """The mean of per-unit losses, each finite and in [0, 1], one per independent unit (for example one per family)."""
    arr = np.asarray(unit_losses)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in "fiu":
        raise ValueError("unit losses must be a non-empty one-dimensional array of real numbers")
    arr = arr.astype(float)
    if not np.isfinite(arr).all() or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("every unit loss must be finite and lie in [0, 1]")
    return BoundedLosses(float(arr.mean()), int(arr.size))


# --------------------------------------------------------------------------- #
# The binomial tail, from scratch in log space.
# --------------------------------------------------------------------------- #
def _log_binom_pmf(k_max: int, n: int, p: float) -> np.ndarray:
    """log P(Bin(n, p) == k) for every k from 0 to k_max, as one array.

    BY RECURRENCE, NOT BY GAMMA FUNCTION:

        log_pmf[0] = n * log(1 - p)
        log_pmf[i] = log_pmf[i-1] + log((n - i + 1) / i) + log(p) - log(1 - p)

    which is a single cumulative sum over a numpy array. The first draft used
    `np.vectorize(math.lgamma)`, and numpy's own documentation says np.vectorize
    "is provided primarily for convenience, not for performance" and is
    "essentially a for loop". Every tail evaluation therefore made 2(k+1)
    Python-level calls, every bisection made about fifty tail evaluations, and
    the end-to-end simulation made 8,400 bisections.

    MEASURED 2026-07-30: the recurrence is 9x faster at n=200, 19x at n=1,000
    and 31x at n=5,000, and agrees with the gamma-function form to 1.2e-11 in
    log space over 6,410 comparisons, including both degenerate values of p.

    Everything stays in log space, so a tail of 1e-300 is representable rather
    than rounding to zero on the way.
    """
    if p <= 0.0:
        v = np.full(k_max + 1, -np.inf)
        v[0] = 0.0
        return v
    if p >= 1.0:
        v = np.full(k_max + 1, -np.inf)
        if k_max >= n:
            v[n] = 0.0
        return v
    base = n * math.log1p(-p)
    if k_max <= 0:
        return np.array([base])
    i = np.arange(1.0, k_max + 1.0)
    step = np.log(n - i + 1.0) - np.log(i) + math.log(p) - math.log1p(-p)
    return np.concatenate(([base], base + np.cumsum(step)))


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) <= k), exact to floating point, no SciPy.

    Summed in log space and exponentiated once via the log-sum-exp trick, so a
    tail of 1e-300 is representable rather than rounding to zero.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    logs = _log_binom_pmf(k, n, p)
    finite = logs[np.isfinite(logs)]
    if finite.size == 0:
        return 0.0
    m = float(finite.max())
    return float(min(1.0, math.exp(m) * float(np.sum(np.exp(finite - m)))))


# --------------------------------------------------------------------------- #
# Upper confidence bounds on a risk.
# --------------------------------------------------------------------------- #
def _check_inputs(r_hat: float, n: int, delta: float) -> None:
    if not (0.0 <= r_hat <= 1.0):
        raise ValueError(f"r_hat must lie in [0, 1]; got {r_hat}")
    if n <= 0:
        raise ValueError(f"n must be positive; got {n}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie in (0, 1); got {delta}")


def hoeffding_upper_bound(r_hat: float, n: int, delta: float) -> float:
    """r_hat + sqrt(log(1/delta) / (2n)), clipped to [0, 1].

    Valid for any loss bounded in [0, 1]. Deliberately the loosest of the three:
    a reader can check it with a calculator, which is worth keeping when the
    other two require trusting an implementation of a binomial tail.
    """
    _check_inputs(r_hat, n, delta)
    return float(min(1.0, r_hat + math.sqrt(math.log(1.0 / delta) / (2.0 * n))))


def clopper_pearson_upper_bound(k: int, n: int, delta: float) -> float:
    """The exact one-sided upper limit for a BINARY loss: the smallest R with
    P(Bin(n, R) <= k) <= delta.

    Found by bisection on R. The binomial cumulative distribution function is
    non-increasing in R for fixed k, so the bisection is well posed and converges
    to machine precision in about fifty steps.

    EXACT rather than approximate: for a false-negative rate -- which is a count
    of binary events -- this is the bound to use, and it is materially tighter
    than Hoeffding at the sample sizes a gene-disjoint calibration split gives.
    """
    if k < 0 or n <= 0 or k > n:
        raise ValueError(f"need 0 <= k <= n and n > 0; got k={k}, n={n}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie in (0, 1); got {delta}")
    if k == n:
        return 1.0
    lo, hi = float(k) / n, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if binomial_cdf(k, n, mid) <= delta:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-15:
            break
    return float(hi)


def _kl_bernoulli(a: float, b: float) -> float:
    """Relative entropy between Bernoulli(a) and Bernoulli(b), in nats."""
    if b <= 0.0:
        return math.inf if a > 0.0 else 0.0
    if b >= 1.0:
        return math.inf if a < 1.0 else 0.0
    total = 0.0
    if a > 0.0:
        total += a * math.log(a / b)
    if a < 1.0:
        total += (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return total


def hoeffding_bentkus_upper_bound(r_hat: float, n: int, delta: float) -> float:
    """A Hoeffding-Bentkus upper bound for a general [0, 1] loss, in its MAX form:

        Rplus = inf { R > r_hat : max(g_hoeffding(R), g_bentkus(R)) <= delta }

    with g_hoeffding(R) = exp(-n * kl(r_hat, R)) and
    g_bentkus(R) = e * P(Bin(n, R) <= ceil(n * r_hat)).

    The maximum means BOTH tails must pass, so this is NOT the tighter of the two
    bounds (that is the min form of Bates et al. 2021): it is valid and
    conservative. Measured 2026-11-30 for binary losses over a 399-point grid of
    true risks at delta 0.05, the exact miscoverage of this form is 0.0177, 0.0176
    and 0.0111 at n 50, 200 and 1,000, against 0.0453, 0.0487 and 0.0184 for the
    min form and 0.0499, 0.0498 and 0.0500 for Clopper-Pearson. Kept as measured;
    a change of inversion is a separately versioned review (BOUND_VERSIONS).

    Both tail functions are non-increasing in R above r_hat, so their maximum is
    too and bisection is well posed. Valid for any loss in [0, 1].
    """
    _check_inputs(r_hat, n, delta)
    if r_hat >= 1.0:
        return 1.0
    k = int(math.ceil(n * r_hat))

    def tail(R: float) -> float:
        g_h = math.exp(-n * _kl_bernoulli(r_hat, R))
        g_b = math.e * binomial_cdf(k, n, R)
        return max(g_h, g_b)

    lo, hi = r_hat, 1.0
    if tail(hi) > delta:
        return 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if tail(mid) <= delta:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-15:
            break
    return float(hi)


def _upper_bound(name: str, evidence, delta: float) -> float:
    """The pointwise upper bound for one grid point's typed evidence. Clopper-Pearson takes integer events only."""
    if name == "clopper_pearson":
        if not isinstance(evidence, BinaryEvents):
            raise NonBinaryRiskError(
                f"clopper_pearson bounds integer binary events, but this grid point carries {evidence!r}. A graded or "
                "family-weighted loss is not a binomial experiment even when its sum is whole; use 'hoeffding_bentkus'.")
        return clopper_pearson_upper_bound(evidence.events, evidence.trials, delta)
    if isinstance(evidence, BinaryEvents):
        r_hat, n = evidence.risk, evidence.trials
    elif isinstance(evidence, BoundedLosses):
        r_hat, n = evidence.mean, evidence.units
    else:
        raise ValueError(f"a grid point's evidence must be BinaryEvents or BoundedLosses; got {evidence!r}")
    if name == "hoeffding":
        return hoeffding_upper_bound(r_hat, n, delta)
    if name == "hoeffding_bentkus":
        return hoeffding_bentkus_upper_bound(r_hat, n, delta)
    raise ValueError(f"unknown bound {name!r}; expected one of {_BOUNDS}")


# --------------------------------------------------------------------------- #
# The risks this project actually cares about.
# --------------------------------------------------------------------------- #
def false_negative_risk(sets: np.ndarray, y: np.ndarray,
                        positive_class: int = 1) -> float:
    """The fraction of TRULY POSITIVE rows whose prediction set omits the
    positive class -- a pathogenic variant the screen did not flag.

    Computed over the positive rows only, which is the point: a marginal error
    rate on a cohort that is 90 per cent benign is dominated by the benign rows
    and can look excellent while missing most of the pathogenic ones.

    Returns NaN when the cohort contains no positive row. A rate over an empty
    denominator is not zero, and reporting zero would read as perfect
    sensitivity on a cohort that never tested it.

    Inputs are VALIDATED by the coverage layer's shared validators, never coerced:
    a set is boolean (or integer 0/1) membership and a label an integer class
    (RISK-SET-MEMBERSHIP-COERCION-1: probabilities used to become membership and a
    label of 1.9 class 1). A certificate is computed from positive_class_events,
    which also keeps the eligible identities; this function is descriptive.
    """
    from genomic_variant_classifier.conformal.coverage import _validate
    sets, y = _validate(sets, y)
    pc = _exact_int(positive_class, "positive_class")
    if not (0 <= pc < sets.shape[1]):
        raise ValueError(f"positive_class {pc} outside [0, {sets.shape[1]})")
    positive = y == pc
    if not positive.any():
        return float("nan")
    return float(np.mean(~sets[positive, pc]))


def abstention_rate(sets: np.ndarray) -> float:
    """The fraction of rows whose prediction set is EMPTY.

    Reported beside every risk because the two trade off directly: a procedure
    can drive any error rate to zero by abstaining on everything, and a risk
    figure quoted without its abstention rate does not say whether that is what
    happened. Membership is validated, not coerced.
    """
    from genomic_variant_classifier.conformal.coverage import _membership
    sets = _membership(sets)
    if sets.ndim != 2 or sets.shape[0] == 0:
        raise ValueError("sets must be a non-empty (n, K) membership matrix")
    return float(np.mean(sets.sum(axis=1) == 0))


# --------------------------------------------------------------------------- #
# The search.
# --------------------------------------------------------------------------- #
def risk_curve(lambdas, risk_fn) -> np.ndarray:
    """Evaluate `risk_fn` at each lambda, in the given order."""
    return np.asarray([float(risk_fn(float(l))) for l in lambdas], dtype=float)


def _increases(values: np.ndarray) -> dict:
    rises = np.diff(values)
    up = rises[rises > 0]
    return {"count": int(up.size), "largest": (float(up.max()) if up.size else 0.0)}


def control_risk(lambdas, evidence, alpha: float, delta: float, *, unit: str,
                 bound: str = "hoeffding_bentkus", grid_reference: str | None = None) -> dict:
    """Certify the frozen grid's suffix whose upper bounds all lie strictly below alpha, by fixed-sequence testing
    from the largest lambda downward, and report every quantity the certificate rests on.

    lambdas   the frozen grid, strictly ascending and finite (a NaN or an infinity is refused).
    evidence  one BinaryEvents or BoundedLosses per grid point, made from the eligible observations of the endpoint
              (positive_class_events, bounded_unit_losses): the denominator is never a free argument.
    unit      the declared independent unit behind every pointwise bound (for example 'variant' or 'family').
    grid_reference  where the grid was frozen (for example a freeze manifest's SHA-256). The grid digest the report
              computes establishes the grid's identity only; its chronology is the freeze's.

    Returns schema gvc.risk-control/2. `pointwise_pass[i]` says only that grid point i's bound is below alpha;
    `certified_mask[i]` says the procedure certified it. A pointwise pass beyond a stopping failure is NOT certified
    (RISK-CONTROLS-POINTWISE-MASK-1: the old `controls` field was the pointwise mask and is gone). `index_hat` is the
    smallest certified index (lambda_hat), None when nothing is certified -- a legitimate answer, not an error.
    The strict comparison upper < alpha is kept, at equality too.
    """
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must name the independent unit behind each pointwise bound")
    lam = np.asarray(lambdas)
    if lam.ndim != 1 or lam.size == 0 or lam.dtype.kind not in "fiu":
        raise ValueError("lambdas must be a non-empty one-dimensional array of real numbers")
    lam = lam.astype(float)
    if not np.isfinite(lam).all():
        raise ValueError("the grid contains a non-finite lambda")
    if np.any(np.diff(lam) <= 0):
        raise ValueError("lambdas must be strictly ascending")
    ev = list(evidence)
    if len(ev) != lam.size:
        raise ValueError(f"length mismatch: {lam.size} lambdas against {len(ev)} evidence entries")
    for e in ev:
        if not isinstance(e, (BinaryEvents, BoundedLosses)):
            raise ValueError(f"a grid point's evidence must be BinaryEvents or BoundedLosses; got {e!r}")
    if isinstance(alpha, (bool, np.bool_)) or not (math.isfinite(float(alpha)) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be finite and lie in (0, 1); got {alpha}")
    if isinstance(delta, (bool, np.bool_)) or not (math.isfinite(float(delta)) and 0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must be finite and lie in (0, 1); got {delta}")
    if bound not in _BOUNDS:
        raise ValueError(f"unknown bound {bound!r}; expected one of {_BOUNDS}")
    if grid_reference is not None and (not isinstance(grid_reference, str) or not grid_reference.strip()):
        raise ValueError("grid_reference must be a non-blank string when given")
    alpha, delta = float(alpha), float(delta)

    risks = np.asarray([e.risk for e in ev], dtype=float)
    upper = np.asarray([_upper_bound(bound, e, delta) for e in ev], dtype=float)
    passed = upper < alpha
    start = lam.size
    while start > 0 and passed[start - 1]:
        start -= 1
    certified = np.arange(lam.size) >= start
    idx = start if start < lam.size else None
    grid_digest = hashlib.sha256(np.ascontiguousarray(lam, dtype="<f8").tobytes()).hexdigest()
    return {
        "schema": "gvc.risk-control/2",
        "procedure": "fixed-sequence testing on a frozen grid, from the largest lambda downward",
        "grid": {"sha256_float64_le": grid_digest, "size": int(lam.size), "direction": "ascending; tested from the last",
                 "reference": grid_reference,
                 "identity_note": "the digest identifies the grid; chronology is the freeze named by reference"},
        "bound": bound,
        "bound_version": BOUND_VERSIONS[bound],
        "unit": unit,
        "alpha": alpha,
        "delta": delta,
        "lambdas": lam,
        "risks": risks,
        "trials": [int(e.trials) if isinstance(e, BinaryEvents) else int(e.units) for e in ev],
        "events": [int(e.events) if isinstance(e, BinaryEvents) else None for e in ev],
        "upper_bounds": upper,
        "pointwise_pass": passed,
        "certified_mask": certified,
        "index_hat": idx,
        "stopping_failure": (start - 1 if start else None),
        "lambda_hat": (float(lam[idx]) if idx is not None else None),
        "risk_at_lambda_hat": (float(risks[idx]) if idx is not None else None),
        "upper_at_lambda_hat": (float(upper[idx]) if idx is not None else None),
        "empirical_risk_increases": _increases(risks),
        "upper_bound_increases": _increases(upper),
        "guarantee": ("P(any certified grid point has risk > alpha) <= delta, for the frozen grid and the declared unit"
                      if idx is not None else "no grid point is certified"),
    }


def risk_control_report(lambdas, evidence, alpha: float, delta: float, *, unit: str,
                        bound: str = "hoeffding_bentkus", grid_reference: str | None = None,
                        abstentions=None) -> dict:
    """`control_risk` plus the abstention rate at each lambda, when supplied.

    A risk figure without its abstention rate does not say whether the procedure
    controlled the error or simply declined to answer, so the two are reported
    together or the caller is told the second is missing. Each abstention rate is
    a fraction: finite and in [0, 1], or the report refuses (RISK-ABSTENTION-RANGE-1).
    """
    out = control_risk(lambdas, evidence, alpha, delta, unit=unit, bound=bound, grid_reference=grid_reference)
    if abstentions is None:
        out["abstention"] = None
        out["abstention_note"] = (
            "not supplied; a risk controlled by abstaining is not a risk "
            "controlled, and this report cannot tell which happened")
        return out
    a = np.asarray(abstentions)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"abstentions must be real numbers; got dtype {a.dtype}")
    a = a.astype(float)
    if a.shape != out["lambdas"].shape:
        raise ValueError(
            f"abstentions has shape {a.shape}, expected "
            f"{out['lambdas'].shape}")
    if not np.isfinite(a).all() or np.any(a < 0.0) or np.any(a > 1.0):
        raise ValueError("every abstention rate must be finite and lie in [0, 1]")
    out["abstention"] = a
    i = out["index_hat"]
    out["abstention_at_lambda_hat"] = (float(a[i]) if i is not None else None)
    out["abstention_note"] = None
    return out


# --------------------------------------------------------------------------- #
# Fixed-quota predicted-class deferral (2026-11-24) -- DESCRIPTIVE, NOT RISK CONTROL
# --------------------------------------------------------------------------- #
# A review budget is a workload policy, not an error bound: nothing below gives a
# guarantee on any risk. It is the operational baseline the threshold-aware
# selective-prediction study (BioData Mining, 2026) reduces to: with a fixed quota
# per PREDICTED class, deferring by its threshold-rescaled entropy and deferring by
# distance to the threshold choose the same rows, so the simpler rule is the one
# kept. Thresholds and quotas are declared inputs, never fitted on the rows they
# route.
def _scores_and_threshold(scores, threshold) -> np.ndarray:
    s = np.asarray(scores)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty one-dimensional array")
    if s.dtype.kind not in "fiu":
        raise ValueError(f"scores must be real numbers; got dtype {s.dtype}")
    s = s.astype(float)
    if not np.isfinite(s).all() or np.any(s < 0.0) or np.any(s > 1.0):
        raise ValueError("scores must be finite and lie in [0, 1]")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)) or not (
            math.isfinite(float(threshold)) and 0.0 < float(threshold) < 1.0):
        raise ValueError(f"threshold must be a declared number strictly inside (0, 1); got {threshold!r}")
    return s


def _quota(count: int, fraction) -> int:
    """floor(count * fraction) in EXACT arithmetic on the fraction as declared.

    The float product is not: 100 * 0.29 is 28.999999999999996 and floors to 28.
    A float is read through its shortest decimal representation (str), which is
    the number the caller wrote; a fractions.Fraction is taken as it is.
    """
    from fractions import Fraction
    if isinstance(fraction, bool):
        raise ValueError("a deferral fraction must be a number, not a boolean")
    if isinstance(fraction, Fraction):
        f = fraction
    elif isinstance(fraction, (int, float, np.floating, np.integer)) and math.isfinite(float(fraction)):
        f = Fraction(str(float(fraction))) if isinstance(fraction, (float, np.floating)) else Fraction(int(fraction))
    else:
        raise ValueError(f"a deferral fraction must be a finite number; got {fraction!r}")
    if not (0 <= f <= 1):
        raise ValueError(f"a deferral fraction must lie in [0, 1]; got {fraction!r}")
    return math.floor(count * f)


def predicted_class_deferral(scores, threshold: float, *, negative_fraction,
                             positive_fraction) -> np.ndarray:
    """Defer, within each PREDICTED class, the rows nearest the declared threshold.

    A row is predicted positive when score >= threshold. In each predicted class
    floor(count * fraction) rows are deferred (True); the rest are accepted.

    THE ORDERING IS EXACT. Rows predicted negative are taken in DESCENDING score,
    rows predicted positive in ASCENDING score, ties by ascending row index. It is
    not |score - threshold|: that subtraction rounds distinct scores to one value
    (measured: 1e-20, 2e-20 and 3e-20 against 0.5 all give 0.5), after which the
    tie-break defers the row FARTHEST from the threshold. Both 2026-11-21 research
    packages did exactly that.
    """
    s = _scores_and_threshold(scores, threshold)
    t = float(threshold)
    defer = np.zeros(s.size, dtype=bool)
    neg = np.flatnonzero(s < t)
    pos = np.flatnonzero(s >= t)
    k_neg = _quota(neg.size, negative_fraction)
    k_pos = _quota(pos.size, positive_fraction)
    if k_neg:
        defer[neg[np.lexsort((neg, -s[neg]))][:k_neg]] = True
    if k_pos:
        defer[pos[np.lexsort((pos, s[pos]))][:k_pos]] = True
    return defer


def truth_class_routing(labels, scores, deferred, threshold: float) -> dict:
    """What routing did to each TRUE class -- the denominators kept apart.

    For true class c with n_c rows: acceptance_rate = P(accepted | Y = c);
    wrong_automatic_per_class = P(accepted and predicted != c | Y = c) -- for the
    pathogenic class this is the share of all pathogenic rows automatically called
    benign; wrong_rate_among_accepted = P(predicted != c | Y = c, accepted), None
    when nothing of that class was accepted (a rate over an empty denominator is
    not zero). A class with no rows is reported with status 'no_observations' and
    no rates. Descriptive only: no bound on any of these is implied.
    """
    s = _scores_and_threshold(scores, threshold)
    y = np.asarray(labels)
    d = np.asarray(deferred)
    if y.shape != s.shape or d.shape != s.shape:
        raise ValueError("labels, scores and deferred must be aligned one-dimensional arrays")
    if y.dtype.kind not in "iu" or np.any((y != 0) & (y != 1)):
        raise ValueError("labels must be integers 0 or 1; define the evaluation population upstream")
    if d.dtype != np.bool_:
        raise ValueError(f"deferred must be a boolean mask; got dtype {d.dtype}")
    predicted = (s >= float(threshold)).astype(int)
    accepted = ~d
    out = {"threshold": float(threshold), "n_rows": int(s.size),
           "accepted_fraction": float(accepted.mean()),
           "interpretation": "descriptive_routing_not_risk_control", "classes": {}}
    for c in (0, 1):
        m = y == c
        n_c = int(m.sum())
        if n_c == 0:
            out["classes"][c] = {"status": "no_observations", "n_total": 0, "n_accepted": 0,
                                 "n_deferred": 0, "n_wrong_automatic": 0, "acceptance_rate": None,
                                 "wrong_automatic_per_class": None,
                                 "wrong_rate_among_accepted": None}
            continue
        acc = accepted & m
        wrong = acc & (predicted != c)
        n_acc = int(acc.sum())
        out["classes"][c] = {
            "status": "observed", "n_total": n_c, "n_accepted": n_acc,
            "n_deferred": n_c - n_acc, "n_wrong_automatic": int(wrong.sum()),
            "acceptance_rate": n_acc / n_c,
            "wrong_automatic_per_class": int(wrong.sum()) / n_c,
            "wrong_rate_among_accepted": (int(wrong.sum()) / n_acc) if n_acc else None,
        }
    return out
