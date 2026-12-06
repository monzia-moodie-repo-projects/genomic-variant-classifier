# Statistical Inference Policy

**Status:** adopted 2026-12-06 (owner answer to question 1 of evaluation ch, and owner rulings 8c4fbb16 and b90a0592).
The methods below without a repository implementation are implemented by the separately reviewable statistical-method
qualification unit (ruling b90a0592, section 25.1); until then no claim may cite an interval this document names but the
code does not compute.
**Author:** Monzia Moodie

This standard names, for each inferential question the platform asks, the default method, its reference and comparator,
the assumptions under which it is valid, and what it does not establish. A method outside its stated scope is not a
weaker version of the method; it is a different, unqualified procedure.

## 1. Bounded means of independent units (the default interval)

**Question.** A two-sided confidence interval for the equal-weight average of the means of n independent units, each
observation lying in a known bounded range rescaled to [0, 1] (for example a per-gene loss difference, a per-family
coverage indicator or a per-unit error rate). The units need NOT be identically distributed.

| Role | Method | Status |
|---|---|---|
| **Default** | **Two-sided Hoeffding-Bentkus interval, minimum form**: each endpoint at level alpha/2 inverts the minimum of the relative-entropy (Chernoff-Hoeffding) tail exp(-n kl(mean, p)) and the Bentkus tail e P(Bin(n, p) <= ceil(n mean)), the lower endpoint by reflection x -> 1 - x | adopted; implementation in the qualification unit |
| Closed-form reference | Two-sided relative-entropy (Kullback-Leibler, KL) interval: exp(-n kl(mean, p)) <= alpha/2 per tail | reference only; its binary64 endpoints must be certified (section 1.3) |
| Regression comparator | Ordinary Hoeffding interval: mean +/- sqrt(log(2/alpha) / (2n)) | comparator only |

### 1.1 Why the minimum form is valid for heterogeneous units

Both tails bound the SAME event, so taking their minimum costs no multiplicity. The relative-entropy tail holds for the
average of independent [0, 1] variables with average mean p (Hoeffding 1963, Theorem 1). Bentkus (2004, Theorem 1.2)
bounds the tail of a sum of martingale differences with -p_k <= X_k <= 1 - p_k by e times the binomial tail at the
AVERAGE p (with the log-concave hull at a non-integer argument, which the ceiling makes conservative), so it too holds
without identical distribution. The historical "maximum" form (both tails must pass) remains valid and more conservative.

### 1.2 Measured behaviour (evaluation ch, 2026-12-06; replay seed 20261206)

- Over the owner's 16 designs (n = 6, 30, 100, 1,000 against four worlds; 1,000 replicates each), the Hoeffding-Bentkus
  interval lay inside the relative-entropy interval in 1,000 of 1,000 replicates in every design, narrower by 0.0 to
  0.5 per cent at n = 6, 0.3 to 6.3 per cent at n = 30, 2.1 to 9.4 per cent at n = 100 and 9.0 to 12.0 per cent at
  n = 1,000; empirical coverage was at least 0.973 throughout.
- Exact Poisson-binomial enumeration (n up to 6, success probabilities on a grid including 0, 0.9495 and 1) gave a worst
  one-sided error of 0.015625, below the per-tail level 0.025.

### 1.3 Endpoint certification

An endpoint computed by bisection in binary64 is a qualified number only after certification: of 606 relative-entropy
endpoints in the owner's grid, 86 were not certified by interval arithmetic (by up to 56 units in the last place). The
qualification unit certifies each endpoint (interval arithmetic at high precision) and widens it outward until certified.

### 1.4 What it does not establish

Independence of the units (that is the population and split authorities' qualification), a guarantee for a population
other than the one the units were sampled from, or anything about a dependent cross-fitted loss (section 4).

## 2. Binary risks: the binomial scope

Clopper-Pearson inverts a Binomial(n, R) tail and is exact only for IDENTICALLY distributed independent trials. For
independent heterogeneous trials it can undercover: with P(Y1 = 1) = 1 and P(Y2 = 1) = 0.9495 its false-certificate
probability is 0.0505 against delta 0.05 (`RISK-BERNOULLI-HOMOGENEITY-SCOPE-1`, registered with an executable witness
in `docs/census/REGISTERED_DEFECTS_cd.json`). A binary risk over heterogeneous units uses section 1's interval.
`conformal/risk_control.py` keeps its one-sided maximum-form Hoeffding-Bentkus bound as version 1; a change of inversion
is a separately versioned review (`BOUND_VERSIONS`).

## 3. Paired comparisons and nulls

- The exact sign-flip test is exact under the SHARP null that the two arms' losses are exchangeable within each unit
  (which implies a symmetric paired difference). It is not a test of the weak null of equal means: under a zero-mean
  asymmetric difference (+1/9 with probability 0.9, -1 with probability 0.1) it rejects at 0.531 (n = 6), 0.430 (n = 8)
  and 0.283 (n = 12) at level 0.05. Below six units, report the p-value and the minimum attainable p-value.
- The weak null of equal means uses section 1's interval on the paired differences rescaled to [0, 1].
- A variance-adaptive alternative is the empirical Bernstein bound of Maurer and Pontil (2009, Theorem 11), valid for
  independent units, qualified separately. A predictable plug-in empirical Bernstein bound with one conditional mean is
  NOT used for an average of heterogeneous unit means (withdrawn in evaluation cg: coverage 0.0 at n = 1,000 and 3,000 in
  an ordered heterogeneous design).

## 4. Dependence

Cross-fitted or cross-validated losses are not independent across folds; their inference needs a separate dependence
qualification (ruling b90a0592, section 15) and never inherits section 1's validity.

## 5. Conformal ranks and multiplicity

- Every conformal rank comes from one authority (`conformal/rank_policy.py`): a declared alpha of at most six decimal
  places (`decimal-micro-v1`), an exact derived allocation with its rule (`exact-rational-v1`, for example a Bonferroni
  share 0.05 / 3 = 1/60, never rounded), or the historical binary64 evaluation for an explicit replay
  (`legacy-binary64-v1`). The policy and the rank used are recorded beside every threshold.
- The exchangeable unit of a conformal guarantee is the unit ranked: a guarantee for a new gene ranks genes
  (`conformal/grouped.py`), not variant rows (`CONFORMAL-CALIBRATION-UNIT-MISMATCH-1`).
- Error budgets across a family of claims are allocated exactly (`DerivedAlpha.bonferroni`, `DerivedAlpha.share`).

## References

- Bates, Angelopoulos, Lei, Malik, Jordan (2021). Distribution-free, risk-controlling prediction sets. Journal of the
  Association for Computing Machinery 68(6).
- Bentkus (2004). On Hoeffding's inequalities. Annals of Probability 32(2), 1650-1673.
- Hoeffding (1963). Probability inequalities for sums of bounded random variables. Journal of the American Statistical
  Association 58, 13-30.
- Maurer, Pontil (2009). Empirical Bernstein bounds and sample variance penalization. Conference on Learning Theory.
