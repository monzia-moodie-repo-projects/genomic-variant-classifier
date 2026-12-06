# Statistical Inference Policy

**Status:** adopted 2026-12-06 (owner answer to question 1 of evaluation ch, and owner rulings 8c4fbb16, b90a0592,
0f7f6db1, 9e4b64f3 and 04a8a30e; the last supersedes the earlier choice of a Hoeffding-Bentkus default by C1).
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
| **Default (primary fixed-sample instrument)** | **C1, the convex stop-loss bound**: P(S <= s) <= C1(s; n, p) = inf over t > s of E[(t - B)+] / (t - s), B ~ Binomial(n, p), p the average of the unit means, inverted in exact rational arithmetic at alpha/2 per tail, the lower endpoint by reflection x -> 1 - x (ruling 04a8a30e, R1) | adopted; implementation in the qualification unit |
| Direct risk decision | The strict test C1(s; n, r) < delta at the contracted risk limit r, equivalently s < c*(n, r, delta) = t* - E[(t* - B)+] / delta with t* the smallest t such that P(B <= t) >= delta (one exact critical sum per design, shared by every compatible policy); a cutoff of zero means no observed sum can certify (ruling 04a8a30e, Part II) | adopted design; a separately versioned numerical policy, never a silent change to a historical `upper < alpha` certificate |
| Historical and successor Hoeffding-Bentkus | The maximum and ceiling form (exact historical replay); the minimum form with the ceiling or log-linear interpolation e F(k)^(1 - theta) F(k + 1)^theta (ruling 0f7f6db1, section 4) | preserved under their own versions; references |
| Independent mathematical reference | The relative-entropy (Kullback-Leibler, KL) interval exp(-n kl(mean, p)) <= alpha/2 per tail: a NUMERICALLY INVERTED relative-entropy bound, not a closed-form interval | reference and conservative fallback; endpoints certified (section 1.3) |
| Variance-adaptive alternative | Maurer and Pontil (2009), Theorem 11, for a prespecified low-variance bounded comparison | qualified separately |
| Regression comparator | Ordinary Hoeffding interval: mean +/- sqrt(log(2/alpha) / (2n)) | comparator only |

C1 is never larger than the relative-entropy tail or the Bentkus tail (a supporting line of the convex stop-loss
function lies below the indicator 1{x <= s}; evaluation ci, R1: 33,340 measured cases), so the earlier three-way envelope
min{KL, log-linear Bentkus, C1} equals C1 and is withdrawn. Scope: C1 is the optimal bound WITHIN the convex-majorant
construction with the binomial comparison law; it is not the worst-case probability over all independent bounded
distributions (genuinely binary units admit a narrower bound, section 2). Its certification needs no logarithm. No
historical risk-control record changes.

### 1.1 Why the Hoeffding-Bentkus minimum form (a reference) is valid for heterogeneous units

Both tails bound the SAME event, so taking their minimum costs no multiplicity. The relative-entropy tail holds for the
average of independent [0, 1] variables with average mean p (Hoeffding 1963, Theorem 1). Bentkus (2004, Theorem 1.2)
bounds the tail of a sum of martingale differences with -p_k <= X_k <= 1 - p_k by e times the binomial tail at the
AVERAGE p, at a non-integer argument through the log-concave hull of its equation (1.8), which is the log-linear
interpolation above; the ceiling form is a conservative special case. It too holds without identical distribution. The
historical "maximum" form (both tails must pass) remains valid and more conservative. Several valid upper bounds of the
SAME tail event may be minimized without a multiplicity correction; this does not extend to choosing among empirical
Bernstein, bootstrap or other procedures with different rejection events.

### 1.2 Measured behaviour (evaluation ch, 2026-12-06; replay seed 20261206)

- Over the owner's 16 designs (n = 6, 30, 100, 1,000 against four worlds; 1,000 replicates each), the Hoeffding-Bentkus
  interval lay inside the relative-entropy interval in 1,000 of 1,000 replicates in every design, narrower by 0.0 to
  0.5 per cent at n = 6, 0.3 to 6.3 per cent at n = 30, 2.1 to 9.4 per cent at n = 100 and 9.0 to 12.0 per cent at
  n = 1,000; empirical coverage was at least 0.973 throughout.
- Exact Poisson-binomial enumeration (n up to 6, success probabilities on a grid including 0, 0.9495 and 1) gave a worst
  one-sided error of 0.015625, below the per-tail level 0.025.

### 1.3 Endpoint certification (mandatory for scientific use)

An endpoint computed by bisection in binary64 is a qualified number only after certification: of 606 relative-entropy
endpoints in the owner's grid, 86 were not certified by interval arithmetic (by up to 56 units in the last place), so a
final nextafter() is not enough. Four responsibilities are kept apart (ruling 0f7f6db1, section 7): approximation (a fast
estimate), enclosure (a bound on the actual tail probability: exact rational binomial arithmetic, logarithms enclosed by
the neighbours of a correctly rounded Decimal.ln and combined in exact Fraction arithmetic; C1 and the binomial tails
are exact rationals and need none), certification (the returned endpoint is conservative: a point of an exact rational
grid at which the exact tail passes; a claim that it is the SMALLEST such grid point also certifies that its predecessor
fails, and a numerical guide may propose the index but never decide it; ruling 04a8a30e, section 6) and serialization (the
endpoint is stored as an exact rational or as a separately qualified outward-rounded value; converting a certified
rational back to binary64 can round it inward).

`BOUND_VERSIONS` (conformal/risk_control.py) must identify the whole combination, so that a new numerical implementation
never inherits a historical identity: the mathematical bound (relative entropy, Hoeffding-Bentkus, C1, heterogeneous
Bernoulli), the
interpolation (ceiling or log-linear), the error budget (an exact rational allocation), the arithmetic (certified grid or
historical binary64), the endpoint representation (rational or outward-rounded) and the statistical design (independent
heterogeneous bounded units). A result records its certificate (method version, population and evidence digests, the
endpoint and alpha as integer numerator and denominator, the arithmetic policy and a verification receipt from the
project's existing evidence process). Exact integer arithmetic is the oracle for moderate n; a scalable log-domain or
interval implementation is qualified against it before use at genome scale.

### 1.4 What it does not establish

Independence of the units (that is the population and split authorities' qualification), a guarantee for a population
other than the one the units were sampled from, or anything about a dependent cross-fitted loss (section 4).

## 2. Binary risks: the binomial scope

Clopper-Pearson inverts a Binomial(n, R) tail and is exact only for IDENTICALLY distributed independent trials. For
independent heterogeneous trials it can undercover: with P(Y1 = 1) = 1 and P(Y2 = 1) = 0.9495 its false-certificate
probability is 0.0505 against delta 0.05 (`RISK-BERNOULLI-HOMOGENEITY-SCOPE-1`, registered with an executable witness
in `docs/census/REGISTERED_DEFECTS_cd.json`). A risk whose endpoint is binary BY CONSTRUCTION over independent,
possibly heterogeneous units uses the Buehler-optimal heterogeneous Bernoulli bound (Hoeffding 1956; Bancal and Sekatski,
Corollary 1; ruling 04a8a30e, R2): for a one-sided error delta <= 1/4 the upper limit is 1 at s = n events, exactly
1 - delta/n at s = n - 1, and the Clopper-Pearson limit for s <= n - 2; the lower limit by reflection; above 1/4 the
region-reduced supremum is inverted. The method follows the declared data-generating design, never the observed values:
bounded losses that happen to be 0 or 1, rows of one dependent gene, and ratio risks are not independent Bernoulli
trials. The repair of `RISK-BERNOULLI-HOMOGENEITY-SCOPE-1` requires this design qualification as well as the bound, and
binds the exact observed sum (never a rounded mean multiplied by n). `conformal/risk_control.py` keeps its one-sided maximum-form Hoeffding-Bentkus bound as version 1; a change of inversion
is a separately versioned review (`BOUND_VERSIONS`). Risk evidence (`BinaryEvents`, `BoundedLosses`) is immutable after
validation (set cd: `RISK-DENOMINATOR-UNBOUND-1` reopened as an incomplete repair and completed).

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

## 5. Conformal ranks, units and multiplicity

- Every conformal rank comes from one authority (`conformal/rank_policy.py`): a declared alpha of at most six decimal
  places (`decimal-micro-v1`), an exact derived allocation with its rule (`exact-rational-v1`, for example a Bonferroni
  share 0.05 / 3 = 1/60, never rounded), or the historical binary64 evaluation for an explicit replay
  (`legacy-binary64-v1`). The policy and the rank used are recorded beside every threshold.
- The exchangeable unit of a conformal guarantee is the unit ranked (`CONFORMAL-CALIBRATION-UNIT-MISMATCH-1`, repaired in
  set cd). A new calibration declares, separately, its biological grouping, its member identity, its sampling target and
  its method (`conformal/group_calibration.py`, ruling 9e4b64f3): hierarchical conformal prediction for a uniformly chosen
  member of a new group (preferred), a recorded random member (the comparator), the group maximum for every member of a
  new group, the group fraction for at least a fraction 1 - beta of a new group, and two class targets that are never
  reported as each other (a class-bearing group then a class member; a group and member conditional on the class).
  Row-ranked calibration is a historical replay or a forensic inspection only. These guarantees are marginal; a
  calibration-conditional statement uses the binomial rank (`training_conditional_rank`) only when the scalar group
  scores are independent and identically distributed given the frozen proper-training information. Finite
  exchangeability alone does not suffice (ruling 04a8a30e, section 20: 1,001 exchangeable strata split 1,000 to one; the
  rank 916 covers the target with probability 916/1001 < 0.95). A randomized split of a sealed finite frame is a
  different target with an exact hypergeometric rank (951 in that example), and a statement about several new groups at
  once uses a batch construction (both research, section 6).
- Choosing among calibration methods by their results on the same calibration observations voids each method's
  guarantee; the method is fixed in the experiment contract before the calibration outcomes are seen.
- APS (adaptive prediction sets) ties are a declared policy, because a tie policy changes the score and the set
  geometry: ordered with a stable sort (`stable-v1`, the conventional baseline and default), strict-mass (`strict-v1`, a
  comparator that is not oracle-pivotal), probability-block (`block-v1`, oracle-pivotal and tie-symmetric, a
  qualification candidate) and the historical order (`legacy`); RAPS (regularized APS) ranks follow the policy and refuse
  a negative penalty. A tie-equivariant score does not make a tie-closed region under classwise thresholds.
- Error budgets across a family of claims are allocated exactly (`DerivedAlpha.bonferroni`, `DerivedAlpha.share`).

## 6. Adopted refinements and approved research (rulings 0f7f6db1, 9e4b64f3 and 04a8a30e)

- Missing evidence: the one-sided contrast intervals ([a - 1, a] when only the candidate loss a is observed, [-b, 1 - b]
  when only the baseline b is) and the exact area under the receiver operating characteristic curve (AUROC) completion
  bounds (missing positive scores set to 1 for the maximum, to 0 for the minimum, and the reverse for negatives) are
  adopted; they are finite-population identification bounds, not confidence intervals.
- Computational repetitions on a frozen dataset share one conditional mean, so error spending and betting confidence
  sequences are approved research for computational precision only, never for biological generalization; a fold is not
  a repetition. One terminal analysis spends the whole budget; several prespecified inferential looks spend alpha times
  1/(j(j + 1)) at look j < K and alpha/K at look K (summing to alpha exactly), or another rational weight vector frozen
  before the repetitions; an adaptive number of looks uses a confidence sequence (ruling 04a8a30e, R3). An examination at
  n consumes the first n PLANNED repetitions of a frozen randomized roster, never the first n arrivals: when zeros finish
  first, the first ten of twenty arrivals are all zero with probability 308333/524288 and the C1 upper limit 0.2589
  excludes the true mean 0.5. A transient failure is retried as the same repetition with its attempt history.
- Finite-population inference (research, ruling 04a8a30e): a complete census is an exact descriptive quantity; a uniform
  sample without replacement from a sealed frame uses exact hypergeometric inversion for binary outcomes and the
  finite-population C1 comparison (an extremal frame of ones, one residual value and zeros) for graded outcomes, with the
  deterministic completion bounds; stratified zero-finding audits use the worst-case defect allocation; prespecified
  sequential audits use the exact hypergeometric path recursion. None replaces an exhaustive verification that an
  admission contract requires, and none generalizes beyond the sealed frame.
- Calibration-conditional group risk (research, ruling 04a8a30e): over a score family fixed before calibration, the
  smallest threshold whose group-normalized miscoverage sum passes the strict C1 test, found as a weighted quantile
  (calibration mass > G - c*(G, epsilon, delta)); a universal set is reported as structurally valid, never as certified
  precision. Exact rationals beyond the interpreter's decimal conversion limit travel as a versioned hexadecimal encoding
  or a reconstructible recipe; the limit is never disabled.
- Predictive values depend on prevalence: under label shift a positive predictive value floor is assessed at the lowest
  contracted prevalence and a negative predictive value floor at the highest (research; Black Box Shift Estimation is a
  starting instrument whose assumptions are fragile for genomic ascertainment).
- Hierarchical predictive inference (research): weighted hierarchical calibration with an independently justified
  test-mass bound (a gene-balanced target over canonical components), exact batch ranks for several new groups, a joint
  class-profile group score, conservative calibration from score enclosures, and selection-conditional inference.

## References

- Angelopoulos, Bates, Candes, Jordan, Lei (2025). Learn then Test: calibrating predictive algorithms to achieve risk
  control. Annals of Applied Statistics, 1641-1662.
- Bancal, Sekatski (2022). Simple Buehler-optimal confidence intervals on the average success probability of independent
  Bernoulli trials. arXiv:2212.12558.
- Bates, Angelopoulos, Lei, Malik, Jordan (2021). Distribution-free, risk-controlling prediction sets. Journal of the
  Association for Computing Machinery 68(6).
- Bentkus (2004). On Hoeffding's inequalities. Annals of Probability 32(2), 1650-1673.
- Dunn, Wasserman, Ramdas (2023). Distribution-free prediction sets for two-layer hierarchical models. Journal of the
  American Statistical Association.
- Hoeffding (1956). On the distribution of the number of successes in independent trials. Annals of Mathematical
  Statistics 27, 713-721.
- Lee, Barber, Willett. Distribution-free inference with hierarchical data. arXiv:2306.06342.
- Romano, Sesia, Candes (2020). Classification with valid and adaptive coverage. Advances in Neural Information
  Processing Systems.
- Hoeffding (1963). Probability inequalities for sums of bounded random variables. Journal of the American Statistical
  Association 58, 13-30.
- Maurer, Pontil (2009). Empirical Bernstein bounds and sample variance penalization. Conference on Learning Theory.
- Vovk (2012). Conditional validity of inductive conformal predictors. Proceedings of Machine Learning Research 25.
- Waudby-Smith, Ramdas (2020). Confidence sequences for sampling without replacement. Advances in Neural Information
  Processing Systems 33.
- Waudby-Smith, Ramdas (2024). Estimating means of bounded random variables by betting. Journal of the Royal Statistical
  Society Series B 86(1), 1-27.
