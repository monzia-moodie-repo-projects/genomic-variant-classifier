"""End-to-end conformal calibration of a COMPLETED run's bound split predictions, and a separate forensic inspection of
legacy unbound files (from-scratch numpy).

THE SCIENTIFIC PATH (set ax, 2026-11-30, owner rulings 410b9765 and 3bebb5f6)
============================================================================
`calibrate_completed_run` consumes the writer's bound selected-score vector directly
(evaluation.prediction_artifacts.load_completed_split_predictions: committed bytes, split, rows, members, label digest,
float64 selected score, finite, in [0, 1]); nothing is re-read through a configurable column name, coerced or clipped.
Exact matching means a value belongs to one observation under one run, split, predictor and score definition, so:

* the label is the bound integer label and the score the bound `selected_score`; the class axis is the block's recorded
  class order (0, 1) with the probability referring to class 1, or the run is refused;
* the gene used to subdivide the split is the writer's own `gene_symbol` annotation in the same committed file, or a
  mapping joined by `source_observation_id` whose universe must equal the split's exactly (no missing, no extra
  observation, no blank group); the stratum likewise (`consequence`), optional and descriptive;
* `source_observation_id`, `prediction_unit_id` and `variant_identity` are kept apart (prediction_contract.Observation:
  a unit is one source row in one unit context, so a source may have several units across contexts, and several source
  rows may carry one variant). The calibration unit is the source observation: a source repeated within the split is
  refused, and the number of distinct variants is reported beside the number of observations. The result carries
  `observations_sha256`, the canonical digest of every (observation, unit, variant, label, score) in file order, so an
  independent writer-to-reader reconciliation can compare exactly.

AUROC IS DESCRIPTIVE. Moving 398 of 400 scores within class preserves AUROC 1.000, and a correctly bound constant
predictor has AUROC 0.5: neither number establishes or refutes alignment (CALIBRATION-ALIGNMENT-AUROC-GATE-1). The
AUROC gate and its AlignmentError are retired; binding does that work, and a legitimately weak predictor is eligible.

SPLIT USE IS DECLARED (CALIBRATION-SPLIT-PURPOSE-UNDECLARED-1). Binding proves which rows were used; it does not
establish that they were available for choosing a method, threshold or policy. The caller names the split role and the
purpose, with no default:

    historical_replay      any role; `replay_of` names the earlier result being reproduced; not a new claim
    method_development     the validation split only
    final_heldout_claim    test or holdout, with a SplitExposureRecord whose split and rows digests are the bound split's
                           and which records no previous exposure

The calibration and evaluation halves are disjoint by gene SYMBOL (the project's canonical gene hash). That is weaker
than component isolation: 327 of Run 15's 16,964 split components span partitions
(docs/census/POPULATION_ISOLATION_1D1b4.json, ROADMAP).

THRESHOLD PROVENANCE. The Mondrian class-conditional comparison reports, for every class of the declared universe
(absent classes included): eligible calibration units, threshold source, kind (class_absent | finite_classwise |
always_include_classwise | pooled_descriptive_fallback), rank and the set the rank was taken in, evaluation support,
observation- and gene-weighted coverage, and the set-size distribution. A pooled threshold does not establish
class-conditional coverage for its class, and the report says so.

THE FORENSIC PATH. An unbound file is refused at the scientific entry point (`calibrate`). An explicitly requested
`inspect_unbound_substrate` may reproduce a historical diagnostic: it returns a ForensicCalibration -- a different type,
written by a different writer to different file names, with the input digest, the actual columns, the exclusions and
counts and a declared methodological scope. Invalid values refuse there too: a score outside [0, 1], an infinity or
numeric text is never clipped or coerced (CALIBRATION-SCORE-DOMAIN-COERCION-1); a missing label or score is the only
permitted missingness, and it is counted. The scientific writer and reader refuse a forensic result or document.

THE RANK POLICY (set cd, CONFORMAL-RANK-NUMERIC-POLICY-1; schema /3). `CalibrationMethod.alpha` is read by the one rank
authority (rank_policy.as_alpha): a float through its shortest decimal representation (decimal-micro-v1), decimal text,
or an explicit DecimalAlpha, DerivedAlpha or LegacyBinary64Alpha (an explicit historical replay). The method record carries
the alpha policy, and the split threshold's `rank` is the rank the fitted classifier actually used, with its policy, from
the same object that produced the threshold. A schema /2 document predates the policy: its alpha was evaluated in binary64
(legacy-binary64-v1), and the reader says so.

THE CALIBRATION UNIT (set cd, CONFORMAL-CALIBRATION-UNIT-MISMATCH-1, owner rulings 0f7f6db1 section 30 and 9e4b64f3).
The row-ranked procedure above ranked calibration ROWS although genes are the dependence unit: two genes of 100 rows
sharing one score took rank 181 of 200 and covered a new gene with probability 2/3. It is kept, unchanged, as the
procedure 'row-historical-replay-v1', for a historical replay (purpose historical_replay) and for the noncertifying
forensic inspection only. Every other purpose requires a CalibrationContract that declares, separately, the biological
grouping, the member identity, the sampling target and the group method (conformal/group_calibration.py: HCP, random
member, group maximum, group fraction, and the two class targets), with no default. Group membership is taken from a
mapping joined by source_observation_id (exact universe, digest recorded), never from the writer's positionally attached
gene_symbol column. The result reports the exact calibration masses (no row rank beside an HCP threshold) and four
coverage estimands of the issued regions on the evaluation half: row-weighted, group-member, group-all and, when beta is
declared, group-fraction; class-conditional results name the target they were calibrated for, or say that none was.

THE RESULT AND ITS PUBLICATION (set cd, ruling 9e4b64f3, sections 3.3 and 17). A CalibrationResult holds its document as
canonical JSON text with a record digest and cannot be changed (every accessor returns a fresh copy). The writer publishes
the JSON and the Markdown atomically (temporary file, then os.replace) and a completion manifest LAST, naming both files'
SHA-256 and the record digest; it refuses to overwrite a completed publication. read_calibration_summary returns a current
document only when the completion manifest, both digests, the record digest and the document's structure all verify: a
minimal document asserting {"substrate": {"bound": true}} is refused. Historical documents are read, unauthenticated and
labelled so, by read_historical_calibration_summary.

Every artefact keeps the label 'pre-correction, methodological only, not clinically final'.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import coverage as _cov
from . import group_calibration as GC
from .mondrian import MondrianConformalClassifier
from .rank_policy import LEGACY_BINARY64_V1, as_alpha
from .scores import lac_scores_all
from .split import SplitConformalClassifier
from ..data.splits import _gene_hash
from ..evaluation.metrics import auroc as _auroc
from ..evaluation.split_identity import SPLIT_ROLES
from ..prediction_contract import ContractError, canonical_digest, require_sha256

logger = logging.getLogger(__name__)

__all__ = [
    "DISCLAIMER", "SCIENTIFIC_SCHEMA", "FORENSIC_SCHEMA", "PURPOSES", "CalibrationRefused", "CalibrationMethod",
    "SplitExposureRecord", "CalibrationResult", "ForensicColumns", "ForensicCalibration", "calibrate",
    "calibrate_completed_run", "inspect_unbound_substrate", "write_calibration_result", "write_forensic_inspection",
    "read_calibration_summary", "render_calibration_markdown", "render_forensic_markdown", "CalibrationContract",
    "read_historical_calibration_summary", "GROUPINGS", "COMPLETION_JSON", "ROW_PROCEDURE", "GROUP_PROCEDURE",
]

DISCLAIMER = "pre-correction, methodological only, not clinically final"
SCIENTIFIC_SCHEMA = "gvc.conformal-calibration/3"
FORENSIC_SCHEMA = "gvc.conformal-forensic-inspection/2"
#: earlier scientific schemas the reader still accepts, and the alpha policy their documents were computed under
HISTORICAL_SCIENTIFIC_SCHEMAS = {"gvc.conformal-calibration/2": LEGACY_BINARY64_V1}
#: every forensic schema, current and historical: each is refused by the scientific reader as forensic
FORENSIC_SCHEMAS = frozenset({FORENSIC_SCHEMA, "gvc.conformal-forensic-inspection/1"})
SUMMARY_JSON, REPORT_MD = "conformal_calibration_summary.json", "conformal_calibration_report.md"
COMPLETION_JSON = "conformal_calibration_complete.json"
COMPLETION_SCHEMA = "gvc.conformal-calibration-completion/1"
ROW_PROCEDURE = GC.ROW_HISTORICAL
GROUP_PROCEDURE = "group"
#: what a declared group identity denotes; the claim is about a new group of that kind (ruling 9e4b64f3, section 18)
GROUPINGS = ("gene_symbol", "canonical_component", "declared_group")
MEMBER_IDENTITIES = ("source_observation",)
FORENSIC_JSON, FORENSIC_MD = "conformal_forensic_inspection.json", "conformal_forensic_inspection.md"
AUROC_USE = "descriptive only: it neither establishes nor refutes score-label alignment (ruling 3bebb5f6, section 3)"
SUBDIVISION = ("calibration and evaluation halves disjoint by gene symbol (canonical gene hash); not component "
               "isolation: 327 of Run 15's 16,964 split components span partitions "
               "(docs/census/POPULATION_ISOLATION_1D1b4.json)")
OBSERVATIONS_ENCODING = ("gvc.calibration-observations.v1: canonical digest of one [source_observation_id, "
                         "prediction_unit_id, variant_identity, label, selected_score as float.hex()] per row, file order")
MISSINGNESS_POLICY = ("a row whose label or score is missing (NaN) is excluded and counted; every other invalid value "
                      "refuses (no clipping, no coercion)")

#: purpose -> the split roles it may use (ruling 3bebb5f6, section 3)
PURPOSES = {
    "historical_replay": frozenset(SPLIT_ROLES),
    "method_development": frozenset({"val"}),
    "final_heldout_claim": frozenset({"test", "holdout"}),
}
SCIENTIFIC_STATUS = {
    "historical_replay": "historical_replay: reproduces an earlier methodological choice; not a new claim",
    "method_development": "method_development: the validation split, available for choosing a method; not a held-out claim",
    "final_heldout_claim": "final_heldout_claim: a preserved split with no recorded previous exposure",
}
FORENSIC_STATUS = "forensic_inspection: not calibrated evidence; the scientific writer and reader refuse it"
#: the result block's recorded class axis (prediction_contract schema gvc.probability-block.v2)
_CLASS_ORDER = [["int", "0"], ["int", "1"]]
_POSITIVE_CLASS = ["int", "1"]


class CalibrationRefused(ValueError):
    """A refusal with a stable reason code."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _plain_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, np.integer))


def _plain_real(value: Any) -> bool:
    return (not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating))
            and math.isfinite(value))


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class CalibrationMethod:
    """The declared method: LAC split conformal plus the Mondrian class-conditional comparison."""

    alpha: Any = 0.1                # anything rank_policy.as_alpha accepts; read once, in __post_init__
    cal_frac: float = 0.5           # fraction of GENES assigned to calibration
    seed: int = 42
    small_group_rule: str = "pooled_fallback"
    min_group: int = 50

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "_alpha_policy", as_alpha(self.alpha))
        except (TypeError, ValueError) as exc:
            raise CalibrationRefused("invalid_method", f"alpha: {exc}") from exc
        if not _plain_real(self.cal_frac) or not 0 < self.cal_frac < 1:
            raise CalibrationRefused("invalid_method", f"cal_frac must be a real number in (0, 1); got {self.cal_frac!r}")
        if not _plain_int(self.seed) or self.seed < 0:
            raise CalibrationRefused("invalid_method", f"seed must be a non-negative integer; got {self.seed!r}")
        if self.small_group_rule not in ("pooled_fallback", "classwise"):
            raise CalibrationRefused("invalid_method", "small_group_rule must be 'pooled_fallback' or 'classwise'")
        if not _plain_int(self.min_group) or self.min_group < 1:
            raise CalibrationRefused("invalid_method", f"min_group must be a positive integer; got {self.min_group!r}")

    @property
    def alpha_policy(self):
        """The declared alpha object (rank_policy) every rank and threshold of this method uses."""
        return self._alpha_policy

    def record(self) -> dict:
        a = float(self._alpha_policy)
        return {"score": "lac", "alpha": a, "alpha_policy": self._alpha_policy.record(), "target_coverage": 1.0 - a,
                "cal_frac": float(self.cal_frac), "seed": int(self.seed), "small_group_rule": self.small_group_rule,
                "min_group": int(self.min_group), "subdivision": SUBDIVISION}


@dataclass(frozen=True)
class CalibrationContract:
    """The declared group-calibration contract (ruling 9e4b64f3, section 20): the biological grouping, the member identity,
    the sampling target and the method, each declared and checked against the others; no field has a default.

    grouping          one of GROUPINGS: what the joined group identities are (a gene symbol is not a canonical component)
    member_identity   'source_observation' (one prediction unit per source observation in the split)
    sampling_target   group_calibration.METHOD_TARGET[method]; declared, so a mismatch is refused, not inferred
    method            a group method (group-hcp-member-v1, group-random-member-v1, group-max-v1, group-fraction-v1)
    beta              decimal text, required by group-fraction-v1 only
    selection_seed    required by the random-member methods only; declared before the outcomes are seen
    class_method      optional: a class method, run for every class of the axis; None reports per-class coverage as
                      descriptive with no class-conditional guarantee
    class_target      group_calibration.METHOD_TARGET[class_method], declared with it
    """

    grouping: str
    member_identity: str
    sampling_target: str
    method: str
    beta: str | None
    selection_seed: int | None
    class_method: str | None
    class_target: str | None

    def __post_init__(self) -> None:
        def refuse(detail: str):
            raise CalibrationRefused("invalid_contract", detail)
        if self.grouping not in GROUPINGS:
            refuse(f"grouping must be one of {GROUPINGS}; got {self.grouping!r}")
        if self.member_identity not in MEMBER_IDENTITIES:
            refuse(f"member_identity must be one of {MEMBER_IDENTITIES}; got {self.member_identity!r}")
        if self.method not in GC.METHODS or self.method in GC.CLASS_METHODS:
            refuse(f"method must be a group method {tuple(m for m in GC.METHODS if m not in GC.CLASS_METHODS)}; "
                   f"got {self.method!r}")
        if self.sampling_target != GC.METHOD_TARGET[self.method]:
            refuse(f"{self.method} serves {GC.METHOD_TARGET[self.method]!r}, not {self.sampling_target!r}")
        if (self.method == GC.FRACTION) != (self.beta is not None):
            refuse("beta is declared for group-fraction-v1 and only for it")
        if self.beta is not None:
            try:
                GC.exact_beta(self.beta)
            except ValueError as exc:
                refuse(str(exc))
        randomized = self.method == GC.RANDOM_MEMBER or self.class_method == GC.RANDOM_MEMBER_CLASS
        if randomized != (self.selection_seed is not None):
            refuse("selection_seed is declared for the random-member methods and only for them")
        if self.selection_seed is not None and (not _plain_int(self.selection_seed) or self.selection_seed < 0):
            refuse(f"selection_seed must be a non-negative integer; got {self.selection_seed!r}")
        if (self.class_method is None) != (self.class_target is None):
            refuse("class_method and class_target are declared together")
        if self.class_method is not None:
            if self.class_method not in GC.CLASS_METHODS:
                refuse(f"class_method must be one of {GC.CLASS_METHODS}; got {self.class_method!r}")
            if self.class_target != GC.METHOD_TARGET[self.class_method]:
                refuse(f"{self.class_method} serves {GC.METHOD_TARGET[self.class_method]!r}, not {self.class_target!r}")

    def record(self) -> dict:
        return {"grouping": self.grouping, "member_identity": self.member_identity,
                "sampling_target": self.sampling_target, "method": self.method, "beta": self.beta,
                "selection_seed": self.selection_seed, "selection_policy": (GC.SELECTION_POLICY if self.selection_seed
                                                                            is not None else None),
                "class_method": self.class_method, "class_target": self.class_target}


@dataclass(frozen=True)
class SplitExposureRecord:
    """What a final held-out claim rests on: the preserved split (its split and rows digests), where its evaluation
    population is preserved, and every previous exposure of it. Checked against the bound split, independently of the
    artefact binding."""

    role: str
    split_sha256: str
    rows_sha256: str
    preserved_population: str
    prior_exposures: tuple = ()

    def __post_init__(self) -> None:
        if self.role not in SPLIT_ROLES:
            raise CalibrationRefused("invalid_exposure_record", f"unknown split role {self.role!r}")
        try:
            require_sha256(self.split_sha256, "split_sha256")
            require_sha256(self.rows_sha256, "rows_sha256")
        except ContractError as exc:
            raise CalibrationRefused("invalid_exposure_record", str(exc)) from exc
        if not _text(self.preserved_population):
            raise CalibrationRefused("invalid_exposure_record", "preserved_population must be a non-blank reference")
        if type(self.prior_exposures) is not tuple or not all(_text(e) for e in self.prior_exposures) or len(
                set(self.prior_exposures)) != len(self.prior_exposures):
            raise CalibrationRefused("invalid_exposure_record",
                                     "prior_exposures must be a tuple of distinct non-blank references")

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> "SplitExposureRecord":
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CalibrationRefused("invalid_exposure_record", f"not UTF-8 JSON ({exc})") from exc
        keys = {"role", "split_sha256", "rows_sha256", "preserved_population", "prior_exposures"}
        if not isinstance(doc, dict) or set(doc) != keys or not isinstance(doc["prior_exposures"], list):
            raise CalibrationRefused("invalid_exposure_record", f"an object with exactly the keys {sorted(keys)} "
                                                                "(prior_exposures a list) is required")
        return cls(doc["role"], doc["split_sha256"], doc["rows_sha256"], doc["preserved_population"],
                   tuple(doc["prior_exposures"]))

    def record(self) -> dict:
        return {"role": self.role, "split_sha256": self.split_sha256, "rows_sha256": self.rows_sha256,
                "preserved_population": self.preserved_population, "prior_exposures": list(self.prior_exposures)}


class CalibrationResult:
    """A scientific calibration result, immutable: the document is held as canonical JSON text with its record digest,
    and every accessor returns a fresh copy (ruling 9e4b64f3, section 17: a frozen dataclass holding dictionaries left the
    nested content mutable). Only calibrate_completed_run constructs one; write_calibration_result writes nothing else."""

    __slots__ = ("_text",)

    def __init__(self, document: dict):
        body = {k: v for k, v in _jsonable(document).items() if k != "record_sha256"}
        if body.get("schema") != SCIENTIFIC_SCHEMA or body.get("procedure") not in (ROW_PROCEDURE, GROUP_PROCEDURE):
            raise CalibrationRefused("not_a_scientific_result", "a current scientific document with a declared procedure "
                                                                "is required")
        doc = {**body, "record_sha256": _record_digest(body)}
        object.__setattr__(self, "_text", json.dumps(doc, indent=2, allow_nan=False))

    def __setattr__(self, name, value):
        raise AttributeError("a CalibrationResult is immutable")

    def __delattr__(self, name):
        raise AttributeError("a CalibrationResult is immutable")

    def to_dict(self) -> dict:
        return json.loads(self._text)

    def _section(self, key: str):
        return self.to_dict().get(key)

    schema = property(lambda self: self._section("schema"))
    procedure = property(lambda self: self._section("procedure"))
    substrate = property(lambda self: self._section("substrate"))
    use = property(lambda self: self._section("use"))
    method = property(lambda self: self._section("method"))
    contract = property(lambda self: self._section("contract"))
    rows = property(lambda self: self._section("rows"))
    auroc = property(lambda self: self._section("auroc"))
    split_conformal = property(lambda self: self._section("split_conformal"))
    mondrian = property(lambda self: self._section("mondrian"))
    group_conformal = property(lambda self: self._section("group_conformal"))
    class_conformal = property(lambda self: self._section("class_conformal"))
    record_sha256 = property(lambda self: self._section("record_sha256"))
    auroc_use = property(lambda self: self._section("auroc_use"))
    disclaimer = property(lambda self: self._section("disclaimer"))

    @property
    def n_total(self) -> int:
        return self.rows["n_total"]

    @property
    def n_cal(self) -> int:
        return self.rows["n_cal"]

    @property
    def n_eval(self) -> int:
        return self.rows["n_eval"]

    @property
    def q_hat_lac(self) -> float | None:
        """The row replay's split threshold; a group result's threshold is group_conformal['threshold']['threshold']."""
        if self.procedure != ROW_PROCEDURE:
            raise CalibrationRefused("not_a_row_replay", "a group result has no row-ranked split threshold")
        return self.split_conformal["threshold"]

    @property
    def coverage(self) -> dict:
        if self.procedure != ROW_PROCEDURE:
            return self.group_conformal["evaluation"]
        return self.split_conformal["coverage"]


def _record_digest(body: dict) -> str:
    return canonical_digest(SCIENTIFIC_SCHEMA + "#record", body)


@dataclass(frozen=True)
class ForensicColumns:
    """The actual column names of a legacy unbound file."""

    score: str
    label: str
    group: str
    stratum: str | None = None

    def __post_init__(self) -> None:
        names = [self.score, self.label, self.group] + ([] if self.stratum is None else [self.stratum])
        if not all(_text(n) for n in names) or len(set(names)) != len(names):
            raise CalibrationRefused("invalid_columns", "column names must be distinct non-blank strings")


@dataclass(frozen=True)
class ForensicCalibration:
    """A forensic inspection of an UNBOUND file. Not a CalibrationResult and not convertible into one."""

    input: dict
    scope: str
    rows: dict
    auroc: float | None
    method: dict
    split_conformal: dict
    mondrian: dict
    missingness_policy: str = MISSINGNESS_POLICY
    auroc_use: str = AUROC_USE
    scientific_status: str = FORENSIC_STATUS
    disclaimer: str = DISCLAIMER
    schema: str = FORENSIC_SCHEMA

    def to_dict(self) -> dict:
        return _jsonable(asdict(self))


# ---------------------------------------------------------------------------------------------------------------------
# Shared procedure
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    """JSON-native values; an undefined rate (NaN) becomes None. An infinity is never written (a tagged state is)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return None
        if math.isinf(value):
            raise ValueError("an infinity reached a calibration document; thresholds are tagged, never infinite")
        return float(value)
    return value


def _gene_disjoint_mask(genes: np.ndarray, cal_frac: float, seed: int) -> np.ndarray:
    """Deterministic hash-based assignment of each GENE to calibration (True) or eval (False).
    A gene's fate depends only on (gene, seed), so no gene appears in both splits. Uses the
    project-canonical gene hash (data.splits._gene_hash, full 128-bit MD5 / 2**128) so that the
    conformal calibration split and split_protocol_v2 share one bucketing rule rather than drifting.
    """
    out = np.zeros(len(genes), dtype=bool)
    for i, g in enumerate(genes):
        out[i] = _gene_hash(str(g), seed) < cal_frac
    return out


def _binary_prob_matrix(p: np.ndarray) -> np.ndarray:
    """The (n, 2) matrix [P(class 0), P(class 1)] from P(class 1). Refuses, never clips: a value outside [0, 1], an
    infinity or a NaN is not a probability (CALIBRATION-SCORE-DOMAIN-COERCION-1)."""
    p = np.asarray(p)
    if p.ndim != 1 or p.dtype.kind != "f":
        raise CalibrationRefused("invalid_score", f"a one-dimensional float score vector is required; got {p.dtype}")
    bad = ~np.isfinite(p) | (p < 0) | (p > 1)
    if bad.any():
        raise CalibrationRefused("score_out_of_domain", f"{int(bad.sum())} score(s) are not finite in [0, 1]")
    p = p.astype(np.float64)
    return np.column_stack([1.0 - p, p])


def _threshold_kind(prov: dict) -> str:
    if prov["class_absent"]:
        return "class_absent"
    if prov["threshold_source"] == "pooled_fallback":
        return "pooled_descriptive_fallback"
    return "finite_classwise" if prov["state"] == "finite" else "always_include_classwise"


def _procedure(P: np.ndarray, y: np.ndarray, genes: np.ndarray, strata: np.ndarray | None,
               variants: np.ndarray | None, method: CalibrationMethod) -> dict:
    cal = _gene_disjoint_mask(genes, method.cal_frac, method.seed)
    ev = ~cal
    if not cal.any() or not ev.any():
        raise CalibrationRefused("empty_subdivision", "the gene-disjoint subdivision left one half empty; "
                                                      "change cal_frac or seed")
    if set(genes[cal]) & set(genes[ev]):
        raise RuntimeError("gene-disjoint invariant violated: gene(s) in both halves")
    n_cal = int(cal.sum())

    scc = SplitConformalClassifier(alpha=method.alpha_policy, score="lac", seed=method.seed).fit(P[cal], y[cal])
    sets = scc.predict_set(P[ev])
    report = _cov.coverage_report(sets, y[ev], alpha=float(method.alpha_policy),
                                  strata=(None if strata is None else strata[ev]), groups=genes[ev])
    finite = bool(np.isfinite(scc.q_hat_))
    split = {"threshold": float(scc.q_hat_) if finite else None, "state": "finite" if finite else "always_include",
             "rank": scc.rank_, "rank_policy": method.alpha_policy.policy, "rank_of": "calibration_half",
             "n_cal": n_cal,
             "coverage": report}

    mond = MondrianConformalClassifier(alpha=method.alpha_policy, score="lac", group_mode="class", seed=method.seed,
                                       small_group_rule=method.small_group_rule, min_group=method.min_group)
    mond.fit(P[cal], y[cal])
    msets = mond.predict_set(P[ev])
    y_ev, g_ev = y[ev], genes[ev]
    K = P.shape[1]
    per_class = []
    for k in range(K):
        prov = mond.threshold_provenance_[("c", k)]
        in_cal = cal & (y == k)
        fam = _cov.family_class_coverage(msets, y_ev, g_ev, k, seed=method.seed)
        sizes = msets[y_ev == k].sum(axis=1)
        per_class.append({
            "target_class": k,
            "eligible_calibration_units": int(prov["support"]),
            "calibration_genes": int(len(set(genes[in_cal]))),
            "calibration_variant_identities": (None if variants is None else int(len(set(variants[in_cal])))),
            "unit": "source_observation; genes are the dependence unit (gene-weighted coverage)",
            "threshold_kind": _threshold_kind(prov),
            "threshold_source": prov["threshold_source"], "threshold_state": prov["state"],
            "threshold": prov["threshold"], "rank": prov["rank"], "rank_of": prov["rank_of"],
            "establishes_class_conditional_coverage": (prov["threshold_source"] == "within_group"
                                                       and not prov["class_absent"]),
            "evaluation_support": int((y_ev == k).sum()),
            "observed_coverage": fam.variant_weighted,
            "gene_weighted_coverage": fam.family_weighted, "gene_support_status": fam.status,
            "evaluation_genes": fam.n_families,
            "gene_weighted_interval": (None if fam.interval is None else list(fam.interval)),
            "set_size_distribution": {str(s): int((sizes == s).sum()) for s in range(K + 1)},
            "empty_set_rate": fam.empty_set_rate, "singleton_rate": fam.singleton_rate,
            "full_set_rate": fam.full_set_rate,
        })
    mondrian = {"group_mode": "class", "class_universe": list(range(K)),
                "marginal_coverage": _cov.marginal_coverage(msets, y_ev),
                "set_size": _cov.set_size_summary(msets), "abstention": _cov.abstention_rates(msets),
                "per_class": per_class}
    return {"cal": cal, "split": split, "mondrian": mondrian}


def _group_sets(P: np.ndarray, threshold: "GC.GroupThreshold") -> np.ndarray:
    """The issued LAC prediction sets of a group threshold: a class is in the set when its score passes the threshold."""
    return threshold.includes(lac_scores_all(P))


def _group_procedure(P: np.ndarray, y: np.ndarray, groups: np.ndarray, obs: np.ndarray, method: CalibrationMethod,
                     contract: CalibrationContract) -> dict:
    """The group-aware procedure: subdivide by group identity, calibrate the declared method on the calibration half,
    issue LAC sets on the evaluation half and report the coverage estimands of those issued sets."""
    cal = _gene_disjoint_mask(groups, method.cal_frac, method.seed)
    ev = ~cal
    if not cal.any() or not ev.any():
        raise CalibrationRefused("empty_subdivision", "the group-disjoint subdivision left one half empty; "
                                                      "change cal_frac or seed")
    if set(groups[cal]) & set(groups[ev]):
        raise RuntimeError("group-disjoint invariant violated: group(s) in both halves")
    idx_cal = np.flatnonzero(cal)
    true_scores = 1.0 - P[idx_cal, y[idx_cal]]
    try:
        frame = GC.GroupFrame.build(true_scores, y[cal], groups[cal], obs[cal], (0, 1))
        selection = (None if contract.selection_seed is None
                     else GC.select_members(frame, seed=int(contract.selection_seed)))
        threshold = GC.calibrate_groups(frame, method=contract.method, alpha=method.alpha_policy,
                                        beta=contract.beta,
                                        selection=selection if contract.method == GC.RANDOM_MEMBER else None)
    except ValueError as exc:
        raise CalibrationRefused("invalid_group_frame", str(exc)) from exc
    P_ev, y_ev, g_ev = P[ev], y[ev], groups[ev]
    sets = _group_sets(P_ev, threshold)
    covered = sets[np.arange(len(y_ev)), y_ev]
    sizes = sets.sum(axis=1)
    by_group: dict = {}
    for gname, size in zip(g_ev.tolist(), sizes.tolist()):
        by_group.setdefault(gname, []).append(size)
    evaluation = {
        "coverage_profile": GC.coverage_profile(covered, g_ev, beta=contract.beta),
        "set_size_row_weighted": _cov.set_size_summary(sets),
        "abstention_row_weighted": _cov.abstention_rates(sets),
        "mean_set_size_group_balanced": float(np.mean([np.mean(v) for v in by_group.values()])),
        "issued_from": "the evaluation half's LAC sets under the calibrated threshold (one realization, recorded)",
    }
    per_class = []
    for k in (0, 1):
        k_cov = GC.class_coverage(covered, y_ev, g_ev, k)
        entry = {"target_class": k, "calibrated_target": None, "class_threshold": None,
                 "coverage_of_marginal_sets": k_cov,
                 "statement": "descriptive: no class-conditional coverage is established for this class"}
        if contract.class_method is not None:
            try:
                kt = GC.calibrate_groups(frame, method=contract.class_method, alpha=method.alpha_policy, class_id=k,
                                         selection=selection if contract.class_method == GC.RANDOM_MEMBER_CLASS else None)
            except ValueError as exc:
                raise CalibrationRefused("invalid_group_frame", str(exc)) from exc
            k_sets = _group_sets(P_ev, kt)
            k_covered = k_sets[np.arange(len(y_ev)), y_ev]
            measured = GC.class_coverage(k_covered, y_ev, g_ev, k)
            key = "class_bearing" if contract.class_method == GC.CLASS_BEARING else "member_conditional"
            entry.update(calibrated_target=kt.sampling_target, class_threshold=kt.record(),
                         coverage_of_class_sets=measured, guarantee_applies_to=key,
                         statement=(f"the class-{k} threshold targets {kt.sampling_target}; the other class estimand "
                                    "reported beside it is not established by it"))
        per_class.append(entry)
    return {"cal": cal,
            "group_conformal": {"threshold": threshold.record(),
                                "selection": (None if selection is None else
                                              {"seed": selection.seed, "sha256": selection.sha256,
                                               "groups": len(selection.pairs), "policy": GC.SELECTION_POLICY}),
                                "evaluation": evaluation},
            "class_conformal": {"class_method": contract.class_method, "class_target": contract.class_target,
                                "per_class": per_class}}


def _auroc_descriptive(y: np.ndarray, p: np.ndarray) -> float | None:
    value = _auroc(y, p)
    return None if math.isnan(value) else float(value)


# ---------------------------------------------------------------------------------------------------------------------
# Scientific path
# ---------------------------------------------------------------------------------------------------------------------
def calibrate(path: str | Path, *args: Any, **kwargs: Any):
    """Refused: an unbound file is not scientific input (ruling 3bebb5f6). inspect_unbound_substrate is the explicit
    forensic inspection."""
    raise CalibrationRefused("unbound_scientific_input",
                             f"{path}: nothing ties an unbound file's scores to a predictor, run or row set; calibrate "
                             "a completed run (calibrate_completed_run, --run-dir) or request a forensic inspection "
                             "(inspect_unbound_substrate, --inspect-unbound)")


def _authorize_use(role: Any, purpose: Any, replay_of: Any, exposure: Any) -> None:
    if role not in SPLIT_ROLES:
        raise CalibrationRefused("split_role_undeclared", f"declare the split role, one of {sorted(SPLIT_ROLES)}; "
                                                          f"got {role!r}")
    if purpose not in PURPOSES:
        raise CalibrationRefused("purpose_undeclared", f"declare the purpose, one of {sorted(PURPOSES)}; got {purpose!r}")
    if role not in PURPOSES[purpose]:
        raise CalibrationRefused("unauthorized_split_use", f"purpose {purpose!r} may use {sorted(PURPOSES[purpose])}, "
                                                           f"not the {role!r} split")
    if purpose == "historical_replay":
        if not _text(replay_of):
            raise CalibrationRefused("replay_of_required", "a historical replay names the result it reproduces")
    elif replay_of is not None:
        raise CalibrationRefused("argument_not_applicable", "replay_of applies to a historical replay only")
    if purpose == "final_heldout_claim":
        if type(exposure) is not SplitExposureRecord:
            raise CalibrationRefused("exposure_record_required", "a final held-out claim needs a SplitExposureRecord")
        if exposure.role != role:
            raise CalibrationRefused("exposure_record_mismatch", f"the record describes {exposure.role!r}, not {role!r}")
        if exposure.prior_exposures:
            raise CalibrationRefused("split_previously_exposed",
                                     f"the {role} split was exposed before: {list(exposure.prior_exposures)}")
    elif exposure is not None:
        raise CalibrationRefused("argument_not_applicable", "an exposure record applies to a final held-out claim only")


def _bound_annotation(frame: pd.DataFrame, obs: np.ndarray, mapping: Any, column: str, *, required: bool,
                      predictions_sha256: str):
    """(values aligned with obs, source record) for one annotation: a mapping joined by source_observation_id with an
    exact universe, or the writer's own column in the committed file, or nothing."""
    if mapping is not None:
        if not isinstance(mapping, Mapping):
            raise CalibrationRefused("invalid_join", f"{column}: a mapping from source_observation_id is required")
        keys, universe = set(mapping), set(obs)
        if keys != universe:
            raise CalibrationRefused("join_universe_mismatch",
                                     f"{column}: {len(universe - keys)} observation(s) missing from the mapping and "
                                     f"{len(keys - universe)} not in the split")
        values = np.array([mapping[o] for o in obs], dtype=object)
        blank = [v for v in values if not _text(v)]
        if blank:
            raise CalibrationRefused("join_value_missing", f"{column}: {len(blank)} blank or non-text value(s), "
                                                           f"e.g. {blank[0]!r}")
        digest = canonical_digest("gvc.calibration-join.v1", sorted([k, mapping[k]] for k in mapping))
        return values, {"kind": "joined_by_source_observation_id", "annotation": column, "n": len(values),
                        "sha256": digest}
    if column in frame.columns:
        values = frame[column].to_numpy(dtype=object)
        blank = [v for v in values if not _text(v)]
        if blank:
            raise CalibrationRefused("annotation_missing", f"{len(blank)} row(s) of the bound file have no {column} "
                                                           f"(e.g. {blank[0]!r}); an unknown value is not a group")
        return values, {"kind": "bound_predictions_annotation", "annotation": column,
                        "predictions_sha256": predictions_sha256}
    if required:
        raise CalibrationRefused("group_source_missing", f"the bound file carries no {column} and no mapping was given")
    return None, None


def calibrate_completed_run(run_dir: str | Path, *, role: str, purpose: str, replay_of: str | None = None,
                            exposure: SplitExposureRecord | None = None, groups: Mapping | None = None,
                            strata: Mapping | None = None, method: CalibrationMethod | None = None,
                            contract: CalibrationContract | None = None) -> CalibrationResult:
    """Calibrate a COMPLETED run's bound split predictions under a declared split use (see the module docstring). A
    historical replay runs the row-ranked procedure and takes no contract; every other purpose takes a
    CalibrationContract and a group mapping joined by source_observation_id."""
    from ..evaluation.prediction_artifacts import load_completed_split_predictions

    method = CalibrationMethod() if method is None else method
    if type(method) is not CalibrationMethod:
        raise CalibrationRefused("invalid_method", "a CalibrationMethod is required")
    _authorize_use(role, purpose, replay_of, exposure)
    bound = load_completed_split_predictions(run_dir, role)
    block = bound.blocks.get("result_block") or {}
    if block.get("class_order") != _CLASS_ORDER or block.get("positive_class") != _POSITIVE_CLASS:
        raise CalibrationRefused("class_axis_mismatch", f"the selected score's block records class order "
                                                        f"{block.get('class_order')} and positive class "
                                                        f"{block.get('positive_class')}; (0, 1) with class 1 is required")
    if exposure is not None and (exposure.split_sha256 != bound.blocks["split_sha256"]
                                 or exposure.rows_sha256 != bound.blocks["rows_sha256"]):
        raise CalibrationRefused("exposure_record_mismatch", "the exposure record describes another split or row set")
    frame = bound.frame
    obs = frame["source_observation_id"].to_numpy(dtype=object)
    units = frame["prediction_unit_id"].to_numpy(dtype=object)
    variants = frame["variant_identity"].to_numpy(dtype=object)
    if len(set(obs)) != len(obs):
        raise CalibrationRefused("duplicate_observation", "a source observation has more than one prediction unit in "
                                                          "the split; the calibration unit is the source observation")
    y, p = bound.labels, bound.scores
    row_replay = purpose == "historical_replay"
    if row_replay and contract is not None:
        raise CalibrationRefused("argument_not_applicable", "a historical replay reproduces the row-ranked procedure; "
                                                            "a group contract applies to a new calibration")
    if not row_replay:
        if type(contract) is not CalibrationContract:
            raise CalibrationRefused("calibration_contract_required",
                                     "declare a CalibrationContract (grouping, member identity, sampling target, group "
                                     "method): the row-ranked procedure is a historical replay only "
                                     "(CONFORMAL-CALIBRATION-UNIT-MISMATCH-1)")
        if groups is None:
            raise CalibrationRefused("group_manifest_required",
                                     "a group calibration joins its groups by source_observation_id (groups=...); the "
                                     "writer's gene_symbol column is attached by position and is descriptive only")
    genes, group_source = _bound_annotation(frame, obs, groups, "gene_symbol", required=True,
                                            predictions_sha256=bound.predictions_sha256)
    strata_values, stratum_source = _bound_annotation(frame, obs, strata, "consequence", required=False,
                                                      predictions_sha256=bound.predictions_sha256)
    P2 = _binary_prob_matrix(p)
    proc = (_procedure(P2, y, genes, strata_values, variants, method) if row_replay
            else _group_procedure(P2, y, genes, obs, method, contract))
    observations = canonical_digest("gvc.calibration-observations.v1", [
        [o, u, v, int(lab), float(s).hex()] for o, u, v, lab, s in zip(obs, units, variants, y, p)])
    n_cal = int(proc["cal"].sum())
    use = {"role": role, "purpose": purpose, "replay_of": replay_of,
           "exposure": (None if exposure is None else exposure.record()),
           "scientific_status": SCIENTIFIC_STATUS[purpose]}
    rows = {"n_total": int(len(y)), "n_cal": n_cal, "n_eval": int(len(y) - n_cal),
            "distinct_variant_identities": int(len(set(variants))), "observations_sha256": observations,
            "observations_encoding": OBSERVATIONS_ENCODING, "class_axis": {"columns": [0, 1], "probability_of": 1},
            "group_source": group_source, "stratum_source": stratum_source}
    doc = {"schema": SCIENTIFIC_SCHEMA, "procedure": ROW_PROCEDURE if row_replay else GROUP_PROCEDURE,
           "substrate": {"bound": True, **bound.identity()}, "use": use, "method": method.record(),
           "contract": None if row_replay else contract.record(), "rows": rows, "auroc": _auroc_descriptive(y, p),
           "auroc_use": AUROC_USE, "disclaimer": DISCLAIMER}
    if row_replay:
        doc.update(split_conformal=proc["split"], mondrian=proc["mondrian"])
    else:
        doc.update(group_conformal=proc["group_conformal"], class_conformal=proc["class_conformal"])
    return CalibrationResult(doc)


# ---------------------------------------------------------------------------------------------------------------------
# Forensic path
# ---------------------------------------------------------------------------------------------------------------------
def _forensic_label(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(labels as int64 where present, missing mask). Integers or floats holding 0/1, NaN = missing; nothing else."""
    arr = series.to_numpy()
    kind = arr.dtype.kind
    if kind in "iu":
        missing = np.zeros(len(arr), dtype=bool)
        values = arr.astype(np.int64)
    elif kind == "f":
        missing = np.isnan(arr)
        present = arr[~missing]
        if not np.isfinite(present).all() or not (present == np.floor(present)).all():
            raise CalibrationRefused("invalid_label", "a label is infinite or not integral")
        values = np.where(missing, 0, arr).astype(np.int64)
    else:
        raise CalibrationRefused("invalid_label", f"label column dtype {arr.dtype} is not numeric (no coercion of text "
                                                  "or booleans)")
    if not np.isin(values[~missing], (0, 1)).all():
        raise CalibrationRefused("invalid_label", "a label outside {0, 1}")
    return values, missing


def _forensic_score(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(scores as float64, missing mask). Real numbers in [0, 1], NaN = missing; numeric text is not coerced."""
    arr = series.to_numpy()
    if arr.dtype.kind not in "fiu":
        raise CalibrationRefused("invalid_score", f"score column dtype {arr.dtype} is not numeric (numeric text is not "
                                                  "coerced)")
    arr = arr.astype(np.float64)
    missing = np.isnan(arr)
    present = arr[~missing]
    bad = ~np.isfinite(present) | (present < 0) | (present > 1)
    if bad.any():
        raise CalibrationRefused("score_out_of_domain", f"{int(bad.sum())} score(s) are not finite in [0, 1]; "
                                                        "nothing is clipped")
    return arr, missing


def inspect_unbound_substrate(path: str | Path, *, columns: ForensicColumns, scope: str,
                              method: CalibrationMethod | None = None) -> ForensicCalibration:
    """An explicitly requested forensic inspection of a legacy UNBOUND parquet file (read once; digest recorded)."""
    method = CalibrationMethod() if method is None else method
    if type(columns) is not ForensicColumns or type(method) is not CalibrationMethod:
        raise CalibrationRefused("invalid_request", "ForensicColumns and CalibrationMethod are required")
    if not _text(scope):
        raise CalibrationRefused("scope_required", "declare the methodological scope of the inspection")
    data = Path(path).read_bytes()
    df = pd.read_parquet(io.BytesIO(data))
    named = [columns.score, columns.label, columns.group] + ([columns.stratum] if columns.stratum else [])
    absent = [c for c in named if c not in df.columns]
    if absent:
        raise CalibrationRefused("column_missing", f"the file has no column(s) {absent}; it has {list(df.columns)}")
    y_all, y_missing = _forensic_label(df[columns.label])
    p_all, p_missing = _forensic_score(df[columns.score])
    used = ~(y_missing | p_missing)
    if not used.any():
        raise CalibrationRefused("no_usable_rows", "every row lacks a label or a score")
    genes = df[columns.group].to_numpy(dtype=object)[used]
    blank = [g for g in genes if not _text(g)]
    if blank:
        raise CalibrationRefused("group_identity_missing",
                                 f"{len(blank)} usable row(s) have no gene identity in {columns.group!r} (e.g. "
                                 f"{blank[0]!r}); refusing to pool them into one pseudo-gene")
    strata = None if columns.stratum is None else df[columns.stratum].to_numpy(dtype=object)[used]
    y, p = y_all[used], p_all[used]
    proc = _procedure(_binary_prob_matrix(p), y, genes, strata, None, method)
    n_cal = int(proc["cal"].sum())
    rows = {"input": int(len(df)), "excluded_missing_label": int(y_missing.sum()),
            "excluded_missing_score_only": int((p_missing & ~y_missing).sum()), "used": int(used.sum()),
            "n_cal": n_cal, "n_eval": int(used.sum()) - n_cal}
    inp = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
           "columns_present": [str(c) for c in df.columns],
           "columns_used": {"score": columns.score, "label": columns.label, "group": columns.group,
                            "stratum": columns.stratum},
           "note": "an unbound file: nothing ties these scores to a predictor, run or row set"}
    return ForensicCalibration(input=inp, scope=scope.strip(), rows=rows, auroc=_auroc_descriptive(y, p),
                               method=method.record(), split_conformal=proc["split"], mondrian=proc["mondrian"])


# ---------------------------------------------------------------------------------------------------------------------
# Writers, reader and renderers (one document; the Markdown is rendered from the JSON text actually written)
# ---------------------------------------------------------------------------------------------------------------------
def _f(x: Any, digits: int = 6) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _coverage_lines(c: dict) -> list[str]:
    ab = c["abstention"]
    lines = [f"- Marginal coverage: {_f(c['marginal_coverage'])} (target {_f(c['target'])}; variant-level "
             f"heuristic within two standard errors: {c['marginal_ok']})",
             "- Per-class coverage: " + ", ".join(f"class {k} {_f(v)}" for k, v in c["per_class_coverage"].items()),
             f"- Set size: mean {_f(c['set_size']['mean'])}; empty-set rate {_f(ab['empty_rate'])}, singleton rate "
             f"{_f(ab['singleton_rate'])}, full-set rate {_f(ab['full_rate'])}"]
    if "per_stratum_coverage" in c:
        lines += ["", "### Per-stratum coverage"] + [f"- {k}: n={v['n']:,} coverage={_f(v['coverage'])}"
                                                       for k, v in c["per_stratum_coverage"].items()]
    if "group_coverage_any" in c:
        lines += ["", f"### Gene-level coverage: any={_f(c['group_coverage_any'])} all={_f(c['group_coverage_all'])}"]
    return lines


def _alpha_policy_text(doc: dict) -> str:
    policy = doc["method"].get("alpha_policy")
    if policy is None:                                   # a schema /2 document: the historical binary64 evaluation
        return f"{HISTORICAL_SCIENTIFIC_SCHEMAS[doc['schema']]} (schema {doc['schema']} predates the recorded policy)"
    detail = ", ".join(f"{k} {v}" for k, v in policy.items() if k != "rank_policy")
    return f"{policy['rank_policy']} ({detail})"


def _procedure_lines(doc: dict) -> list[str]:
    m, s, mond = doc["method"], doc["split_conformal"], doc["mondrian"]
    ab = mond["abstention"]
    lines = ["## Method",
             f"- Score: LAC (least ambiguous set-valued classifier); alpha {_f(m['alpha'])} (target coverage "
             f"{_f(m['target_coverage'])}); calibration fraction of genes {_f(m['cal_frac'])}; seed {m['seed']}",
             f"- Rank policy: {_alpha_policy_text(doc)}",
             f"- Subdivision: {m['subdivision']}",
             f"- Small-group rule: {m['small_group_rule']} (minimum group {m['min_group']})",
             "", "## Discrimination",
             f"- AUROC (area under the receiver operating characteristic curve, descriptive): {_f(doc['auroc'])} -- "
             f"{doc['auroc_use']}",
             "", "## Split conformal (marginal)",
             f"- Threshold: {_f(s['threshold'])} ({s['state']}; rank {s['rank']} in the {s['n_cal']:,}-row "
             f"{s['rank_of'].replace('_', ' ')})"] + _coverage_lines(s["coverage"])
    lines += ["", "## Mondrian class-conditional comparison: threshold provenance per class",
              f"- Marginal coverage {_f(mond['marginal_coverage'])}; empty-set rate {_f(ab['empty_rate'])}, "
              f"singleton rate {_f(ab['singleton_rate'])}, full-set rate {_f(ab['full_rate'])}", "",
              "| Class | Eligible calibration units | Calibration genes | Threshold kind | Source | Rank (of) | Threshold "
              "| Evaluation support | Observed coverage | Gene-weighted coverage (genes, support) | Set sizes |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in mond["per_class"]:
        sizes = ", ".join(f"{k}: {v}" for k, v in r["set_size_distribution"].items())
        lines.append(f"| {r['target_class']} | {r['eligible_calibration_units']} | {r['calibration_genes']} | "
                     f"{r['threshold_kind']} | {r['threshold_source']} | {r['rank']} ({r['rank_of']}) | "
                     f"{_f(r['threshold'])} | {r['evaluation_support']} | {_f(r['observed_coverage'])} | "
                     f"{_f(r['gene_weighted_coverage'])} ({r['evaluation_genes']}, {r['gene_support_status']}) | "
                     f"{sizes} |")
    for r in mond["per_class"]:
        if not r["establishes_class_conditional_coverage"]:
            lines.append(f"- Class {r['target_class']} ({r['threshold_kind']}): no class-conditional coverage is "
                         "established for this class.")
    return lines


def render_calibration_markdown(doc: dict) -> str:
    if doc.get("schema") != SCIENTIFIC_SCHEMA and doc.get("schema") not in HISTORICAL_SCIENTIFIC_SCHEMAS:
        raise CalibrationRefused("not_a_scientific_document", f"schema {doc.get('schema')!r}")
    sub, use, rows = doc["substrate"], doc["use"], doc["rows"]
    exposure = use["exposure"]
    lines = ["# Conformal calibration report", "", f"**Disclaimer:** {doc['disclaimer']}.", "",
             f"**Scientific status:** {use['scientific_status']}", "", "## Substrate (bound)",
             f"- Run `{sub['run_id']}/{sub['ablation']}`, {sub['role']} predictions sha256 `{sub['predictions_sha256']}`",
             f"- Predictor `{sub['combiner_sha256']}`; split `{sub['split_sha256']}`; rows `{sub['rows_sha256']}`",
             f"- Observations `{rows['observations_sha256']}` ({rows['observations_encoding']})",
             "", "## Split use",
             f"- Role: {use['role']}; purpose: {use['purpose']}"
             + (f"; replay of: {use['replay_of']}" if use["replay_of"] else ""),
             (f"- Exposure record: preserved population {exposure['preserved_population']}; previous exposures "
              f"{len(exposure['prior_exposures'])}" if exposure else "- Exposure record: none (not a final claim)"),
             "", "## Rows",
             f"- {rows['n_total']:,} source observations ({rows['distinct_variant_identities']:,} distinct variants): "
             f"{rows['n_cal']:,} calibration / {rows['n_eval']:,} evaluation",
             f"- Gene source: {rows['group_source']['kind']}; stratum source: "
             f"{'none' if rows['stratum_source'] is None else rows['stratum_source']['kind']}", ""]
    if doc.get("procedure", ROW_PROCEDURE) == GROUP_PROCEDURE:
        return "\n".join(lines + _group_lines(doc)) + "\n"
    return "\n".join(lines + _procedure_lines(doc)) + "\n"


def _exact(entry: dict | None) -> str:
    return "n/a" if entry is None else f"{entry['value']:.6f} ({entry['exact']})"


def _group_lines(doc: dict) -> list[str]:
    m, c, g = doc["method"], doc["contract"], doc["group_conformal"]
    th, ev = g["threshold"], g["evaluation"]
    prof = ev["coverage_profile"]
    lines = ["## Method",
             f"- Procedure: group calibration; method {c['method']} for the sampling target {c['sampling_target']}",
             f"- Grouping: {c['grouping']}; member identity: {c['member_identity']}; group source: "
             f"{doc['rows']['group_source']['kind']} sha256 `{doc['rows']['group_source'].get('sha256')}`",
             f"- Score: LAC (least ambiguous set-valued classifier); alpha {th['alpha_exact']} ({th['alpha_policy']})"
             + (f"; beta {c['beta']}" if c["beta"] is not None else ""),
             f"- Subdivision: calibration and evaluation halves disjoint by group identity (canonical hash; "
             f"calibration fraction {_f(m['cal_frac'])}, seed {m['seed']})",
             "", "## Discrimination",
             f"- AUROC (area under the receiver operating characteristic curve, descriptive): {_f(doc['auroc'])} -- "
             f"{doc['auroc_use']}",
             "", "## Group threshold",
             f"- State {th['state']}; threshold {_f(th['threshold'])} (binary64 {th['threshold_hex']})",
             f"- Calibration groups {th['calibration_groups']}; contributing groups {th['contributing_groups']}; "
             f"contributing observations {th['contributing_observations']}",
             f"- Finite mass {th['finite_mass_exact']}; required mass {th['target_mass_exact']}; rank "
             + (f"{th['rank']} ({th['rank_of']})" if th["rank"] is not None else f"none ({th['rank_of']})")]
    if g["selection"] is not None:
        lines.append(f"- Random-member selection: seed {g['selection']['seed']}, manifest sha256 "
                     f"`{g['selection']['sha256']}` ({g['selection']['groups']} groups)")
    lines += ["", "## Coverage of the issued sets (evaluation half)",
              f"- Rows {prof['rows']:,}; groups {prof['groups']:,}",
              f"- Row-weighted: {_exact(prof['row_weighted'])}",
              f"- Group-member (mean within-group covered fraction): {_exact(prof['group_member'])}",
              f"- Group-all (every member covered): {_exact(prof['group_all'])}",
              f"- Group-fraction (beta {prof['beta_exact']}): {_exact(prof['group_fraction'])}",
              f"- Mean set size: row-weighted {_f(ev['set_size_row_weighted']['mean'])}, group-balanced "
              f"{_f(ev['mean_set_size_group_balanced'])}",
              "", "## Class-conditional results"]
    cc = doc["class_conformal"]
    lines.append(f"- Class method: {cc['class_method'] or 'none declared'}")
    for r in cc["per_class"]:
        k = r["coverage_of_marginal_sets"]
        lines.append(f"- Class {r['target_class']}: {r['statement']}. Marginal sets: class-bearing "
                     f"{_exact(k['class_bearing'])} over {k['class_bearing_groups']} groups; member-conditional "
                     f"{_exact(k['member_conditional'])}")
        if r["calibrated_target"] is not None:
            kc, kt = r["coverage_of_class_sets"], r["class_threshold"]
            lines.append(f"  - Class threshold {kt['state']} {_f(kt['threshold'])} for {r['calibrated_target']} "
                         f"(required mass {kt['target_mass_exact']}); its own target "
                         f"({r['guarantee_applies_to']}): {_exact(kc[r['guarantee_applies_to']])}")
    return lines


def render_forensic_markdown(doc: dict) -> str:
    if doc.get("schema") != FORENSIC_SCHEMA:
        raise CalibrationRefused("not_a_forensic_document", f"schema {doc.get('schema')!r}")
    inp, rows = doc["input"], doc["rows"]
    lines = ["# Forensic inspection of an unbound substrate (not calibrated evidence)", "",
             f"**Disclaimer:** {doc['disclaimer']}.", "", f"**Status:** {doc['scientific_status']}", "",
             f"**Methodological scope:** {doc['scope']}", "", "## Input",
             f"- File `{inp['path']}`, sha256 `{inp['sha256']}`, {inp['bytes']:,} bytes ({inp['note']})",
             f"- Columns present: {', '.join(inp['columns_present'])}",
             "- Columns used: " + ", ".join(f"{k} `{v}`" for k, v in inp["columns_used"].items() if v is not None),
             "", "## Rows", f"- Missingness policy: {doc['missingness_policy']}",
             f"- {rows['input']:,} rows read; {rows['excluded_missing_label']:,} excluded for a missing label, "
             f"{rows['excluded_missing_score_only']:,} for a missing score only; {rows['used']:,} used "
             f"({rows['n_cal']:,} calibration / {rows['n_eval']:,} evaluation)", ""]
    return "\n".join(lines + _procedure_lines(doc)) + "\n"


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_pair(doc: dict, outdir: str | Path, json_name: str, md_name: str, render) -> tuple[Path, Path]:
    text = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    md = render(json.loads(text))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_write(out / json_name, text.encode("utf-8"))
    _atomic_write(out / md_name, md.encode("utf-8"))
    return out / json_name, out / md_name


def write_calibration_result(result: CalibrationResult, outdir: str | Path) -> tuple[Path, Path]:
    """The scientific writer: a CalibrationResult and nothing else (a forensic inspection is refused)."""
    if type(result) is not CalibrationResult:
        raise CalibrationRefused("not_a_scientific_result", f"{type(result).__name__} is not a CalibrationResult; a "
                                                            "forensic inspection is never calibrated evidence")
    out = Path(outdir)
    if (out / COMPLETION_JSON).exists():
        raise CalibrationRefused("publication_exists", f"{out} already holds a completed calibration publication")
    doc = result.to_dict()
    json_path, md_path = _write_pair(doc, out, SUMMARY_JSON, REPORT_MD, render_calibration_markdown)
    manifest = {"schema": COMPLETION_SCHEMA, "record_sha256": doc["record_sha256"],
                "files": {name: {"sha256": hashlib.sha256((out / name).read_bytes()).hexdigest(),
                                 "bytes": (out / name).stat().st_size} for name in (SUMMARY_JSON, REPORT_MD)}}
    _atomic_write(out / COMPLETION_JSON, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))   # written LAST
    return json_path, md_path


def write_forensic_inspection(inspection: ForensicCalibration, outdir: str | Path) -> tuple[Path, Path]:
    """The forensic writer: a ForensicCalibration, to the forensic file names only."""
    if type(inspection) is not ForensicCalibration:
        raise CalibrationRefused("not_a_forensic_inspection", f"{type(inspection).__name__} is not a ForensicCalibration")
    return _write_pair(inspection.to_dict(), outdir, FORENSIC_JSON, FORENSIC_MD, render_forensic_markdown)


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


_ROW_KEYS = {"schema", "procedure", "substrate", "use", "method", "contract", "rows", "auroc", "auroc_use", "disclaimer",
             "split_conformal", "mondrian", "record_sha256"}
_GROUP_KEYS = (_ROW_KEYS - {"split_conformal", "mondrian"}) | {"group_conformal", "class_conformal"}


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_constant)
    except (OSError, ValueError) as exc:                       # json.JSONDecodeError is a ValueError
        raise CalibrationRefused("unreadable_summary", f"{path}: {exc}") from exc


def _verify_structure(doc: dict, path: Path) -> None:
    def refuse(detail: str):
        raise CalibrationRefused("incomplete_document", f"{path}: {detail}")
    keys = _GROUP_KEYS if doc.get("procedure") == GROUP_PROCEDURE else _ROW_KEYS
    if doc.get("procedure") not in (ROW_PROCEDURE, GROUP_PROCEDURE) or set(doc) != keys:
        refuse(f"the keys must be exactly {sorted(keys)}")
    if doc["substrate"].get("bound") is not True or doc["use"].get("purpose") not in PURPOSES:
        refuse("not a bound result with a declared purpose")
    for field in ("run_id", "role", "predictions_sha256", "combiner_sha256", "split_sha256", "rows_sha256"):
        if not _text(doc["substrate"].get(field)):
            refuse(f"substrate.{field} is missing")
    if not _text(doc["rows"].get("observations_sha256")) or not isinstance(doc["rows"].get("n_total"), int):
        refuse("the bound observation digest and counts are missing")
    if doc["procedure"] == GROUP_PROCEDURE:
        if not isinstance(doc["contract"], dict):
            refuse("a group result carries its contract")
        try:
            CalibrationContract(**{k: doc["contract"][k] for k in (
                "grouping", "member_identity", "sampling_target", "method", "beta", "selection_seed", "class_method",
                "class_target")})
        except (KeyError, TypeError) as exc:
            refuse(f"the contract is incomplete ({exc})")
        th = doc["group_conformal"]["threshold"]
        try:
            GC.GroupThreshold(th["method"], th["sampling_target"], th["alpha_policy"], Fraction(th["alpha_exact"]),
                              None if th["beta_exact"] is None else Fraction(th["beta_exact"]), th["class_id"],
                              th["state"], th["threshold"], th["calibration_groups"], th["contributing_groups"],
                              th["contributing_observations"], Fraction(th["finite_mass_exact"]),
                              Fraction(th["target_mass_exact"]), th["rank"], th["rank_of"], th["roster_sha256"],
                              th["selection_sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            refuse(f"the group threshold is not internally consistent ({exc})")
    elif doc["contract"] is not None:
        refuse("a row replay carries no group contract")


def read_calibration_summary(path: str | Path) -> dict:
    """The scientific reader for downstream consumers (registry, claims): a CURRENT calibration summary, returned only
    when its completion manifest (written last by write_calibration_result), the summary's and the report's SHA-256, the
    record digest and the document's complete structure all verify. A forensic document, a historical document (see
    read_historical_calibration_summary) and a structurally incomplete or edited document are refused. Verification
    binds the document to its publication; it does not re-derive the threshold from the predictions."""
    path = Path(path)
    doc = _load_json(path)
    if not isinstance(doc, dict):
        raise CalibrationRefused("unreadable_summary", f"{path}: not a JSON object")
    schema = doc.get("schema")
    if schema in FORENSIC_SCHEMAS:
        raise CalibrationRefused("forensic_document", f"{path}: a forensic inspection is not calibrated evidence")
    if schema in HISTORICAL_SCIENTIFIC_SCHEMAS:
        raise CalibrationRefused("historical_document", f"{path}: schema {schema!r} is historical and unauthenticated; "
                                                        "read it with read_historical_calibration_summary")
    if schema != SCIENTIFIC_SCHEMA:
        raise CalibrationRefused("unknown_schema", f"{path}: schema {schema!r} is not {SCIENTIFIC_SCHEMA}")
    manifest_path = path.with_name(COMPLETION_JSON)
    if path.name != SUMMARY_JSON or not manifest_path.is_file():
        raise CalibrationRefused("publication_incomplete", f"{path}: no completion manifest {COMPLETION_JSON} beside a "
                                                           f"{SUMMARY_JSON}")
    manifest = _load_json(manifest_path)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if (not isinstance(manifest, dict) or manifest.get("schema") != COMPLETION_SCHEMA or not isinstance(files, dict)
            or set(files) != {SUMMARY_JSON, REPORT_MD}):
        raise CalibrationRefused("publication_incomplete", f"{manifest_path}: not a {COMPLETION_SCHEMA} manifest")
    for name, entry in files.items():
        target = path.with_name(name)
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != entry.get("sha256"):
            raise CalibrationRefused("publication_mismatch", f"{target}: its bytes are not the published bytes")
    body = {k: v for k, v in doc.items() if k != "record_sha256"}
    if doc.get("record_sha256") != _record_digest(body) or manifest.get("record_sha256") != doc.get("record_sha256"):
        raise CalibrationRefused("record_digest_mismatch", f"{path}: the record digest does not verify")
    _verify_structure(doc, path)
    return doc


def read_historical_calibration_summary(path: str | Path) -> dict:
    """A historical summary (a schema in HISTORICAL_SCIENTIFIC_SCHEMAS), returned as read with its bytes and meaning
    unchanged, for replay and audit only: it is UNAUTHENTICATED (no completion manifest or record digest existed) and is
    never scientific evidence by itself."""
    path = Path(path)
    doc = _load_json(path)
    if not isinstance(doc, dict) or doc.get("schema") not in HISTORICAL_SCIENTIFIC_SCHEMAS:
        raise CalibrationRefused("not_historical", f"{path}: not a historical scientific summary")
    if (doc.get("substrate") or {}).get("bound") is not True or (doc.get("use") or {}).get("purpose") not in PURPOSES:
        raise CalibrationRefused("unbound_or_undeclared", f"{path}: not a bound result with a declared purpose")
    return doc
