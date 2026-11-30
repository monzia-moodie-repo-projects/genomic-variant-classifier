"""The analysis contract: what an experiment WILL do, fixed before any outcome is seen (owner ruling 2026-10-03, L226-248).

PLAN, NOT RESULT
================
`evaluation/sealed_evaluation.py` seals what an experiment ESTABLISHED (metrics with their origin, artifact digests, a
roster fingerprint). This module seals what an experiment WILL DO -- a pre-registration. They sit at opposite ends of an
experiment, and the word "sealed" must never let one be read as the other: a SealedContract is not evidence of any result.

TWO STATES
==========
DraftContract  -- intended sources and EXPLICITLY UNRESOLVED choices (each named; nothing silently missing).
SealedContract -- every identity actual and every decision needed to interpret results present. `DraftContract.seal()`
                  refuses while anything is unresolved. Its identity is the SHA-256 of its canonical rendering, so the
                  identity IS the content: an amendment cannot keep an old identity, and a changed element cannot hide.

Immutability is structural (tuples, frozensets, frozen dataclasses with exact types), not a frozen wrapper around
mutable dictionaries. An AMENDMENT is a new contract naming the superseded identity and the reason; it never overwrites
the meaning of results obtained under the earlier one.

INDEPENDENCE (ruling 2026-10-03b; set ax, owner rulings 410b9765 and 3bebb5f6, 2026-11-30)
=========================================================================================
Every overlap is documented_disjoint, documented_overlap or unresolved -- "no matching cohort name found" is NOT
documented_disjoint. The contract RECORDS scoped relationships between its declared inputs; it decides no claim. Whether
the evidence supports an independence claim is decided by the claims authority (information_sources/claims.py,
upstream_independence_rule), which requires every relationship relevant to the claim's parties -- so an A-B record cannot
support a claim that also needs evidence about C. Schema version 2 retired the `independence_claimed` boolean, which let a
caller turn a contract into an independence verdict (CONTRACT-INDEPENDENCE-BOOLEAN-AUTHORITY-1); no contract had been sealed
under version 1. Structural consistency is checked here: both parties must be declared inputs, an assertion appears once
(several citations for one assertion are one assertion with several sources), and two assertions about the same relationship
and pair must not disagree. Participant overlap is symmetric (A-B is B-A); evidence reuse in ascertainment is directed (the
left input's evidence is reused in the right input's ascertainment).

EXPOSURE FAILURE (ruling 2026-10-08g)
=====================================
A sealed contract carries its ExposureFailurePolicy: eligibility is frozen BEFORE execution and a mixture-estimation failure is never
ineligibility; execution continues and keeps every successful output; the PRIMARY ranking requires every eligible exposure scored and
otherwise withholds the ranking and Delta H(20); a partial ranking is EXPLORATORY, conditional on estimability, keeps the planned gene
universe and marks genes without scores "unscored" (never a manufactured score); nothing relaxes automatically -- a revised policy is a
new contract version. The invariants the ruling fixes are enforced by the type, so a weaker policy cannot be sealed by accident.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, fields
from enum import Enum

from genomic_variant_classifier.inference.exact_confirmation import InferenceError

logger = logging.getLogger(__name__)

__all__ = ["Overlap", "Relationship", "Target", "InputSource", "Families", "Execution", "Evaluation", "Independence",
           "Amendment", "FailureEligibility", "FailureExecution", "FailurePrimary", "FailureDiagnostic", "FailureRevision",
           "ExposureFailurePolicy", "DraftContract", "SealedContract"]

SCHEMA = "gvc.analysis-contract"
SCHEMA_VERSION = 2
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _require(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        raise InferenceError(code, detail)


def _text(value, code: str) -> None:
    _require(type(value) is str and bool(value.strip()), code)


def _texts(values, code: str, *, nonempty: bool = True) -> None:
    _require(type(values) is tuple and (len(values) > 0 or not nonempty), code)
    for v in values:
        _text(v, code)
    _require(len(set(values)) == len(values), code, "duplicates")


class Overlap(str, Enum):
    DOCUMENTED_DISJOINT = "documented_disjoint"
    DOCUMENTED_OVERLAP = "documented_overlap"
    UNRESOLVED = "unresolved"


class Relationship(str, Enum):
    PARTICIPANT_OVERLAP = "participant_overlap"
    EVIDENCE_REUSE_IN_ASCERTAINMENT = "evidence_reuse_in_ascertainment"

    @property
    def directed(self) -> bool:
        """Whether the order of the two parties carries meaning (declared before any pair is canonicalized)."""
        return self is Relationship.EVIDENCE_REUSE_IN_ASCERTAINMENT


@dataclass(frozen=True)
class Target:
    phenotype: str
    population: str
    hypothesis: str
    intended_claim: str

    def __post_init__(self) -> None:
        for f in fields(self):
            _text(getattr(self, f.name), "target_" + f.name)


@dataclass(frozen=True)
class InputSource:
    """An exact input: its identity is the digest of the bytes at their final location (a RECORDED identity, not proof
    of upstream authenticity)."""

    name: str
    release: str
    sha256: str
    size_bytes: int
    definition: str          # phenotype / mask / statistic definition, as the source states it
    numeric_meaning: str     # e.g. "decimal text p-values, unadjusted"

    def __post_init__(self) -> None:
        for name in ("name", "release", "definition", "numeric_meaning"):
            _text(getattr(self, name), "input_" + name)
        _require(type(self.sha256) is str and bool(_SHA256.fullmatch(self.sha256)), "input_sha256")
        _require(type(self.size_bytes) is int and self.size_bytes > 0, "input_size")


@dataclass(frozen=True)
class Families:
    genes: tuple                 # the complete contracted gene family, in a fixed order
    exposures: tuple             # ((gene, (exposure, ...)), ...) -- every gene's contracted exposure family
    missingness_policy: str

    def __post_init__(self) -> None:
        _texts(self.genes, "gene_family")
        _require(type(self.exposures) is tuple, "exposure_families")
        keys = [g for g, _ in self.exposures]
        _require(tuple(keys) == self.genes, "exposure_families", "one entry per gene, in the gene order")
        for _, exposures in self.exposures:
            _texts(exposures, "exposure_families")
        _text(self.missingness_policy, "missingness_policy")


@dataclass(frozen=True)
class Execution:
    code_commit: str
    package_path: str
    environment: str
    backend_policy: str

    def __post_init__(self) -> None:
        _require(type(self.code_commit) is str and bool(_COMMIT.fullmatch(self.code_commit)), "code_commit")
        for name in ("package_path", "environment", "backend_policy"):
            _text(getattr(self, name), "execution_" + name)


@dataclass(frozen=True)
class Evaluation:
    k: int
    primary_method: str
    primary_comparator: str
    ranking_and_tie_rule: str
    reference_id: str
    assay_rule_id: str
    secondary_analyses: tuple

    def __post_init__(self) -> None:
        _require(type(self.k) is int and self.k >= 1, "k_invalid")
        for name in ("primary_method", "primary_comparator", "ranking_and_tie_rule", "reference_id", "assay_rule_id"):
            _text(getattr(self, name), "evaluation_" + name)
        _require(self.primary_method != self.primary_comparator, "evaluation_comparator", "must differ from the method")
        _texts(self.secondary_analyses, "secondary_analyses", nonempty=False)


@dataclass(frozen=True)
class Independence:
    """One assertion about one relationship between two declared inputs. `basis` names its sources: one or more distinct
    citations (two independently sourced documents supporting the same assertion are kept as one assertion)."""

    left: str
    right: str
    relationship: Relationship
    state: Overlap
    basis: tuple

    def __post_init__(self) -> None:
        _text(self.left, "independence_left")
        _text(self.right, "independence_right")
        _require(self.left != self.right, "independence_pair")
        _require(type(self.relationship) is Relationship, "independence_relationship")
        _require(type(self.state) is Overlap, "independence_state")
        _texts(self.basis, "independence_basis")

    @property
    def key(self) -> tuple:
        """The relationship and its canonical pair: sorted for a symmetric relationship, as given for a directed one."""
        pair = (self.left, self.right) if self.relationship.directed else tuple(sorted((self.left, self.right)))
        return (self.relationship.value, pair)


@dataclass(frozen=True)
class Amendment:
    supersedes: str
    reason: str

    def __post_init__(self) -> None:
        _require(type(self.supersedes) is str and bool(_SHA256.fullmatch(self.supersedes)), "amendment_supersedes")
        _text(self.reason, "amendment_reason")


@dataclass(frozen=True)
class FailureEligibility:
    definition: str = "frozen_before_execution"
    mixture_failure_is_ineligibility: bool = False

    def __post_init__(self) -> None:
        _require(self.definition == "frozen_before_execution", "policy_eligibility_definition")
        _require(self.mixture_failure_is_ineligibility is False, "policy_mixture_failure_relabelled",
                 "mixture-estimation failure must never become structural ineligibility")


@dataclass(frozen=True)
class FailureExecution:
    continue_after_exposure_failure: bool = True
    preserve_successful_outputs: bool = True
    require_one_status_per_planned_exposure: bool = True

    def __post_init__(self) -> None:
        for f in fields(self):
            _require(getattr(self, f.name) is True, "policy_execution_" + f.name)


@dataclass(frozen=True)
class FailurePrimary:
    require_all_eligible_exposures_scored: bool = True
    on_failure: str = "withhold_primary_ranking_and_delta_h20"

    def __post_init__(self) -> None:
        _require(self.require_all_eligible_exposures_scored is True, "policy_primary_completeness")
        _require(self.on_failure == "withhold_primary_ranking_and_delta_h20", "policy_primary_on_failure")


@dataclass(frozen=True)
class FailureDiagnostic:
    partial_ranking_allowed: bool = True
    status: str = "exploratory_conditional_on_estimability"
    retain_planned_gene_universe: bool = True
    missing_score_representation: str = "unscored"

    def __post_init__(self) -> None:
        _require(type(self.partial_ranking_allowed) is bool, "policy_diagnostic_partial")       # disallowing it is the stricter choice
        _require(self.status == "exploratory_conditional_on_estimability", "policy_diagnostic_status")
        _require(self.retain_planned_gene_universe is True, "policy_diagnostic_universe")
        _require(self.missing_score_representation == "unscored", "policy_diagnostic_missing_score",
                 "a missing score is a state, never a manufactured value")


@dataclass(frozen=True)
class FailureRevision:
    automatic_relaxation: bool = False
    require_new_contract_version: bool = True

    def __post_init__(self) -> None:
        _require(self.automatic_relaxation is False, "policy_automatic_relaxation")
        _require(self.require_new_contract_version is True, "policy_revision_version")


@dataclass(frozen=True)
class ExposureFailurePolicy:
    """Owner ruling 2026-10-08g, as the contract's exposure_failure_policy (its YAML keys, one section per field)."""

    eligibility: FailureEligibility = FailureEligibility()
    execution: FailureExecution = FailureExecution()
    primary: FailurePrimary = FailurePrimary()
    diagnostic: FailureDiagnostic = FailureDiagnostic()
    policy_revision: FailureRevision = FailureRevision()

    def __post_init__(self) -> None:
        for name, kind in (("eligibility", FailureEligibility), ("execution", FailureExecution), ("primary", FailurePrimary),
                           ("diagnostic", FailureDiagnostic), ("policy_revision", FailureRevision)):
            _require(type(getattr(self, name)) is kind, "policy_section", name)


def _canonical(value):
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "__dataclass_fields__"):
        return {f.name: _canonical(getattr(value, f.name)) for f in fields(value)}
    if type(value) is tuple:
        return [_canonical(v) for v in value]
    if value is None or type(value) in (str, int, bool):
        return value
    raise InferenceError("contract_value_type", type(value).__name__)


@dataclass(frozen=True)
class SealedContract:
    """Created only by DraftContract.seal(). Its identity is the digest of its canonical rendering."""

    analysis_id: str
    target: Target
    inputs: tuple
    families: Families
    transformations: tuple
    execution: Execution
    evaluation: Evaluation
    independence: tuple
    amendment: Amendment | None
    exposure_failure_policy: ExposureFailurePolicy

    def __post_init__(self) -> None:
        _text(self.analysis_id, "analysis_id")
        _require(type(self.target) is Target, "target")
        _require(type(self.inputs) is tuple and len(self.inputs) > 0 and all(type(x) is InputSource for x in self.inputs),
                 "inputs")
        _require(len({x.name for x in self.inputs}) == len(self.inputs), "inputs", "duplicate input name")
        _require(type(self.families) is Families, "families")
        _texts(self.transformations, "transformations", nonempty=False)
        _require(type(self.execution) is Execution, "execution")
        _require(type(self.evaluation) is Evaluation, "evaluation")
        _require(type(self.independence) is tuple and all(type(x) is Independence for x in self.independence),
                 "independence")
        declared = {x.name for x in self.inputs}
        seen: dict = {}
        for x in self.independence:
            undeclared = sorted({x.left, x.right} - declared)
            _require(not undeclared, "independence_undeclared_party", repr(undeclared))
            if x.key in seen:
                _require(seen[x.key].state is x.state, "independence_conflict", repr(x.key))
                _require(False, "independence_duplicate",
                         f"{x.key!r}: one assertion per relationship and pair; list several sources in its basis")
            seen[x.key] = x
        _require(self.amendment is None or type(self.amendment) is Amendment, "amendment")
        _require(type(self.exposure_failure_policy) is ExposureFailurePolicy, "exposure_failure_policy")

    def render(self) -> bytes:
        doc = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, **_canonical(self)}
        return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")

    @property
    def contract_id(self) -> str:
        return hashlib.sha256(self.render()).hexdigest()


@dataclass(frozen=True)
class DraftContract:
    """A plan with its unresolved choices NAMED. Sealing refuses while any remain."""

    analysis_id: str
    unresolved: tuple                 # names of decisions not yet made, e.g. ("reference inclusion rule",)
    target: Target | None = None
    inputs: tuple = ()
    families: Families | None = None
    transformations: tuple = ()
    execution: Execution | None = None
    evaluation: Evaluation | None = None
    independence: tuple = ()
    amendment: Amendment | None = None
    exposure_failure_policy: ExposureFailurePolicy | None = None

    def __post_init__(self) -> None:
        _text(self.analysis_id, "analysis_id")
        _texts(self.unresolved, "unresolved", nonempty=False)

    def seal(self) -> SealedContract:
        _require(not self.unresolved, "contract_unresolved", repr(self.unresolved))
        for name in ("target", "families", "execution", "evaluation", "exposure_failure_policy"):
            _require(getattr(self, name) is not None, "contract_incomplete", name)
        return SealedContract(self.analysis_id, self.target, self.inputs, self.families, self.transformations,
                              self.execution, self.evaluation, self.independence, self.amendment,
                              self.exposure_failure_policy)
