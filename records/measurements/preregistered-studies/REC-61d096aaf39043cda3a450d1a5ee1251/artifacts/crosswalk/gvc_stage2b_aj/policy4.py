"""Stage 1D-1c.2B, aa.2 interface repair (delivery ai, 2026-11-25): policy identity gvc.stage2b.policy/4.
Author: Monzia Moodie.

Derived mechanically from the issued policy/3 module (gvc_stage2b_ah/policy3.py, SHA-256 decd58c7...), which stays
byte-identical as the historical research authority. Changes, all from the owner ruling of 2026-11-25 (ah review):
  * certificates require the ordered release pair (publisher v32, target v50); a reversed pair is a refusal
  * the unsealed consequence/binding entry points of policy/3 are REMOVED; consequences and row binding exist only on a
    SealedProduct (context.py) built from verified bytes, with one translator (translator.py)
  * the builder publishes a promotion receipt only after explicit closure, and checks every fact vector against an
    independent recomputation (facts_independent.py)

Text of policy/3 follows (identities updated).

Implements the owner's ruling of 2026-11-25 (hold promotion of the ag policy/2 implementation; six repairs; ag-Q1 = A as
descriptive science, B retained for primary admission). policy/1 and policy/2 stay byte-identical and are recorded as
predecessors by digest. Three identities are kept apart:
  * semantics   POLICY3_DIGEST     rule text plus predecessor (changes only when a rule changes)
  * executable  implementation_identity()   SHA-256 of every module file of this package (changes with any code change)
  * protocol    the ag-Q1 descriptive protocol stays the issued policy/3 protocol (6a1e0160...); the ah-Q1 rendering
                registry protocol is initiators.registry_protocol()

Repairs, each measured or reproduced in delivery ah:
  1  the genome witness is a per-(release, transcript) ledger bound to the pinned genome, the exact segment string of the
     model and the complete membership; the builder compares the extraction with the release FASTA itself
  2  membership keys use the schema-bound injective codec (codec.py) for sorting, equality and digests
  3  every certificate dimension is AGREE / DISAGREE / UNAVAILABLE / CONFLICT / NOT_APPLICABLE; missing evidence can never
     yield "molecule changed"; release models validate their geometry on construction
  4  an allele consequence is DERIVED from validated geometry and sequence and every AlphaMissense row is bound
     codon -> residue before it may be observed; in policy/4 both exist only on context.SealedProduct
  5  closure plans and receipts are validated independently (types, digest grammar, bounds) before they are compared
  6  residue-level consequences use a versioned translation profile (translation.py); recoding features defer them
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .translation import TranslationProfile, profile_for

logger = logging.getLogger(__name__)

SCHEMA = "gvc.stage2b.policy/4"
PREDECESSORS = (("gvc.stage2b.policy/1", "35fd7880cca02047810ab31eba1f8abddf8e2090e0fd01236bb2b4a94ee91060"),
                ("gvc.stage2b.policy/2", "90a2626aa66d95a7d6cf76fe63dd0052bc10df37bfd11f01fc553a6528abbe0b"),
                ("gvc.stage2b.policy/3", "9de70af55edacc2965e0eb8ea0845f89ba8f96d3546fdcfe31af92000c646e31"))
AH_ISSUED_POLICY3_FILE_SHA256 = "decd58c7f4e85c2e27b131b3b834a9e254d519098a2c2f331f94d9f75f6c8ef1"
AG_ISSUED_POLICY2_FILE_SHA256 = "93370c88ccbec92a4f36b3b79b9a3a6bae5e880e6ea701901b47bd153487c750"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
ENST_V = re.compile(r"ENST\d{11}\.\d+(?:_PAR_Y)?\Z")
CONTIGS = frozenset([f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"])
PV = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])([1-9]\d*)([ACDEFGHIKLMNPQRSTVWY])\Z")
BASES = frozenset("ACGT")


class Refusal(ValueError):
    """The input cannot be given a scientific interpretation without guessing."""


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def canonical_digest(domain: str, payload) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(domain.encode("ascii") + b"\0" + raw).hexdigest()


def _sha(v, what: str) -> str:
    if type(v) is not str or HEX64.fullmatch(v) is None:
        raise Refusal(f"{what}: lower-case SHA-256 required, got {v!r}")
    return v


# ---------------------------------------------------------------------------------------------------------------------------
# Identities
# ---------------------------------------------------------------------------------------------------------------------------
AMENDMENTS: dict[str, str] = {
    "AM_EVIDENCE_TRISTATE": "each certificate dimension (geometry, sense CDS bytes, protein bytes, publisher genome witness, "
                            "target genome witness, publisher-scored residues) is AGREE, DISAGREE, UNAVAILABLE, CONFLICT or "
                            "NOT_APPLICABLE. Precedence: CONFLICT (an internally inconsistent input) refuses; an observed "
                            "DISAGREE establishes a molecular difference in that dimension and is reported with every other "
                            "non-AGREE dimension; UNAVAILABLE alone refuses certification and never yields a molecular state",
    "AM_GENOME_WITNESS_BOUND": "a genome witness row counts only for the pinned genome, the same release, versioned transcript, "
                               "contig, strand and SHA-256 of the transcript-ordered segment string of the model it certifies; "
                               "the ledger must equal the required (release, transcript) membership exactly; the producer "
                               "never sees the expected digest",
    "AM_RELEASE_MODEL_VALID": "a release model is refused at construction unless its segments are 1-based closed, in transcript "
                              "order, non-overlapping and parallel to integer phases in {0,1,2}, complete or partial alike",
    "AM_MEMBERSHIP_CODEC": "membership keys are schema-bound canonical JSON arrays (type-preserving, injective, re-encoded on "
                           "read); the same bytes serve sorting, equality and digests",
    "AM_ROW_RESIDUE_BINDING": "an AlphaMissense row is OBSERVED only when its genomic allele, through the validated geometry, "
                              "the genome-witnessed CDS and the release translation profile, lands on the residue, reference "
                              "amino acid and alternative amino acid of its protein_variant; a residue offset, a letter "
                              "mismatch, a partial codon or a deferred profile is a distinct state and never a fallback. A "
                              "matching reference amino acid alone is not evidence of binding",
    "AM_TRANSLATION_PROFILE": "residue-level consequences use a versioned profile chosen from annotation facts (vertebrate "
                              "mitochondrial code, NCBI table 2, for chrM; standard code otherwise); selenocysteine, readthrough "
                              "or slippage features defer the consequence while sequence observations stand",
    "AM_SCORED_POSITION_MARKS": "'-' (position not scored) and '?' (conflicting reference letters at one position) are distinct: "
                                "'-' is uncovered, '?' is a CONFLICT",
    "AM_INCOMPLETE_CDS_PRIMARY": "owner ruling ag-Q1 (2026-11-25): every incomplete-5' CDS transcript stays "
                                 "AM_INCOMPLETE_CDS_UNRESOLVED for both primary arms; descriptive findings never confer admission",
    "CLOSURE_VALIDATED": "a closure plan and each receipt are validated independently (string unit identifiers, digest grammar, "
                         "non-negative integer counts, zero only when scheduled as empty) before they are compared",
    "AM_ORDERED_RELEASE_PAIR": "a certificate compares the publisher release (GENCODE v32) with the target release (GENCODE 50) "
                               "in that order; any other role assignment is a refusal",
    "AM_SEALED_PRODUCT_ONLY": "a consequence or an AlphaMissense row binding is computed only on a release product sealed from "
                              "verified bytes: the model's sense-CDS and protein digests must be present and equal to the "
                              "supplied bytes, the genome witness must AGREE, and the codon grid is derived inside the sealed "
                              "product by the single translator; callers supply only a typed source row",
    "AM_INITIATION_ENDPOINT": "an allele in the first complete codon of a complete-5' model, or of a model whose released residue 1 "
                              "is rendered M without initiator or annotated-start support, is an initiation-codon endpoint and "
                              "is never an ordinary substitution",
    "AM_SINGLE_TRANSLATOR": "numbering and translation share one implementation with explicit 5'/3' completeness, profile "
                            "initiators, terminator-at-physical-end and incomplete-stop rules",
    "AM_CLOSED_PUBLICATION": "a promotion receipt is written only when membership, per-key reconciliation, the independent fact "
                             "recomputation, the decision oracle, witness use and refusals all close; otherwise only "
                             "diagnostics are written and the run exits non-zero",
    "AM_FIRST_RESIDUE_RENDERING": "owner ruling ah-Q1: a release pair whose proteins differ only at residue 1 is recorded as a "
                                  "rendering observation; the issued states are unchanged and no pair newly enters an arm",
}


def policy_digest() -> str:
    return canonical_digest("gvc.stage2b.policy/4", {"schema": SCHEMA, "predecessors": [list(p) for p in PREDECESSORS],
                                                     "amendments": dict(sorted(AMENDMENTS.items()))})


def implementation_identity() -> dict:
    root = Path(__file__).resolve().parent
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}
    return {"package": __name__.rsplit(".", 1)[0], "files": files,
            "sha256": canonical_digest("gvc.stage2b.implementation/4", files)}


# ---------------------------------------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------------------------------------
class Fact(str, Enum):
    AGREE = "AGREE"
    DISAGREE = "DISAGREE"
    UNAVAILABLE = "UNAVAILABLE"
    CONFLICT = "CONFLICT"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CertState(str, Enum):        # the eight qualification states of policy/2, unchanged (owner ruling ag-Q1)
    VERSION_EXACT = "AM_VERSION_EXACT"
    SEQUENCE_CERTIFIED_EQUIVALENT = "AM_SEQUENCE_CERTIFIED_EQUIVALENT"
    VERSION_EQUAL_MOLECULE_CHANGED = "AM_VERSION_EQUAL_MOLECULE_CHANGED"
    VERSION_DIFFERS_NOT_EQUIVALENT = "AM_VERSION_DIFFERS_NOT_EQUIVALENT"
    PHASE_UNRESOLVED = "AM_PHASE_UNRESOLVED"
    INCOMPLETE_CDS_UNRESOLVED = "AM_INCOMPLETE_CDS_UNRESOLVED"
    COUNTERPART_NONCODING = "AM_COUNTERPART_NONCODING"
    PROVENANCE_UNRESOLVED = "AM_PROVENANCE_UNRESOLVED"


SOURCE_CDS_PHASE_METADATA_DEFECT = "SOURCE_CDS_PHASE_METADATA_DEFECT"
DIMENSIONS = ("geometry", "sense_cds", "protein", "genome_publisher", "genome_target", "scored_residues")


def segment_string(segments: Sequence[tuple[int, int]]) -> str:
    return ";".join(f"{a}-{b}" for a, b in segments)


def validate_geometry(segments, strand: str) -> tuple[tuple[int, int], ...]:
    if strand not in ("+", "-") or type(segments) is not tuple or not segments:
        raise Refusal("strand and a non-empty tuple of segments required")
    for s in segments:
        if type(s) is not tuple or len(s) != 2 or any(type(x) is not int for x in s) or not 1 <= s[0] <= s[1]:
            raise Refusal(f"segment {s!r} is not a 1-based closed integer interval")
    asc = sorted(segments)
    if any(x[1] >= y[0] for x, y in zip(asc, asc[1:])):
        raise Refusal("overlapping or duplicate segments")
    if list(segments) != (asc if strand == "+" else asc[::-1]):
        raise Refusal("segments are not in transcript order")
    return segments


def conditional_phases(segments, strand: str, seed: int) -> tuple[int, ...]:
    """p_j = (s - sum_{i<j} L_i) mod 3 (owner ruling, 2026-11-25); s = 0 is the complete-5' special case."""
    validate_geometry(segments, strand)
    if type(seed) is not int or seed not in (0, 1, 2):
        raise Refusal("seed phase must be 0, 1 or 2")
    out, consumed = [], 0
    for a, b in segments:
        out.append((seed - consumed) % 3)
        consumed += b - a + 1
    return tuple(out)


@dataclass(frozen=True, slots=True)
class ReleaseModel:
    release: str
    transcript: str
    chrom: str
    strand: str
    segments: tuple[tuple[int, int], ...]
    phases: tuple[int, ...]
    start_nf: bool
    end_nf: bool
    exception_features: frozenset[str]
    fasta_sense_cds_sha256: str | None
    protein_sha256: str | None
    start_codon_first_codon: bool = False   # an aligned start_codon feature covers the first three CDS bases (native GTF)

    def __post_init__(self):
        if self.release not in ("v32", "v50"):
            raise Refusal("release must be v32 or v50")
        if type(self.transcript) is not str or ENST_V.fullmatch(self.transcript) is None:
            raise Refusal("versioned transcript required")
        if self.chrom not in CONTIGS:
            raise Refusal(f"contig {self.chrom!r} outside the declared universe")
        validate_geometry(self.segments, self.strand)
        if type(self.phases) is not tuple or len(self.phases) != len(self.segments) or \
                any(type(p) is not int or p not in (0, 1, 2) for p in self.phases):
            raise Refusal("phases must be a tuple of 0/1/2 parallel to the segments")
        if type(self.start_nf) is not bool or type(self.end_nf) is not bool:
            raise Refusal("completeness flags must be measured bools")
        if type(self.start_codon_first_codon) is not bool:
            raise Refusal("start-codon alignment must be a measured bool")
        if type(self.exception_features) is not frozenset:
            raise Refusal("exception features must be a frozenset")
        for f in ("fasta_sense_cds_sha256", "protein_sha256"):
            if getattr(self, f) is not None:
                _sha(getattr(self, f), f)

    @property
    def segments_sha256(self) -> str:
        return sha256_text(segment_string(self.segments))

    @property
    def coding_length(self) -> int:
        return sum(b - a + 1 for a, b in self.segments)

    @property
    def expected_phases(self) -> tuple[int, ...] | None:
        return None if self.start_nf else conditional_phases(self.segments, self.strand, 0)

    @property
    def profile(self) -> TranslationProfile | None:
        return profile_for(self.chrom, self.exception_features)


@dataclass(frozen=True, slots=True)
class WitnessRow:
    release: str
    transcript: str
    chrom: str
    strand: str
    segments_sha256: str
    extracted_sense_sha256: str
    extracted_len: int


class GenomeWitness:
    """A per-row witness ledger (gvc.ah.genome-witness-rows/1) verified against its manifest and the pinned genome."""

    SCHEMA = "gvc.ah.genome-witness-rows/1"
    HEADER = ["release", "transcript", "chrom", "strand", "segments_sha256", "extracted_sense_sha256", "extracted_len"]

    def __init__(self, manifest: Mapping, rows_bytes: bytes, *, genome_sha256: str, segments_tsv_sha256: str):
        if manifest.get("schema") != self.SCHEMA or manifest.get("compares_expected_digest") is not False:
            raise Refusal("witness manifest schema or producer contract differs")
        if manifest.get("genome_sha256") != _sha(genome_sha256, "pinned genome"):
            raise Refusal("witness was produced on another genome")
        if manifest.get("segments_tsv_sha256") != _sha(segments_tsv_sha256, "segments table"):
            raise Refusal("witness was produced from another segment manifest")
        if hashlib.sha256(rows_bytes).hexdigest() != manifest.get("rows_tsv_sha256"):
            raise Refusal("witness rows are not the bytes named by the manifest")
        lines = rows_bytes.decode("ascii").split("\n")
        if lines[0].split("\t") != self.HEADER or lines[-1] != "":
            raise Refusal("witness header or terminal newline differs")
        self.rows: dict[tuple[str, str], WitnessRow] = {}
        for line in lines[1:-1]:
            f = line.split("\t")
            if len(f) != 7:
                raise Refusal("witness row arity")
            r = WitnessRow(f[0], f[1], f[2], f[3], _sha(f[4], "segments_sha256"), _sha(f[5], "extracted"), int(f[6]))
            if r.release not in ("v32", "v50") or ENST_V.fullmatch(r.transcript) is None or r.chrom not in CONTIGS or \
                    r.strand not in "+-" or str(r.extracted_len) != f[6] or r.extracted_len < 1:
                raise Refusal(f"malformed witness row {line[:80]!r}")
            if (r.release, r.transcript) in self.rows:
                raise Refusal("duplicate witness row")
            self.rows[(r.release, r.transcript)] = r
        if len(self.rows) != manifest.get("rows"):
            raise Refusal("witness row count differs from the manifest")
        self.used: set[tuple[str, str]] = set()

    def fact(self, m: ReleaseModel) -> tuple[Fact, str]:
        r = self.rows.get((m.release, m.transcript))
        if r is None:
            return Fact.UNAVAILABLE, "no witness row"
        self.used.add((m.release, m.transcript))
        if (r.chrom, r.strand, r.segments_sha256, r.extracted_len) != (m.chrom, m.strand, m.segments_sha256,
                                                                       m.coding_length):
            return Fact.CONFLICT, "witness row is for another geometry"
        if m.fasta_sense_cds_sha256 is None:
            return Fact.UNAVAILABLE, "release FASTA coding sequence unavailable"
        return (Fact.AGREE, "") if r.extracted_sense_sha256 == m.fasta_sense_cds_sha256 else (Fact.DISAGREE, "extracted "
                                                                                              "bases differ from FASTA")


@dataclass(frozen=True, slots=True)
class ScoredEvidence:
    """Publisher-scored protein reconstructed from protein_variant, compared with the target released protein."""
    scored: int
    differing: int
    conflicts: int
    uncovered: int

    def __post_init__(self):
        for f in ("scored", "differing", "conflicts", "uncovered"):
            if type(getattr(self, f)) is not int or getattr(self, f) < 0:
                raise Refusal(f"{f} must be a non-negative int")
        if self.differing > self.scored:
            raise Refusal("more differing residues than scored residues")

    @classmethod
    def compare(cls, scored_protein: str | None, target_protein: str | None) -> "ScoredEvidence | None":
        if scored_protein is None or target_protein is None:
            return None
        if set(scored_protein) - set("ACDEFGHIKLMNPQRSTVWY-?"):
            raise Refusal("unrecognised scored-protein symbol")
        sc = [(i, a) for i, a in enumerate(scored_protein) if a not in "-?"]
        diff = sum(1 for i, a in sc if i >= len(target_protein) or target_protein[i] != a)
        return cls(len(sc), diff, scored_protein.count("?"), scored_protein.count("-"))

    @property
    def fact(self) -> Fact:
        if self.conflicts:
            return Fact.CONFLICT
        if self.scored == 0:
            return Fact.UNAVAILABLE
        return Fact.DISAGREE if self.differing else Fact.AGREE


@dataclass(frozen=True, slots=True)
class Disposition:
    state: CertState | None              # None = refused (intake), never a molecular state
    annotation_quality: str | None
    facts: tuple[tuple[str, Fact], ...]
    reasons: tuple[str, ...]

    @property
    def label(self) -> str:
        return self.state.value if self.state is not None else "REFUSED"


def _fact_equal(a, b) -> Fact:
    return Fact.UNAVAILABLE if a is None or b is None else (Fact.AGREE if a == b else Fact.DISAGREE)


def certify(publisher: ReleaseModel | None, target: ReleaseModel | None, *, target_noncoding: bool,
            scored: ScoredEvidence | None, witness_publisher: tuple[Fact, str] | None,
            witness_target: tuple[Fact, str] | None) -> Disposition:
    """The certificate decision. Every fact is computed here from typed inputs; the precedence is documented in AMENDMENTS."""
    if type(target_noncoding) is not bool or (target_noncoding and target is not None):
        raise Refusal("a non-coding counterpart has no coding model")
    if publisher is not None and publisher.release != "v32":
        raise Refusal("the publisher model must be the GENCODE v32 release model")
    if target is not None and target.release != "v50":
        raise Refusal("the target model must be the GENCODE 50 release model")
    if publisher is None:
        return Disposition(CertState.PROVENANCE_UNRESOLVED, None, (), ("no publisher-release coding model",))
    if target is None:
        st = CertState.COUNTERPART_NONCODING if target_noncoding else CertState.PROVENANCE_UNRESOLVED
        return Disposition(st, None, (), ("target counterpart non-coding" if target_noncoding else "no target model",))
    p, t = publisher, target
    if p.transcript.split(".")[0] != t.transcript.split(".")[0] or p.transcript.endswith("_PAR_Y") != \
            t.transcript.endswith("_PAR_Y"):
        raise Refusal("a certificate compares one stable transcript")
    facts = {
        "geometry": Fact.AGREE if (p.chrom, p.strand, p.segments) == (t.chrom, t.strand, t.segments) else Fact.DISAGREE,
        "sense_cds": _fact_equal(p.fasta_sense_cds_sha256, t.fasta_sense_cds_sha256),
        "protein": _fact_equal(p.protein_sha256, t.protein_sha256),
        "genome_publisher": (witness_publisher or (Fact.UNAVAILABLE, ""))[0],
        "genome_target": (witness_target or (Fact.UNAVAILABLE, ""))[0],
        "scored_residues": scored.fact if scored is not None else Fact.UNAVAILABLE,
    }
    ft = tuple((d, facts[d]) for d in DIMENSIONS)
    bad = tuple(f"{d}={f.value}" for d, f in ft if f is not Fact.AGREE)
    same = p.transcript == t.transcript
    if any(f is Fact.CONFLICT for f in facts.values()):
        return Disposition(None, None, ft, ("CONFLICT",) + bad)
    if any(f is Fact.DISAGREE for f in facts.values()):
        st = CertState.VERSION_EQUAL_MOLECULE_CHANGED if same else CertState.VERSION_DIFFERS_NOT_EQUIVALENT
        return Disposition(st, None, ft, bad)
    if bad:
        return Disposition(None, None, ft, ("EVIDENCE_UNAVAILABLE",) + bad)
    if p.start_nf or t.start_nf:
        return Disposition(CertState.INCOMPLETE_CDS_UNRESOLVED, None, ft, ("incomplete 5' CDS",))
    if t.phases != t.expected_phases:
        return Disposition(CertState.PHASE_UNRESOLVED, None, ft, ("target phases differ from recomputed",))
    if p.phases == t.phases:
        return Disposition(CertState.VERSION_EXACT if same else CertState.SEQUENCE_CERTIFIED_EQUIVALENT, None, ft, ())
    if same:   # molecule identical, target verified, publisher phases differ from the recomputed ones (owner af-Q1)
        return Disposition(CertState.VERSION_EXACT, SOURCE_CDS_PHASE_METADATA_DEFECT, ft, ("source phase metadata defect",))
    return Disposition(CertState.PHASE_UNRESOLVED, None, ft, ("publisher phases differ, versions differ",))


# Independent oracle: the same decision written as an explicit table over the fact pattern (used per key by the builder and
# exhaustively by the tests); disagreement between `certify` and `oracle` is a refusal of the whole run.
def oracle(facts: Mapping[str, Fact], *, same_version: bool, start_nf_any: bool, target_phases_ok: bool,
           phases_equal: bool) -> tuple[str, str | None]:
    values = [facts[d] for d in DIMENSIONS]
    if Fact.CONFLICT in values:
        return ("REFUSED", None)
    if Fact.DISAGREE in values:
        return (("AM_VERSION_EQUAL_MOLECULE_CHANGED", None) if same_version else ("AM_VERSION_DIFFERS_NOT_EQUIVALENT", None))
    if Fact.UNAVAILABLE in values or Fact.NOT_APPLICABLE in values:
        return ("REFUSED", None)
    table = {
        (True, False, True, True): ("AM_VERSION_EXACT", None),
        (False, False, True, True): ("AM_SEQUENCE_CERTIFIED_EQUIVALENT", None),
        (True, False, True, False): ("AM_VERSION_EXACT", SOURCE_CDS_PHASE_METADATA_DEFECT),
        (False, False, True, False): ("AM_PHASE_UNRESOLVED", None),
    }
    if start_nf_any:
        return ("AM_INCOMPLETE_CDS_UNRESOLVED", None)
    if not target_phases_ok:
        return ("AM_PHASE_UNRESOLVED", None)
    return table[(same_version, start_nf_any, target_phases_ok, phases_equal)]


# ---------------------------------------------------------------------------------------------------------------------------
# Closure (repair 5)
# ---------------------------------------------------------------------------------------------------------------------------
_UNIT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")


@dataclass(frozen=True, slots=True)
class PlannedUnit:
    unit_id: str
    source_sha256: str
    planned_rows: int
    scheduled_empty: bool = False

    def __post_init__(self):
        if type(self.unit_id) is not str or _UNIT.fullmatch(self.unit_id) is None:
            raise Refusal(f"unit id {self.unit_id!r} invalid")
        _sha(self.source_sha256, "plan source")
        if type(self.planned_rows) is not int or self.planned_rows < 0 or type(self.scheduled_empty) is not bool:
            raise Refusal("planned rows must be a non-negative int; scheduled_empty a bool")
        if (self.planned_rows == 0) != self.scheduled_empty:
            raise Refusal("a zero-row unit must be scheduled as empty, and only then")


@dataclass(frozen=True, slots=True)
class UnitReceipt:
    unit_id: str
    source_sha256: str
    planned_rows: int
    observed_rows: int
    payload_sha256: str
    policy_sha256: str

    def __post_init__(self):
        if type(self.unit_id) is not str or _UNIT.fullmatch(self.unit_id) is None:
            raise Refusal(f"receipt unit id {self.unit_id!r} invalid")
        for f in ("source_sha256", "payload_sha256", "policy_sha256"):
            _sha(getattr(self, f), f"receipt {f}")
        for f in ("planned_rows", "observed_rows"):
            if type(getattr(self, f)) is not int or getattr(self, f) < 0:
                raise Refusal(f"receipt {f} must be a non-negative int")


def verify_global_closure(plan: Sequence[PlannedUnit], receipts: Sequence[UnitReceipt], *, policy_sha256: str) -> str:
    _sha(policy_sha256, "policy_sha256")
    if not plan:
        raise Refusal("empty plan")
    units = {}
    for u in plan:
        if type(u) is not PlannedUnit or u.unit_id in units:
            raise Refusal("untyped or duplicate planned unit")
        units[u.unit_id] = u
    found = {}
    for r in receipts:
        if type(r) is not UnitReceipt or r.unit_id in found:
            raise Refusal("untyped or duplicate receipt")
        found[r.unit_id] = r
    if set(found) != set(units):
        raise Refusal("missing or unexpected work unit")
    for k, u in units.items():
        r = found[k]
        if (r.source_sha256, r.planned_rows, r.observed_rows, r.policy_sha256) != (u.source_sha256, u.planned_rows,
                                                                                   u.planned_rows, policy_sha256):
            raise Refusal(f"unit {k} differs from the validated plan")
    return canonical_digest("gvc.stage2b.global-closure/3", {"policy": policy_sha256, "units": [
        [k, units[k].source_sha256, units[k].planned_rows, found[k].payload_sha256] for k in sorted(units)]})


