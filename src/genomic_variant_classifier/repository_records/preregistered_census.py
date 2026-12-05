"""The PREREGISTERED-CENSUS evidence record: one census study frozen in ONE anchored freeze (C0), executed by two independent
implementations, reconciled once, with every deviation from the frozen programs declared -- its own profile beside the F0/F1
profile of preregistered_study.py, dispatched by the manifest's `schema`, never by what the manifest happens to contain.

Owner decision 2026-12-02 (decision file SHA-256 ed6f38389ea02ed4ef8ac6bf651c5bc855a816d78a17e59a94981b06e0a5358c), Delivery 1:
"Keep the original profile and its obligations intact. Add an explicitly dispatched census profile with one C0 anchor, two
implementation receipts, one reconciliation result and one disclosed deviation ... The record under review must not be able to
remove its own obligations by omitting a stage from its manifest." Each obligation below is a REQUIRED part of the manifest and a
stage of `verify`; a manifest that leaves one out does not parse.

WHAT THE CENSUS PROFILE ADDS TO THE SHARED MACHINERY
----------------------------------------------------
    one freeze          C0: manifest, nonce-bearing request, reply; verified offline against the published root
    implementations     A and B: each receipt names a C0 package member as its program (by digest), states that no score
                        column was decoded, and names the records digest; A's and B's records are the same bytes
    reconciliation      the result names those records, is closed, passes its controls and finds 0 differences; the program
                        that produced it is C0's frozen reconcile program OR exactly one declared deviation's program
    deviations          each: the frozen program (a C0 member), the program used, the measured line difference (added and
                        removed lines), the equivalence witness that cites both digests, and the report phrases that disclose
                        it; a declared deviation must be the one that produced the result (no decorative deviations)
    deleted             intermediates documented as deleted: their RECORDED identity (a full digest, or only the prefix that was
                        recorded -- never a reconstructed one), size, date and reason; identity, not present recoverability
    family route        an object C0 names that the parent record already inventories resolves THERE (one disposition per
                        object across the family); its digest, size and disclosure must agree with the parent's entry
    claims              sources: freeze (C0 pointers), result (pointers into the result), receipt (pointers into A's or B's
                        receipt), report (an exact phrase of the merged report), parent_claim (a claim of the parent record,
                        whose F1 manifest digest C0 commits); every census claim is score_free (columns 8 to 10 never decoded)

Ratios name their numerator and denominator claims and the populations those claims must have, so substituting the parent's
51,329 support losses for the census's 49,183 no_source_row observations is refused by name. Closures state sums that must
hold, so exchanging a positive-control count with a population count keeps the grand total and breaks the population closure.

Author: Monzia Moodie
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from . import preregistered_study as ps
from .classification import DisclosureClass
from .identity import RecordId
from .timestamp_token import pem_to_der, verify_reply

logger = logging.getLogger(__name__)

__all__ = ["SCHEMA", "SCHEMA_VERSION", "FREEZE", "CLAIM_SOURCES", "CensusObject", "CensusClaim", "DeletedObject", "Deviation",
           "CensusStudyRecord", "parse_study_record", "census_claims_table_markdown"]

SCHEMA = "gvc.preregistered-census-record"
SCHEMA_VERSION = 1
FREEZE = "C0"
CLAIM_SOURCES = ("freeze", "result", "receipt", "report", "parent_claim")
IMPLEMENTATIONS = ("A", "B")
RESULT_SCHEMA = "gvc.census.nsr-result/1"
RECEIPT_SCHEMAS = {"A": "gvc.census.nsr-receipt-A/1", "B": "gvc.census.nsr-receipt-B/1"}
_C0_POINTER = re.compile(r"C0:(/[^/]+)+")
_PREFIX = re.compile(r"[0-9a-f]{8,63}")
_require = ps._require


def _text(value, what):
    ps._text(value, what)


def _sha(value, what):
    ps._sha(value, what)


# ------------------------------------------------------------------ objects

class CensusObject(ps.StudyObject):
    """An object of a census record: the shared contract, with C0's pointer grammar and one more route, `family`."""

    _FREEZE_ORDER = (FREEZE,)
    _POINTER_GRAMMAR = _C0_POINTER
    _ROUTE_VOCABULARY = ps.ROUTES + ("family",)

    def _check_profile_route(self, what: str) -> None:
        # route == "family": inventoried, with its own disposition, by the sibling record named in `reference`
        RecordId(self.reference)
        _require(self.paths == (), "{}: a family object has no path in this record".format(what))
        _text(self.reason, "{} reason".format(what))
        _require(self.git_blob_sha1 == "", "{}: the sibling record carries any withheld blob id".format(what))
        _require(self.disclosure in (DisclosureClass.PUBLIC_VERBATIM, DisclosureClass.HASH_ONLY_PUBLIC),
                 "{}: disclosure".format(what))


@dataclass(frozen=True)
class DeletedObject:
    """An intermediate documented as deleted: its recorded identity, never a reconstructed one."""

    id: str
    statement: str
    size: int
    sha256: str          # the full digest, when one was recorded; "" otherwise
    digest_prefix: str   # the prefix that was recorded, when no full digest was; "" otherwise
    deleted_on: str
    reason: str

    def __post_init__(self) -> None:
        _require(type(self.id) is str and ps._ID.fullmatch(self.id) is not None, "deleted id {!r}".format(self.id))
        for k in ("statement", "reason"):
            _text(getattr(self, k), "deleted {} {}".format(self.id, k))
        _require(type(self.size) is int and self.size > 0, "deleted {}: size".format(self.id))
        _require(type(self.sha256) is str and type(self.digest_prefix) is str, "deleted {}: types".format(self.id))
        _require((self.sha256 == "") != (self.digest_prefix == ""),
                 "deleted {}: exactly one of a full digest or a recorded prefix".format(self.id))
        if self.sha256:
            _sha(self.sha256, "deleted {} sha256".format(self.id))
        else:
            _require(_PREFIX.fullmatch(self.digest_prefix) is not None, "deleted {}: prefix of 8 to 63 hex".format(self.id))
        _require(type(self.deleted_on) is str and ps._DATE.fullmatch(self.deleted_on) is not None, "deleted {}: date".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "size": self.size, "sha256": self.sha256,
                "digest_prefix": self.digest_prefix, "deleted_on": self.deleted_on, "reason": self.reason}

    @classmethod
    def from_record(cls, r) -> "DeletedObject":
        ps._keys(r, ("id", "statement", "size", "sha256", "digest_prefix", "deleted_on", "reason"), (), "deleted")
        return cls(r["id"], r["statement"], r["size"], r["sha256"], r["digest_prefix"], r["deleted_on"], r["reason"])


@dataclass(frozen=True)
class Deviation:
    """A program used in place of a frozen one, declared with its measured difference and its equivalence evidence."""

    id: str
    statement: str
    frozen_program: str      # repository path of the C0 member it replaces
    program_used: str        # repository path of the program that ran
    added_lines: int
    removed_lines: int
    equivalence: str         # repository path of the equivalence witness (it must cite both digests)
    report_phrases: tuple    # exact phrases of the merged report that disclose it
    decided_after: str       # what existed and what had been seen when it was made

    def __post_init__(self) -> None:
        _require(type(self.id) is str and re.fullmatch(r"C0-D[1-9][0-9]*", self.id) is not None, "deviation id {!r}".format(self.id))
        for k in ("statement", "frozen_program", "program_used", "equivalence", "decided_after"):
            _text(getattr(self, k), "deviation {} {}".format(self.id, k))
        ps._count(self.added_lines, "deviation {} added_lines".format(self.id))
        ps._count(self.removed_lines, "deviation {} removed_lines".format(self.id))
        _require(type(self.report_phrases) is tuple and self.report_phrases, "deviation {}: report phrases".format(self.id))
        for p in self.report_phrases:
            _text(p, "deviation {} phrase".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "frozen_program": self.frozen_program,
                "program_used": self.program_used, "added_lines": self.added_lines, "removed_lines": self.removed_lines,
                "equivalence": self.equivalence, "report_phrases": list(self.report_phrases), "decided_after": self.decided_after}

    @classmethod
    def from_record(cls, r) -> "Deviation":
        ps._keys(r, ("id", "statement", "frozen_program", "program_used", "added_lines", "removed_lines", "equivalence",
                     "report_phrases", "decided_after"), (), "deviation")
        _require(type(r["report_phrases"]) is list, "deviation: report_phrases must be a list")
        return cls(r["id"], r["statement"], r["frozen_program"], r["program_used"], r["added_lines"], r["removed_lines"],
                   r["equivalence"], tuple(r["report_phrases"]), r["decided_after"])


@dataclass(frozen=True)
class CensusClaim:
    """One count, with its unit, its named population and ONE evidence source. A census reads no score: score_free only."""

    id: str
    statement: str
    value: int
    unit: str
    population: str
    source: str              # freeze | result | receipt | report | parent_claim
    location: str            # freeze: "C0"; result/receipt: a repository path; report: a docs path; parent_claim: a record id
    pointers: tuple          # freeze/result/receipt: JSON pointers whose integer values SUM to value; parent_claim: (claim id,)
    phrase: str              # report: an exact phrase that states the value
    score_basis: str

    def __post_init__(self) -> None:
        _require(type(self.id) is str and ps._ID.fullmatch(self.id) is not None, "claim id {!r}".format(self.id))
        for k in ("statement", "unit", "population"):
            _text(getattr(self, k), "claim {} {}".format(self.id, k))
        ps._count(self.value, "claim {} value".format(self.id))
        _require(self.source in CLAIM_SOURCES, "claim {}: source {!r}".format(self.id, self.source))
        _require(self.score_basis == "score_free", "claim {}: a census reads no score, so every claim is score_free".format(self.id))
        _require(type(self.pointers) is tuple and type(self.phrase) is str, "claim {}: types".format(self.id))
        if self.source == "report":
            _text(self.phrase, "claim {} phrase".format(self.id))
            _require(self.pointers == (), "claim {}: a report claim has a phrase, not pointers".format(self.id))
            _require("{:,}".format(self.value) in self.phrase, "claim {}: the phrase does not state {:,}".format(self.id, self.value))
            _require(self.location.startswith("docs/"), "claim {}: a report is under docs/".format(self.id))
        elif self.source == "parent_claim":
            RecordId(self.location)
            _require(len(self.pointers) == 1 and type(self.pointers[0]) is str and ps._ID.fullmatch(self.pointers[0]) is not None,
                     "claim {}: a parent claim names exactly one claim id".format(self.id))
            _require(self.phrase == "", "claim {}: no phrase".format(self.id))
        else:
            _require(self.pointers and all(type(p) is str and p.startswith("/") for p in self.pointers),
                     "claim {}: pointers required".format(self.id))
            _require(self.phrase == "", "claim {}: a pointer claim has no phrase".format(self.id))
            if self.source == "freeze":
                _require(self.location == FREEZE, "claim {}: a freeze claim's location is C0".format(self.id))
            else:
                _require(self.location.startswith("records/"), "claim {}: location".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "value": self.value, "unit": self.unit, "population": self.population,
                "source": self.source, "location": self.location, "pointers": list(self.pointers), "phrase": self.phrase,
                "score_basis": self.score_basis}

    @classmethod
    def from_record(cls, r) -> "CensusClaim":
        ps._keys(r, ("id", "statement", "value", "unit", "population", "source", "location", "pointers", "phrase",
                     "score_basis"), (), "claim")
        _require(type(r["pointers"]) is list, "claim: pointers must be a list")
        return cls(r["id"], r["statement"], r["value"], r["unit"], r["population"], r["source"], r["location"],
                   tuple(r["pointers"]), r["phrase"], r["score_basis"])


# ------------------------------------------------------------------ the record

_FREEZE_PARTS = ("manifest", "tsq", "tsr")
_IMPLEMENTATION_PARTS = ("program", "receipt", "logs")
_RECONCILIATION_PARTS = ("frozen_program", "program_used", "result", "logs")
_TOP = ("schema", "schema_version", "record_id", "role", "study", "executed_on", "as_of", "approval", "decision_sha256",
        "base_commit", "inventory_preregistered", "parent", "freeze", "trust_anchor", "implementations", "reconciliation",
        "deviations", "deleted", "report", "objects", "claims", "ratios", "closures", "chronology")


def _paths(value, what) -> tuple:
    _require(type(value) is list and value and all(type(p) is str for p in value) and len(set(value)) == len(value),
             "{}: a non-empty list of distinct paths".format(what))
    return tuple(value)


@dataclass(frozen=True)
class CensusStudyRecord:
    """The index of one census study's published evidence. Construction IS validation."""

    record_id: RecordId
    study: str
    executed_on: str         # the date the census ran (UTC)
    as_of: str               # the instant this record was written for publication
    approval: str
    decision_sha256: str
    base_commit: str
    parent: dict             # {"record": REC id, "f1_manifest_sha256": digest}
    freeze: dict             # {"manifest": path, "tsq": path, "tsr": path}
    trust_anchor: dict       # {"root_der": path, "root_pem": path, "fingerprint_sha256": digest}
    implementations: dict    # {"A": {"program": path, "receipt": path, "logs": [paths]}, "B": {...}}
    reconciliation: dict     # {"frozen_program": path, "program_used": path, "result": path, "logs": [paths]}
    deviations: tuple
    deleted: tuple
    report: str              # the merged report (docs/measurements/...)
    objects: tuple
    claims: tuple
    ratios: tuple
    closures: tuple
    chronology: tuple

    @property
    def root(self) -> PurePosixPath:
        return ps.family_root() / self.record_id.value

    def __post_init__(self) -> None:
        _require(type(self.record_id) is RecordId, "record_id: a RecordId")
        _text(self.study, "study")
        _require(type(self.executed_on) is str and ps._DATE.fullmatch(self.executed_on) is not None, "executed_on: YYYY-MM-DD")
        _require(type(self.as_of) is str and ps._AS_OF.fullmatch(self.as_of) is not None, "as_of: YYYY-MM-DDTHH:MM:SSZ")
        _require(self.executed_on <= self.as_of[:10], "executed_on is after the publication instant")
        _text(self.approval, "approval")
        _sha(self.decision_sha256, "decision_sha256")
        _require(type(self.base_commit) is str and ps._SHA1.fullmatch(self.base_commit) is not None, "base_commit: a full commit id")
        _require(type(self.report) is str and self.report.startswith("docs/measurements/") and self.report.endswith(".md"),
                 "report: a docs/measurements/ Markdown path")
        for kind, items in (("deviations", self.deviations), ("deleted", self.deleted), ("objects", self.objects),
                            ("claims", self.claims), ("ratios", self.ratios), ("closures", self.closures),
                            ("chronology", self.chronology)):
            _require(type(items) is tuple, "{}: a tuple".format(kind))
        object.__setattr__(self, "objects", tuple(sorted(self.objects, key=lambda o: o.sha256)))
        _require(all(type(o) is CensusObject for o in self.objects), "objects: CensusObject only")
        _require(len({o.sha256 for o in self.objects}) == len(self.objects), "objects: a digest listed twice")
        artifacts = self.root / "artifacts"
        seen = {}
        for o in self.objects:
            for p in o.paths:
                _require(artifacts in PurePosixPath(p).parents, "object {}: {} is not beneath {}".format(o.sha256[:12], p, artifacts))
                _require(p not in seen, "path {} is claimed by two objects".format(p))
                seen[p] = o
        lowered = {}
        for p in seen:
            _require(p.lower() not in lowered, "paths {} and {} differ only in case".format(p, lowered.get(p.lower())))
            lowered[p.lower()] = p
        # the parent and the family route
        _require(type(self.parent) is dict and sorted(self.parent) == ["f1_manifest_sha256", "record"], "parent: record, f1_manifest_sha256")
        RecordId(self.parent["record"])
        _require(self.parent["record"] != self.record_id.value, "parent: a record is not its own parent")
        _sha(self.parent["f1_manifest_sha256"], "parent f1_manifest_sha256")
        for o in self.objects:
            if o.route == "family":
                _require(o.reference == self.parent["record"], "object {}: the family route resolves only in the parent record".format(o.sha256[:12]))
        # the freeze and the trust anchor are published
        _require(type(self.freeze) is dict and sorted(self.freeze) == sorted(_FREEZE_PARTS), "freeze: {}".format(_FREEZE_PARTS))
        for part in _FREEZE_PARTS:
            _require(self.freeze[part] in seen, "freeze {}: {!r} is not a published path".format(part, self.freeze[part]))
        _require(type(self.trust_anchor) is dict and sorted(self.trust_anchor) == ["fingerprint_sha256", "root_der", "root_pem"],
                 "trust_anchor: root_der, root_pem, fingerprint_sha256")
        for part in ("root_der", "root_pem"):
            _require(self.trust_anchor[part] in seen, "trust_anchor {}: not a published path".format(part))
        _sha(self.trust_anchor["fingerprint_sha256"], "trust_anchor fingerprint")
        _require(seen[self.trust_anchor["root_der"]].sha256 == self.trust_anchor["fingerprint_sha256"],
                 "trust_anchor: the fingerprint is not the SHA-256 of the published DER")
        # two implementations, one reconciliation: REQUIRED, with every part published
        _require(type(self.implementations) is dict and sorted(self.implementations) == list(IMPLEMENTATIONS),
                 "implementations: exactly A and B")
        for name in IMPLEMENTATIONS:
            part = self.implementations[name]
            _require(type(part) is dict and sorted(part) == sorted(_IMPLEMENTATION_PARTS),
                     "implementation {}: {}".format(name, _IMPLEMENTATION_PARTS))
            for p in (part["program"], part["receipt"]) + _paths(part["logs"], "implementation {} logs".format(name)):
                _require(p in seen, "implementation {}: {!r} is not a published path".format(name, p))
        _require(self.implementations["A"]["program"] != self.implementations["B"]["program"],
                 "implementations: A and B must be different programs")
        rec = self.reconciliation
        _require(type(rec) is dict and sorted(rec) == sorted(_RECONCILIATION_PARTS), "reconciliation: {}".format(_RECONCILIATION_PARTS))
        for p in (rec["frozen_program"], rec["program_used"], rec["result"]) + _paths(rec["logs"], "reconciliation logs"):
            _require(p in seen, "reconciliation: {!r} is not a published path".format(p))
        # deviations: the program that produced the result is the frozen one, or EXACTLY ONE declared deviation's
        _require(all(type(d) is Deviation for d in self.deviations) and len({d.id for d in self.deviations}) == len(self.deviations),
                 "deviations: ids")
        for d in self.deviations:
            for p in (d.frozen_program, d.program_used, d.equivalence):
                _require(p in seen, "deviation {}: {!r} is not a published path".format(d.id, p))
            _require(seen[d.frozen_program].sha256 != seen[d.program_used].sha256, "deviation {}: the program is unchanged".format(d.id))
        used = seen[rec["program_used"]].sha256
        if used == seen[rec["frozen_program"]].sha256:
            _require(not self.deviations, "deviations: the result came from the frozen program, so a declared deviation is decorative")
        else:
            producing = [d for d in self.deviations if seen[d.program_used].sha256 == used]
            _require(len(producing) == 1, "reconciliation: the result was produced by {} ({}), which is not the frozen program and "
                     "is declared by {} deviation(s), not exactly one".format(rec["program_used"], used[:12], len(producing)))
            _require(producing[0].frozen_program == rec["frozen_program"],
                     "deviation {}: it does not replace the frozen reconciliation program".format(producing[0].id))
            _require(len(self.deviations) == 1, "deviations: a declared deviation must be the one that produced the result")
        _require(all(type(x) is DeletedObject for x in self.deleted) and len({x.id for x in self.deleted}) == len(self.deleted),
                 "deleted: ids")
        # claims, ratios, closures
        _require(all(type(c) is CensusClaim for c in self.claims) and len({c.id for c in self.claims}) == len(self.claims), "claims: ids")
        _require(all(type(r) is ps.Ratio for r in self.ratios) and len({r.id for r in self.ratios}) == len(self.ratios), "ratios: ids")
        _require(all(type(c) is ps.Closure for c in self.closures) and len({c.id for c in self.closures}) == len(self.closures),
                 "closures: ids")
        receipts = {self.implementations[n]["receipt"] for n in IMPLEMENTATIONS}
        for c in self.claims:
            if c.source == "result":
                _require(c.location == rec["result"], "claim {}: a result claim reads the reconciliation result".format(c.id))
            elif c.source == "receipt":
                _require(c.location in receipts, "claim {}: a receipt claim reads A's or B's receipt".format(c.id))
            elif c.source == "report":
                _require(c.location == self.report, "claim {}: a report claim reads the merged report".format(c.id))
            elif c.source == "parent_claim":
                _require(c.location == self.parent["record"], "claim {}: a parent claim reads the parent record".format(c.id))
        claims = {c.id: c for c in self.claims}
        values = {c.id: c.value for c in self.claims}
        problems = ps.evaluate_closures(self.closures, values) + ps.evaluate_ratios(self.ratios, claims)
        _require(not problems, "claims table: {}".format("; ".join(problems)))
        _require(all(type(e) is ps.ChronologyEvent for e in self.chronology) and len({e.id for e in self.chronology}) == len(self.chronology),
                 "chronology: ids")
        for e in self.chronology:
            _require(e.artifact == "" or e.artifact in seen, "event {}: {} is not a published path".format(e.id, e.artifact))
            _require(e.artifact or not (e.cites or e.must_not_cite), "event {}: a citation check needs an artifact".format(e.id))

    # ---- rendering

    def payload(self) -> dict:
        return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "record_id": self.record_id.value, "role": ps.ROLE.value,
                "study": self.study, "executed_on": self.executed_on, "as_of": self.as_of, "approval": self.approval,
                "decision_sha256": self.decision_sha256, "base_commit": self.base_commit, "inventory_preregistered": False,
                "parent": self.parent, "freeze": self.freeze, "trust_anchor": self.trust_anchor,
                "implementations": self.implementations, "reconciliation": self.reconciliation,
                "deviations": [d.as_record() for d in self.deviations], "deleted": [x.as_record() for x in self.deleted],
                "report": self.report, "objects": [o.as_record() for o in self.objects],
                "claims": [c.as_record() for c in self.claims], "ratios": [r.as_record() for r in self.ratios],
                "closures": [c.as_record() for c in self.closures], "chronology": [e.as_record() for e in self.chronology]}

    def render(self) -> bytes:
        return (json.dumps(self.payload(), indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")

    @classmethod
    def parse(cls, raw: bytes) -> "CensusStudyRecord":
        doc = ps._strict_load(raw, "manifest")
        ps._keys(doc, _TOP, (), "manifest")
        _require(doc["schema"] == SCHEMA, "schema is {!r}".format(doc["schema"]))
        _require(type(doc["schema_version"]) is int and doc["schema_version"] == SCHEMA_VERSION, "schema_version")
        _require(doc["role"] == ps.ROLE.value, "role")
        _require(doc["inventory_preregistered"] is False, "inventory_preregistered: the inventory is post-study and says so")
        for k in ("deviations", "deleted", "objects", "claims", "ratios", "closures", "chronology"):
            _require(type(doc[k]) is list, "{}: must be a list".format(k))
        record = cls(RecordId(doc["record_id"]), doc["study"], doc["executed_on"], doc["as_of"], doc["approval"],
                     doc["decision_sha256"], doc["base_commit"], doc["parent"], doc["freeze"], doc["trust_anchor"],
                     doc["implementations"], doc["reconciliation"],
                     tuple(Deviation.from_record(d) for d in doc["deviations"]),
                     tuple(DeletedObject.from_record(x) for x in doc["deleted"]), doc["report"],
                     tuple(CensusObject.from_record(o) for o in doc["objects"]),
                     tuple(CensusClaim.from_record(c) for c in doc["claims"]),
                     tuple(ps.Ratio.from_record(r) for r in doc["ratios"]),
                     tuple(ps.Closure.from_record(c) for c in doc["closures"]),
                     tuple(ps.ChronologyEvent.from_record(e) for e in doc["chronology"]))
        _require(record.render() == raw, "manifest: not in its deterministic rendering (round-trip differs)")
        return record

    # ---- lookups

    def published_paths(self) -> dict:
        return {p: o for o in self.objects for p in o.paths}

    def _parent(self, repository_root) -> "ps.PreregisteredStudyRecord":
        path = Path(repository_root).joinpath(*(ps.family_root() / self.parent["record"] / "manifest.json").parts)
        _require(path.is_file(), "parent: {} has no manifest in this repository".format(self.parent["record"]))
        parent = parse_study_record(path.read_bytes())
        _require(type(parent) is ps.PreregisteredStudyRecord, "parent: not an F0/F1 study record")
        return parent

    # ---- verification, stage by stage

    def read_preserved(self, repository_root) -> dict:
        """STAGE 1 -- the exact inventory of artifacts/ and the exact bytes (the shared stage of every profile)."""
        return ps.read_published(repository_root, self.root / "artifacts", self.published_paths())

    def verify_inventory(self, preserved: dict, repository_root) -> dict:
        """STAGE 2 -- every digest C0 names has exactly one inventory entry with that pointer; C0's parent pointers are the parent
        record's; every family-routed object is the parent's entry (digest, size, disclosure); every package member is published.
        Returns the C0 document."""
        c0 = ps._load_freeze(preserved[self.freeze["manifest"]], FREEZE)
        named = ps.freeze_digest_pointers(c0, FREEZE)
        declared = {p: o.sha256 for o in self.objects for p in o.named_by}
        _require(set(named) == set(declared), "inventory: named by C0 but not inventoried {}; inventoried but not named {}".format(
            sorted(set(named) - set(declared))[:5], sorted(set(declared) - set(named))[:5]))
        wrong = sorted(p for p in named if named[p] != declared[p])
        _require(not wrong, "inventory: pointers whose digest differs from C0: {}".format(wrong[:5]))
        _require(c0.get("freeze") == FREEZE and c0.get("study") == self.study, "C0: not this study's freeze")
        cp = c0.get("parent")
        _require(type(cp) is dict and cp.get("record") == self.parent["record"]
                 and cp.get("f1_manifest_sha256") == self.parent["f1_manifest_sha256"], "C0 does not commit this record's parent")
        parent = self._parent(repository_root)
        f1 = parent.object_at(parent.freezes["F1"]["manifest"])
        _require(f1.sha256 == self.parent["f1_manifest_sha256"], "parent: its F1 is not the F1 C0 commits")
        parent_objects = {o.sha256: o for o in parent.objects}
        for o in self.objects:
            if o.route == "family":
                p = parent_objects.get(o.sha256)
                _require(p is not None, "object {}: routed to the parent, which does not inventory it".format(o.sha256[:12]))
                _require(p.size == o.size and p.disclosure is o.disclosure,
                         "object {}: size or disclosure differs from the parent's entry".format(o.sha256[:12]))
        members = c0.get("package", {}).get("members")
        _require(type(members) is dict and members, "C0: no package members")
        by_sha = {o.sha256: o for o in self.objects}
        for name, digest in members.items():
            _require(digest in by_sha and by_sha[digest].published, "C0 package member {} is not published".format(name))
        return c0

    def verify_chronology(self, preserved: dict, c0: dict) -> dict:
        """STAGE 3 -- the C0 token verifies offline against its nonce-bearing request, the exact C0 bytes and the published root;
        the token carries exactly the published root; implementation A began after the token (a self-reported start); and the
        digest-citation lattice holds. Returns the token facts."""
        root_der = preserved[self.trust_anchor["root_der"]]
        _require(pem_to_der(preserved[self.trust_anchor["root_pem"]]) == root_der, "trust anchor: the PEM is not the DER")
        facts = verify_reply(preserved[self.freeze["tsr"]], request=preserved[self.freeze["tsq"]],
                             data=preserved[self.freeze["manifest"]], trusted_root_der=root_der)
        _require(facts.other_certificates_sha256 == (self.trust_anchor["fingerprint_sha256"],),
                 "C0: the token's other certificate is not exactly the published root")
        started = _first_utc(preserved, self.implementations["A"]["logs"], "implementation A")
        _require(facts.gen_time < started, "implementation A started at {} -- not after the C0 token ({})".format(started, facts.gen_time))
        _require(started.strftime("%Y-%m-%d") == self.executed_on, "executed_on {} is not the day A started".format(self.executed_on))
        for e in self.chronology:
            if not e.artifact:
                continue
            raw = preserved[e.artifact]
            for d in e.cites:
                _require(d.encode("ascii") in raw, "event {}: {} does not cite {}".format(e.id, e.artifact, d[:12]))
            for d in e.must_not_cite:
                _require(d.encode("ascii") not in raw, "event {}: {} cites {} after all".format(e.id, e.artifact, d[:12]))
        return facts

    def verify_execution(self, preserved: dict, c0: dict, repository_root) -> dict:
        """STAGE 4 -- the two implementations and the one reconciliation, against C0 and against each other; every deviation's
        measured line difference, equivalence witness and disclosure. Returns the records digest and the result document."""
        members = c0["package"]["members"]
        digest = lambda path: hashlib.sha256(preserved[path]).hexdigest()  # noqa: E731
        frozen_programs = set(members.values())
        records = set()
        for name in IMPLEMENTATIONS:
            part = self.implementations[name]
            _require(digest(part["program"]) in frozen_programs, "implementation {}: its program is not a C0 package member".format(name))
            receipt = ps._load_freeze(preserved[part["receipt"]], "receipt " + name)
            _require(type(receipt) is dict and receipt.get("schema") == RECEIPT_SCHEMAS[name], "receipt {}: schema".format(name))
            _require(receipt.get("script_sha256") == digest(part["program"]),
                     "receipt {}: the program that ran is not the program this record names".format(name))
            _require(receipt.get("am_columns_8_10_decoded") is False, "receipt {}: a score column was decoded".format(name))
            records.add(receipt.get("records_sha256"))
            for log in part["logs"]:
                if log.endswith("_stdout.txt"):
                    _require(preserved[log].startswith(preserved[part["receipt"]]) and preserved[log].endswith(b"exit 0\n"),
                             "implementation {}: {} is not its receipt followed by exit 0".format(name, log))
        _require(len(records) == 1, "implementations: A and B name different records")
        records_sha = records.pop()
        _sha(records_sha, "records digest")
        holder = [o for o in self.objects if o.sha256 == records_sha]
        _require(len(holder) == 1 and holder[0].role == "row_stream" and holder[0].route == "custody",
                 "the records {} are not inventoried as a custody row stream".format(records_sha[:12]))
        rec = self.reconciliation
        _require(digest(rec["frozen_program"]) == members.get("reconcile.py"),
                 "reconciliation: the frozen program is not C0's reconcile.py")
        result = ps._load_freeze(preserved[rec["result"]], "result")
        _require(type(result) is dict and result.get("schema") == RESULT_SCHEMA and result.get("status") == "closed",
                 "result: not a closed census result")
        _require(result.get("controls_pass") is True, "result: the controls did not pass")
        r = result.get("reconciliation", {})
        _require(r.get("primary_reconciled") is True and r.get("records_differing") == 0 and r.get("differences") == [],
                 "result: the implementations differ")
        _require(result.get("inputs") == {"records_A_sha256": records_sha, "records_B_sha256": records_sha},
                 "result: it does not reconcile the records the receipts name")
        _require(result.get("population", {}).get("entrants") == c0.get("populations", {}).get("POP")
                 and result.get("controls", {}).get("PC_units") == c0.get("populations", {}).get("PC")
                 and result.get("controls", {}).get("NC_units") == c0.get("populations", {}).get("NC"),
                 "result: a population differs from the frozen one (C0 stop rule)")
        report = Path(repository_root).joinpath(*PurePosixPath(self.report).parts).read_text(encoding="utf-8")
        # The reconciliation log names no program, so the program that produced the result is bound by the merged report, written
        # when the result was: it must quote that program's FULL digest. (The report quotes the frozen program by an 8-character
        # prefix only, so pointing `program_used` at the frozen program -- and dropping the deviation -- is refused here.)
        _require(digest(rec["program_used"]) in report,
                 "the merged report does not quote the full digest of {}, the program that produced the result".format(rec["program_used"]))
        for d in self.deviations:
            frozen, used = preserved[d.frozen_program].decode("utf-8"), preserved[d.program_used].decode("utf-8")
            added, removed = _line_difference(frozen, used)
            _require((added, removed) == (d.added_lines, d.removed_lines),
                     "deviation {}: the programs differ by +{} -{} lines, not the declared +{} -{}".format(
                         d.id, added, removed, d.added_lines, d.removed_lines))
            witness = preserved[d.equivalence]
            # The historical witness (2026-11-30) names the two programs by their 8-character prefixes in its header; a full digest
            # is accepted too. Its equivalence claims themselves are re-tested live: the frozen census tests run under both programs.
            for p in (d.frozen_program, d.program_used):
                _require(digest(p).encode("ascii") in witness or digest(p)[:8].encode("ascii") in witness,
                         "deviation {}: the equivalence witness does not cite {}".format(d.id, p))
            _require(digest(d.program_used) in report, "deviation {}: the report does not cite the program used".format(d.id))
            for phrase in d.report_phrases:
                _require(phrase in report, "deviation {}: the report lacks {!r}".format(d.id, phrase))
        return {"records_sha256": records_sha, "result": result}

    def verify_claims(self, preserved: dict, c0: dict, repository_root) -> dict:
        """STAGE 5 -- every claim's value read again from its source. Returns claim id -> value."""
        root = Path(repository_root)
        parent_values = None
        out = {}
        for c in self.claims:
            if c.source == "report":
                text = root.joinpath(*PurePosixPath(c.location).parts).read_text(encoding="utf-8")
                _require(c.phrase in text, "claim {}: the phrase is not in {}".format(c.id, c.location))
                out[c.id] = c.value
                continue
            if c.source == "parent_claim":
                if parent_values is None:
                    parent = self._parent(root)
                    pres = parent.read_preserved(root)
                    parent_values = parent.verify_claims(pres, parent.verify_inventory(pres), root)
                    parent_claims = {x.id: x for x in parent.claims}
                _require(c.pointers[0] in parent_values, "claim {}: the parent has no claim {!r}".format(c.id, c.pointers[0]))
                pc = parent_claims[c.pointers[0]]
                _require((pc.unit, pc.population) == (c.unit, c.population),
                         "claim {}: unit or population differs from the parent's claim {}".format(c.id, pc.id))
                _require(parent_values[c.pointers[0]] == c.value,
                         "claim {}: the parent gives {:,}, the record {:,}".format(c.id, parent_values[c.pointers[0]], c.value))
                out[c.id] = c.value
                continue
            doc = c0 if c.source == "freeze" else ps._load_freeze(preserved[c.location], c.location)
            total = 0
            for p in c.pointers:
                v = ps._resolve(doc, p, "claim {}".format(c.id))
                _require(type(v) is int, "claim {}: {} is not an integer".format(c.id, p))
                total += v
            _require(total == c.value, "claim {}: the source gives {:,}, the record {:,}".format(c.id, total, c.value))
            out[c.id] = total
        return out

    def verify(self, repository_root) -> dict:
        """All five stages, in order. Returns a summary for the caller to report."""
        preserved = self.read_preserved(repository_root)
        c0 = self.verify_inventory(preserved, repository_root)
        facts = self.verify_chronology(preserved, c0)
        execution = self.verify_execution(preserved, c0, repository_root)
        values = self.verify_claims(preserved, c0, repository_root)
        return {"published_files": len(preserved), "objects": len(self.objects),
                "withheld": sum(1 for o in self.objects if o.route in ("custody", "upstream")),
                "family": sum(1 for o in self.objects if o.route == "family"), "deleted": len(self.deleted),
                "deviations": [d.id for d in self.deviations], "records_sha256": execution["records_sha256"],
                "gen_time": facts.gen_time.isoformat(), "claims": len(values)}


def _first_utc(preserved: dict, logs, what):
    """The first line of the `_started.txt` log among `logs`, as an aware instant."""
    starts = [p for p in logs if p.endswith("_started.txt")]
    _require(len(starts) == 1, "{}: exactly one _started.txt log".format(what))
    first = preserved[starts[0]].decode("ascii").splitlines()[0]
    _require(ps._UTC.fullmatch(first) is not None, "{}: {!r} is not a UTC instant".format(what, first))
    return ps._instant(first)


def _line_difference(frozen: str, used: str) -> tuple:
    """(added, removed) lines between two programs, from a line diff (not a byte count)."""
    added = removed = 0
    for line in difflib.ndiff(frozen.splitlines(), used.splitlines()):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def parse_study_record(raw: bytes):
    """Dispatch by the manifest's declared `schema`: the F0/F1 profile, the census profile or the transfer profile, and nothing
    else. The profile is chosen by what the record SAYS it is, and each profile then demands all of its own parts; nothing is
    inferred from which parts happen to be present."""
    doc = ps._strict_load(raw, "manifest")
    _require(type(doc) is dict, "manifest: must be an object")
    schema = doc.get("schema")
    if schema == ps.SCHEMA:
        return ps.PreregisteredStudyRecord.parse(raw)
    if schema == SCHEMA:
        return CensusStudyRecord.parse(raw)
    # The transfer profile resolves its family routes through this function, so it is imported here, not at module level.
    from . import preregistered_transfer as pt
    if schema == pt.SCHEMA:
        return pt.TransferStudyRecord.parse(raw)
    raise ps.PreregisteredStudyError("manifest: unknown schema {!r}".format(schema))


def census_claims_table_markdown(record: CensusStudyRecord) -> str:
    """The reader guide's claims table, rendered from the record so that no displayed number is a second hand-edited copy."""
    claims = {c.id: c for c in record.claims}
    artifacts = record.root / "artifacts"

    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    lines = ["| Claim | Count | Unit | Population | Evidence |", "|---|---:|---|---|---|"]
    for c in record.claims:
        if c.source == "freeze":
            where = "C0 `{}`".format(" + ".join(c.pointers))
        elif c.source in ("result", "receipt"):
            where = "`{}` `{}`".format(PurePosixPath(c.location).relative_to(artifacts).as_posix(), " + ".join(c.pointers))
        elif c.source == "parent_claim":
            where = "parent record claim `{}`".format(c.pointers[0])
        else:
            where = "merged report: \"{}\"".format(c.phrase)
        lines.append("| {} | {:,} | {} | {} | {} |".format(cell(c.statement), c.value, cell(c.unit), cell(c.population), cell(where)))
    lines += ["", "| Ratio ({} retrospective) | Numerator / denominator | Value |".format(record.as_of[:10]), "|---|---|---:|"]
    for r in record.ratios:
        lines.append("| {} | {:,} {} / {:,} {} | {} |".format(cell(r.statement), claims[r.numerator].value, r.numerator,
                                                             claims[r.denominator].value, r.denominator, r.display))
    return "\n".join(lines) + "\n"
