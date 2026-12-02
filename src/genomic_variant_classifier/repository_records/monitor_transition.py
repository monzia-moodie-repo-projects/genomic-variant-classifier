"""The source-monitor TRANSITION record: the replay evidence of one material change in a monitoring conclusion.

Owner decision 2026-12-02 (issue #27 kept as the decision register). The verifier's workflow keeps its verdict, receipt and
delivery outcome for 90 days and the source report for 30; the comment on #27 keeps only the normalized decision. For a
MATERIAL transition -- a monitoring baseline changes, a finding clears through a policy amendment, an admitted source becomes
unresolved, a study cites a monitoring result -- this record preserves the permitted bytes once, by digest, so the transition
can be replayed after the transient artifacts expire. Routine weekly decisions use ordinary retention and get no record.

A VERIFICATION_RESULT placed by role (records/verification/source-monitor-transitions/<REC id>/), composed from RecordIdentity
and RecordDisposition exactly as the C2 qualification record is. It is NEVER a delivery authority: it preserves what a
decision was and why; it publishes nothing.

THREE LEVELS OF ASSURANCE, stated explicitly and separately (owner decision 2026-12-02):
    publication           the authenticated receipt renders to the acknowledged public comment
    observation           the captured source listing replays under the interpretation policy that governed it
    scientific_exposure   the product actually consumed, the connector policy and the cohort identities
Each is "established" or "not_established", with its basis. A clean release-monitor decision cannot establish what a
production consumer ingested, so scientific exposure is normally NOT established by this record.

ATTRIBUTION -- why a finding appeared or disappeared -- names a mechanism from a closed vocabulary and the record files that
support it. "The same capture replayed under the predecessor and the successor policy" attributes a change to policy; a
fresh observation establishes the resulting operational state. The two answer different questions.

CHECKSUMS SUPPLY ONLY "these bytes have not changed" (verify(), stage 1). That the bytes support the stated levels and
attributions is the semantic replay in the tests (stage 2), using the production code.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .classification import (
    DisclosureClass,
    PreservationDisposition,
    ProvenanceRelation,
    RecordDisposition,
    RetentionClass,
)
from .identity import ArtifactInstance, RecordId, RecordIdentity
from .roles import ArtifactRole, RecordsOntologyError, canonical_root

SCHEMA = "gvc.source-monitor-transition"
SCHEMA_VERSION = 1
ROLE = ArtifactRole.VERIFICATION_RESULT
SUBDIRECTORY = "source-monitor-transitions"

#: The owner's four material transitions (decision 2026-12-02, refinement 2).
TRANSITION_KINDS = frozenset({"baseline_changed", "finding_cleared_by_policy", "source_unresolved", "study_citation"})
#: The three levels, in this order, each stated exactly once.
LEVELS = ("publication", "observation", "scientific_exposure")
STATUSES = frozenset({"established", "not_established"})
#: Why a finding appeared or disappeared (owner decision 2026-12-02, refinement 3).
MECHANISMS = frozenset({"policy_change", "data_change", "capture_failure", "consumer_change"})
FINDING_KINDS = frozenset({"newer", "unsupported"})
#: The verifier's classifications (c2_protocol.event_kind).
EVENT_KINDS = frozenset({"current_clean", "historical_clean", "review_required", "verification_failed",
                         "verification_failed_with_review", "verification_unavailable"})

_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_AS_OF = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_LABEL = re.compile(r"[a-z][a-z0-9_]*")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class TransitionRecordError(RecordsOntologyError):
    """The transition record does not satisfy its own contract."""


def _require(condition, message):
    if not condition:
        raise TransitionRecordError(message)


def _text(value, what):
    _require(type(value) is str and value.strip() != "" and value == value.strip(), "{}: non-empty trimmed text".format(what))
    return value


def _positive(value, what):
    _require(type(value) is int and value > 0, "{}: a positive integer (not {!r})".format(what, value))
    return value


def _keys(doc, required, what, optional=()):
    _require(type(doc) is dict, "{}: must be an object".format(what))
    missing, unknown = sorted(set(required) - set(doc)), sorted(set(doc) - set(required) - set(optional))
    _require(not missing, "{}: missing {}".format(what, missing))
    _require(not unknown, "{}: undeclared key(s) {}".format(what, unknown))


def strict_load(raw: bytes):
    """Duplicate keys, floats, NaN/Infinity and a byte-order mark are REFUSED -- an auditable manifest has one meaning."""
    _require(type(raw) is bytes and raw != b"", "manifest: empty or not bytes")
    _require(not raw.startswith(b"\xef\xbb\xbf"), "manifest: byte-order mark")

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "manifest: duplicate key {!r}".format(key))
            result[key] = value
        return result

    def refuse(token):
        raise TransitionRecordError("manifest: non-integer number {!r}".format(token))

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=refuse, parse_constant=refuse)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TransitionRecordError("manifest: invalid JSON: {}".format(exc)) from None


@dataclass(frozen=True)
class EvidenceFile:
    """One preserved byte sequence with a LABEL the semantic replay uses to find it, placed by role, judged on four axes."""

    identity: RecordIdentity
    label: str
    disposition: RecordDisposition

    def __post_init__(self) -> None:
        _require(type(self.label) is str and _LABEL.fullmatch(self.label), "file: label")
        _require(self.disposition.role is self.identity.role is ROLE, "file: role must be {}".format(ROLE.value))
        _require(type(self.identity.instance.size_bytes) is int, "file: size_bytes must be an int")
        _require(self.disposition.is_publicly_preservable or self.disposition.disclosure is DisclosureClass.PUBLIC_DERIVATIVE,
                 "file {}: only publicly preservable bytes enter this public record".format(self.label))

    def as_record(self) -> dict:
        d = self.disposition
        record = {"canonical_path": self.identity.instance.canonical_path, "content_sha256": self.identity.instance.content_sha256,
                  "size_bytes": self.identity.instance.size_bytes, "label": self.label, "disclosure": d.disclosure.value,
                  "preservation": d.preservation.value, "provenance": sorted(p.value for p in d.provenance),
                  "retention": d.retention.value}
        if d.defect_note.strip():
            record["defect_note"] = d.defect_note
        return record


@dataclass(frozen=True)
class Reference:
    """Bytes that were read but are deliberately NOT preserved (for example a record carrying a personal address): the digest
    and size let a holder of the original prove it is the one that was read; the reason says why it is not here."""

    name: str
    content_sha256: str
    size_bytes: int
    reason: str

    def __post_init__(self) -> None:
        _require(type(self.name) is str and _NAME.fullmatch(self.name), "reference: name")
        _require(type(self.content_sha256) is str and _SHA256.fullmatch(self.content_sha256), "reference: content_sha256")
        _positive(self.size_bytes, "reference: size_bytes")
        _text(self.reason, "reference: reason")

    def as_record(self) -> dict:
        return {"name": self.name, "content_sha256": self.content_sha256, "size_bytes": self.size_bytes, "reason": self.reason}


@dataclass(frozen=True)
class Level:
    level: str
    status: str
    basis: str

    def __post_init__(self) -> None:
        _require(self.level in LEVELS, "level: {!r} is not one of {}".format(self.level, LEVELS))
        _require(self.status in STATUSES, "level {}: status {!r}".format(self.level, self.status))
        _text(self.basis, "level {}: basis".format(self.level))

    def as_record(self) -> dict:
        return {"level": self.level, "status": self.status, "basis": self.basis}


@dataclass(frozen=True)
class Attribution:
    """Why one finding changed: the finding, the mechanism, the basis, and the record files that support it."""

    target: str
    kind: str
    raw_prefix: str
    change: str                      # "appeared" | "disappeared"
    mechanism: str
    basis: str
    evidence: tuple

    def __post_init__(self) -> None:
        _text(self.target, "attribution: target")
        _require(self.kind in FINDING_KINDS, "attribution: kind {!r}".format(self.kind))
        _text(self.raw_prefix, "attribution: raw_prefix")
        _require(self.change in ("appeared", "disappeared"), "attribution: change {!r}".format(self.change))
        _require(self.mechanism in MECHANISMS, "attribution: mechanism {!r} is not one of {}".format(self.mechanism, sorted(MECHANISMS)))
        _text(self.basis, "attribution: basis")
        _require(type(self.evidence) is tuple and self.evidence and all(type(p) is str for p in self.evidence), "attribution: evidence")
        _require(len(set(self.evidence)) == len(self.evidence), "attribution: duplicate evidence")

    def as_record(self) -> dict:
        return {"target": self.target, "kind": self.kind, "raw_prefix": self.raw_prefix, "change": self.change,
                "mechanism": self.mechanism, "basis": self.basis, "evidence": sorted(self.evidence)}


_DECISION_KEYS = ("repository_id", "issue_id", "issue_number", "comment_id", "author_id", "decision_id", "delivery_id",
                  "receipt_sha256", "source_run_id", "source_attempt", "source_commit", "evaluation_run_id",
                  "evaluation_attempt", "event_kind", "checker_commit", "code_manifest_sha256", "policy_sha256")


def _check_decision(d: dict) -> dict:
    _keys(d, _DECISION_KEYS, "decision")
    for k in ("repository_id", "issue_id", "issue_number", "comment_id", "author_id", "source_run_id", "source_attempt",
              "evaluation_run_id", "evaluation_attempt"):
        _positive(d[k], "decision: " + k)
    for k in ("decision_id", "delivery_id", "receipt_sha256", "code_manifest_sha256", "policy_sha256"):
        _require(type(d[k]) is str and _SHA256.fullmatch(d[k]), "decision: {} must be a SHA-256".format(k))
    for k in ("source_commit", "checker_commit"):
        _require(type(d[k]) is str and _COMMIT.fullmatch(d[k]), "decision: {} must be a 40-character commit".format(k))
    _require(d["event_kind"] in EVENT_KINDS, "decision: event_kind {!r}".format(d["event_kind"]))
    return d


@dataclass(frozen=True)
class TransitionRecord:
    """The index. Construction IS validation."""

    record_id: RecordId
    as_of: str
    disclosure_basis: str
    transition_kind: str
    statement: str
    decision: dict
    levels: tuple
    attributions: tuple
    files: tuple
    references: tuple

    @property
    def root(self) -> PurePosixPath:
        return canonical_root(ROLE) / SUBDIRECTORY / self.record_id.value

    def __post_init__(self) -> None:
        _require(type(self.record_id) is RecordId, "record_id: a RecordId")
        _require(type(self.as_of) is str and _AS_OF.fullmatch(self.as_of), "as_of: YYYY-MM-DDTHH:MM:SSZ")
        _text(self.disclosure_basis, "disclosure_basis")
        _require(self.transition_kind in TRANSITION_KINDS, "transition: kind {!r} is not one of {}".format(
            self.transition_kind, sorted(TRANSITION_KINDS)))
        _text(self.statement, "transition: statement")
        _require(type(self.decision) is dict, "decision: an object")
        _check_decision(self.decision)
        for what, items, kind in (("levels", self.levels, Level), ("attributions", self.attributions, Attribution),
                                  ("files", self.files, EvidenceFile), ("references", self.references, Reference)):
            _require(type(items) is tuple and all(type(x) is kind for x in items), "{}: a tuple of {}".format(what, kind.__name__))
        _require(tuple(x.level for x in self.levels) == LEVELS, "levels: exactly {} in this order".format(LEVELS))
        _require(self.files, "files: non-empty")
        artifacts = self.root / "artifacts"
        paths = [f.identity.instance.canonical_path for f in self.files]
        _require(len(set(paths)) == len(paths), "files: two entries claim the same path")
        labels = [f.label for f in self.files]
        _require(len(set(labels)) == len(labels), "files: duplicate label")
        digests = [f.identity.instance.content_sha256 for f in self.files]
        _require(len(set(digests)) == len(digests), "files: the same bytes stored twice (store each byte sequence ONCE)")
        for f in self.files:
            _require(PurePosixPath(f.identity.instance.canonical_path).parent == artifacts,
                     "{}: must lie directly in {}".format(f.identity.instance.canonical_path, artifacts))
            _require(f.identity.record_id == self.record_id, "{}: belongs to another record".format(f.label))
        for a in self.attributions:
            for p in a.evidence:
                _require(p in paths, "attribution {} {}: evidence {} is not a file of this record".format(a.kind, a.raw_prefix, p))
        names = [r.name for r in self.references]
        _require(len(set(names)) == len(names), "references: duplicate name")
        _require(not (set(r.content_sha256 for r in self.references) & set(digests)), "references: a reference is also preserved")

    def file(self, label: str) -> EvidenceFile:
        found = [f for f in self.files if f.label == label]
        _require(len(found) == 1, "no file labelled {!r}".format(label))
        return found[0]

    def payload(self) -> dict:
        return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "record_id": self.record_id.value, "role": ROLE.value,
                "as_of": self.as_of, "disclosure_basis": self.disclosure_basis,
                "transition": {"kind": self.transition_kind, "statement": self.statement},
                "decision": dict(self.decision), "levels": [x.as_record() for x in self.levels],
                "attributions": sorted((a.as_record() for a in self.attributions),
                                       key=lambda r: (r["target"], r["kind"], r["raw_prefix"], r["change"])),
                "files": sorted((f.as_record() for f in self.files), key=lambda r: r["canonical_path"]),
                "references": sorted((r.as_record() for r in self.references), key=lambda r: r["name"])}

    def render(self) -> bytes:
        """Deterministic and diffable. AUTHORED, so it ends with a newline."""
        return (json.dumps(self.payload(), indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")

    @classmethod
    def parse(cls, raw: bytes) -> "TransitionRecord":
        doc = strict_load(raw)
        _keys(doc, ("schema", "schema_version", "record_id", "role", "as_of", "disclosure_basis", "transition", "decision",
                    "levels", "attributions", "files", "references"), "manifest")
        _require(doc["schema"] == SCHEMA, "schema is {!r}".format(doc["schema"]))
        _require(type(doc["schema_version"]) is int and doc["schema_version"] == SCHEMA_VERSION, "schema_version")
        _require(doc["role"] == ROLE.value, "role")
        for key in ("levels", "attributions", "files", "references"):
            _require(type(doc[key]) is list, "{}: must be a list".format(key))
        _keys(doc["transition"], ("kind", "statement"), "transition")
        record_id = RecordId(doc["record_id"])
        levels = []
        for x in doc["levels"]:
            _keys(x, ("level", "status", "basis"), "level")
            levels.append(Level(x["level"], x["status"], x["basis"]))
        attributions = []
        for a in doc["attributions"]:
            _keys(a, ("target", "kind", "raw_prefix", "change", "mechanism", "basis", "evidence"), "attribution")
            _require(type(a["evidence"]) is list, "attribution: evidence must be a list")
            attributions.append(Attribution(a["target"], a["kind"], a["raw_prefix"], a["change"], a["mechanism"], a["basis"],
                                            tuple(a["evidence"])))
        files = []
        for f in doc["files"]:
            _keys(f, ("canonical_path", "content_sha256", "size_bytes", "label", "disclosure", "preservation", "provenance",
                      "retention"), "file", optional=("defect_note",))
            _require(type(f["provenance"]) is list, "file: provenance must be a list")
            try:
                disposition = RecordDisposition(
                    role=ROLE, disclosure=DisclosureClass(f["disclosure"]), preservation=PreservationDisposition(f["preservation"]),
                    provenance=tuple(ProvenanceRelation(p) for p in f["provenance"]), retention=RetentionClass(f["retention"]),
                    defect_note=f.get("defect_note", ""))
            except ValueError as exc:
                raise TransitionRecordError("file: unrecognised vocabulary term: {}".format(exc)) from None
            identity = RecordIdentity(record_id=record_id, instance=ArtifactInstance(
                content_sha256=f["content_sha256"], canonical_path=f["canonical_path"], size_bytes=f["size_bytes"]), role=ROLE)
            files.append(EvidenceFile(identity, f["label"], disposition))
        references = []
        for r in doc["references"]:
            _keys(r, ("name", "content_sha256", "size_bytes", "reason"), "reference")
            references.append(Reference(r["name"], r["content_sha256"], r["size_bytes"], r["reason"]))
        record = cls(record_id, doc["as_of"], doc["disclosure_basis"], doc["transition"]["kind"], doc["transition"]["statement"],
                     doc["decision"], tuple(levels), tuple(attributions), tuple(files), tuple(references))
        _require(record.render() == raw, "manifest: not in its deterministic rendering (round-trip differs)")
        return record

    def verify(self, repository_root: Path) -> int:
        """STAGE 1 -- inventory and exact-byte integrity. Returns the number of files verified."""
        artifacts = Path(repository_root).joinpath(*(self.root / "artifacts").parts)
        _require(artifacts.is_dir() and not artifacts.is_symlink(), "{}: missing".format(artifacts))
        actual = set()
        for p in artifacts.rglob("*"):
            _require(not p.is_symlink(), "{}: a symbolic link".format(p))
            _require(p.is_file(), "{}: not a regular file (the artifacts directory is flat)".format(p))
            actual.add(p.relative_to(repository_root).as_posix())
        declared = {f.identity.instance.canonical_path for f in self.files}
        _require(actual == declared, "inventory: on disk but not indexed {}; indexed but not on disk {}".format(
            sorted(actual - declared)[:5], sorted(declared - actual)[:5]))
        for f in self.files:
            p = Path(repository_root).joinpath(*PurePosixPath(f.identity.instance.canonical_path).parts)
            _require(p.stat().st_size == f.identity.instance.size_bytes, "{}: size differs".format(p.name))
            _require(hashlib.sha256(p.read_bytes()).hexdigest() == f.identity.instance.content_sha256,
                     "{}: digest differs".format(p.name))
        return len(self.files)
