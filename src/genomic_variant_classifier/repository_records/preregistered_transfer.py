"""The PREREGISTERED-TRANSFER evidence record: one study frozen in four anchored documents -- T0 (the release selection), T1 (the
protocol), E0 (the execution authorization) and R0 (the result lock) -- executed once under E0, locked by R0 and released; its own
profile beside the F0/F1 profile (preregistered_study.py) and the census profile (preregistered_census.py), dispatched by the
manifest's `schema`.

Owner ruling 2026-12-05 (09:52 Eastern), approving the byte set proposed in handoff 2026-12-05cb, question 4: "A published T1
evidence record (new). ... I agree" -- the R0 document and both anchor folders, the release receipt and interpretation header,
report.json, the reconciliation and entry-manifest results, the verification records and the independent recount, with the
5-gigabyte ledgers named by digest only. The documents and receipts without which those bytes cannot be verified from a clone (T0,
E0, the T0 and T1 anchors, the start and completion receipts) are published with them; the record says which and why.

WHAT THE TRANSFER PROFILE ADDS TO THE SHARED MACHINERY
-----------------------------------------------------
    four freezes        T0, T1, E0, R0: each a manifest, a nonce-bearing request and a reply, verified offline against the published
                        root; their genTimes strictly ordered; each later freeze commits the earlier one's digest and its reply's
    the attempt         the start receipt (named by R0) names the verified E0 document, request and reply and was written after the
                        E0 token; the completion receipt (named by R0) precedes the R0 token; the release receipt names the R0
                        document, request and reply and the count of re-verified outputs; the interpretation header names the
                        release receipt and carries E0's interpretation rule verbatim
    sealed outputs      every output R0 names is inventoried with R0's digest AND R0's byte count; a published output is published at
                        `artifacts/outputs/<the path R0 gives it>`, so the binding is mechanical, never a lookup table
    five more routes    beyond repository/upstream/custody:
                          family        inventoried, with its disposition, by one of the family's earlier records (the F0/F1 record
                                        or the census record); digest, size and disclosure must agree with that entry
                          study_freeze  published already, byte for byte, under studies/GVC-AM-NSR-TRANSFER-2612/T1/ (the T1
                                        manifest and its package); verified at those paths
                          cited         named by a freeze by digest ALONE: this record holds neither the bytes nor a recorded size
                                        (an owner decision file delivered in conversation, or an executable on the owner's
                                        computer). The size is null, never estimated; the reason says why.
    the empty file      R0 names empty captures (standard error that stayed empty). An object of size 0 is allowed for exactly the
                        SHA-256 of the empty string, and for nothing else.
    claims              sources: freeze (pointers into T0, T1, E0 or R0), sealed_output (pointers into a published output that R0
                        seals by digest), parent_claim (a claim of a family record, read again from that record). Every claim is
                        score_free: no AlphaMissense score column was decoded by any program of this study.

The inventory is POST-STUDY (`inventory_preregistered` is false): it describes the freezes; it was not frozen, and no freeze is
rebuilt or re-timestamped to carry it.

Author: Monzia Moodie
"""
from __future__ import annotations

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

__all__ = ["SCHEMA", "SCHEMA_VERSION", "FREEZES", "CLAIM_SOURCES", "EMPTY_SHA256", "STUDY_FREEZE_ROOT", "TransferObject",
           "TransferClaim", "TransferStudyRecord", "transfer_claims_table_markdown"]

SCHEMA = "gvc.preregistered-transfer-record"
SCHEMA_VERSION = 1
FREEZES = ("T0", "T1", "E0", "R0")
CLAIM_SOURCES = ("freeze", "sealed_output", "parent_claim")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
#: where the T1 freeze was published before execution (owner placement ruling b007a8f3, 2026-12-04; STUDY-FREEZE-PRESERVED-1)
STUDY_FREEZE_ROOT = PurePosixPath("studies/GVC-AM-NSR-TRANSFER-2612/T1")
_POINTER = re.compile(r"(T0|T1|E0|R0):(/[^/]+)+")
_EXTRA_ROUTES = ("family", "study_freeze", "cited")
_ATTEMPT_PARTS = ("completion_receipt", "interpretation_header", "release_receipt", "start_receipt")
_FREEZE_PARTS = ("manifest", "tsq", "tsr")
_TOP = ("schema", "schema_version", "record_id", "role", "study", "executed_on", "as_of", "approval", "base_commit",
        "inventory_preregistered", "family", "freezes", "trust_anchor", "attempt", "objects", "claims", "ratios", "closures",
        "chronology")
_require = ps._require


def _text(value, what):
    ps._text(value, what)


def _sha(value, what):
    ps._sha(value, what)


def _utc(text: str, what: str):
    _require(type(text) is str and ps._UTC.fullmatch(text) is not None, "{}: {!r} is not a UTC instant".format(what, text))
    return ps._instant(text)


# ------------------------------------------------------------------ objects

class TransferObject(ps.StudyObject):
    """An object of a transfer record: the shared contract, with the four freezes' pointer grammar and three more routes."""

    _FREEZE_ORDER = FREEZES
    _POINTER_GRAMMAR = _POINTER
    _ROUTE_VOCABULARY = ps.ROUTES + _EXTRA_ROUTES

    def _check_size(self, what: str) -> None:
        if self.route == "cited":
            _require(self.size is None, "{}: a cited object has no recorded size, so its size is null (never estimated)".format(what))
        elif self.sha256 == EMPTY_SHA256:
            _require(type(self.size) is int and self.size == 0, "{}: the empty file's size is 0".format(what))
        else:
            _require(type(self.size) is int and self.size > 0,
                     "{}: size must be a positive integer (0 belongs to the empty file alone)".format(what))

    def _check_profile_route(self, what: str) -> None:
        _require(self.git_blob_sha1 == "", "{}: a {} object carries no withheld blob id".format(what, self.route))
        if self.route == "family":
            RecordId(self.reference)
            _require(self.paths == (), "{}: a family object has no path in this record".format(what))
            _text(self.reason, "{} reason".format(what))
            _require(self.disclosure in (DisclosureClass.PUBLIC_VERBATIM, DisclosureClass.HASH_ONLY_PUBLIC),
                     "{}: disclosure".format(what))
        elif self.route == "study_freeze":
            _require(self.disclosure is DisclosureClass.PUBLIC_VERBATIM, "{}: the T1 freeze is published verbatim".format(what))
            _require(len(self.paths) == 1, "{}: one path under {}".format(what, STUDY_FREEZE_ROOT))
            _require(STUDY_FREEZE_ROOT in PurePosixPath(self.paths[0]).parents,
                     "{}: {} is not beneath {}".format(what, self.paths[0], STUDY_FREEZE_ROOT))
            _require(self.reference == "" and self.reason == "", "{}: a published object carries no reference or reason".format(what))
        else:  # cited
            _require(self.disclosure is DisclosureClass.HASH_ONLY_PUBLIC, "{}: only the digest of a cited object is public".format(what))
            _require(self.paths == () and self.reference == "", "{}: a cited object has no path and no reference".format(what))
            _text(self.reason, "{} reason".format(what))
            _require(bool(self.named_by), "{}: only an object a freeze names can be cited by digest alone".format(what))


# ------------------------------------------------------------------ claims

@dataclass(frozen=True)
class TransferClaim:
    """One count, with its unit, its named population and ONE evidence source. Score-free only."""

    id: str
    statement: str
    value: int
    unit: str
    population: str
    source: str              # freeze | sealed_output | parent_claim
    location: str            # freeze: "T0".."R0"; sealed_output: a published path; parent_claim: a family record id
    pointers: tuple          # freeze/sealed_output: JSON pointers whose integer values SUM to value; parent_claim: (claim id,)
    score_basis: str

    def __post_init__(self) -> None:
        _require(type(self.id) is str and ps._ID.fullmatch(self.id) is not None, "claim id {!r}".format(self.id))
        for k in ("statement", "unit", "population"):
            _text(getattr(self, k), "claim {} {}".format(self.id, k))
        ps._count(self.value, "claim {} value".format(self.id))
        _require(self.source in CLAIM_SOURCES, "claim {}: source {!r}".format(self.id, self.source))
        _require(self.score_basis == "score_free", "claim {}: no program of this study decoded a score column".format(self.id))
        _require(type(self.pointers) is tuple and self.pointers, "claim {}: pointers required".format(self.id))
        if self.source == "parent_claim":
            RecordId(self.location)
            _require(len(self.pointers) == 1 and type(self.pointers[0]) is str and ps._ID.fullmatch(self.pointers[0]) is not None,
                     "claim {}: a parent claim names exactly one claim id".format(self.id))
        else:
            _require(all(type(p) is str and p.startswith("/") for p in self.pointers), "claim {}: JSON pointers".format(self.id))
            if self.source == "freeze":
                _require(self.location in FREEZES, "claim {}: a freeze claim's location is one of {}".format(self.id, FREEZES))
            else:
                _require(type(self.location) is str and self.location.startswith("records/"), "claim {}: location".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "value": self.value, "unit": self.unit, "population": self.population,
                "source": self.source, "location": self.location, "pointers": list(self.pointers), "score_basis": self.score_basis}

    @classmethod
    def from_record(cls, r) -> "TransferClaim":
        ps._keys(r, ("id", "statement", "value", "unit", "population", "source", "location", "pointers", "score_basis"), (), "claim")
        _require(type(r["pointers"]) is list, "claim: pointers must be a list")
        return cls(r["id"], r["statement"], r["value"], r["unit"], r["population"], r["source"], r["location"],
                   tuple(r["pointers"]), r["score_basis"])


# ------------------------------------------------------------------ the record

@dataclass(frozen=True)
class TransferStudyRecord:
    """The index of one transfer study's published evidence. Construction IS validation."""

    record_id: RecordId
    study: str
    executed_on: str         # the date attempt A1 ran (UTC)
    as_of: str               # the instant this record was written for publication
    approval: str            # the owner's approval, quoted, with its date and time
    base_commit: str
    family: tuple            # the earlier records of the family, by record id (the F0/F1 record, the census record)
    freezes: dict            # {"T0": {"manifest", "tsq", "tsr"}, "T1": {...}, "E0": {...}, "R0": {...}}
    trust_anchor: dict       # {"root_der", "root_pem", "fingerprint_sha256"}
    attempt: dict            # {"start_receipt", "completion_receipt", "release_receipt", "interpretation_header"}
    objects: tuple
    claims: tuple
    ratios: tuple
    closures: tuple
    chronology: tuple

    @property
    def root(self) -> PurePosixPath:
        return ps.family_root() / self.record_id.value

    @property
    def outputs_root(self) -> PurePosixPath:
        return self.root / "artifacts" / "outputs"

    def __post_init__(self) -> None:
        _require(type(self.record_id) is RecordId, "record_id: a RecordId")
        _text(self.study, "study")
        _require(type(self.executed_on) is str and ps._DATE.fullmatch(self.executed_on) is not None, "executed_on: YYYY-MM-DD")
        _require(type(self.as_of) is str and ps._AS_OF.fullmatch(self.as_of) is not None, "as_of: YYYY-MM-DDTHH:MM:SSZ")
        _require(self.executed_on <= self.as_of[:10], "executed_on is after the publication instant")
        _text(self.approval, "approval")
        _require(type(self.base_commit) is str and ps._SHA1.fullmatch(self.base_commit) is not None, "base_commit: a full commit id")
        _require(type(self.family) is tuple and self.family and len(set(self.family)) == len(self.family),
                 "family: a non-empty tuple of distinct record ids")
        for r in self.family:
            _require(type(r) is str, "family: record ids")
            RecordId(r)
            _require(r != self.record_id.value, "family: a record is not its own family member")
        for kind, items in (("objects", self.objects), ("claims", self.claims), ("ratios", self.ratios),
                            ("closures", self.closures), ("chronology", self.chronology)):
            _require(type(items) is tuple, "{}: a tuple".format(kind))
        object.__setattr__(self, "objects", tuple(sorted(self.objects, key=lambda o: o.sha256)))
        _require(all(type(o) is TransferObject for o in self.objects), "objects: TransferObject only")
        _require(len({o.sha256 for o in self.objects}) == len(self.objects), "objects: a digest listed twice")
        artifacts = self.root / "artifacts"
        seen = {}
        for o in self.objects:
            for p in o.paths:
                if o.route == "repository":
                    _require(artifacts in PurePosixPath(p).parents, "object {}: {} is not beneath {}".format(o.sha256[:12], p, artifacts))
                _require(p not in seen, "path {} is claimed by two objects".format(p))
                seen[p] = o
            if o.route == "family":
                _require(o.reference in self.family, "object {}: {} is not a family record of this record".format(
                    o.sha256[:12], o.reference))
        lowered = {}
        for p in seen:
            _require(p.lower() not in lowered, "paths {} and {} differ only in case".format(p, lowered.get(p.lower())))
            lowered[p.lower()] = p
        # the four freezes and the trust anchor are published (T1 at its study_freeze path, the others here)
        _require(type(self.freezes) is dict and sorted(self.freezes) == sorted(FREEZES), "freezes: exactly {}".format(FREEZES))
        for name in FREEZES:
            parts = self.freezes[name]
            _require(type(parts) is dict and sorted(parts) == sorted(_FREEZE_PARTS), "freezes {}: {}".format(name, _FREEZE_PARTS))
            for part in _FREEZE_PARTS:
                _require(parts[part] in seen, "freezes {} {}: {!r} is not a published path".format(name, part, parts[part]))
                if not (name == "T1" and part == "manifest"):
                    _require(seen[parts[part]].route == "repository", "freezes {} {}: published in this record".format(name, part))
        _require(seen[self.freezes["T1"]["manifest"]].route == "study_freeze",
                 "freezes T1 manifest: the T1 freeze is the one published before execution, under {}".format(STUDY_FREEZE_ROOT))
        _require(type(self.trust_anchor) is dict and sorted(self.trust_anchor) == ["fingerprint_sha256", "root_der", "root_pem"],
                 "trust_anchor: root_der, root_pem, fingerprint_sha256")
        for part in ("root_der", "root_pem"):
            _require(self.trust_anchor[part] in seen, "trust_anchor {}: not a published path".format(part))
        _sha(self.trust_anchor["fingerprint_sha256"], "trust_anchor fingerprint")
        _require(seen[self.trust_anchor["root_der"]].sha256 == self.trust_anchor["fingerprint_sha256"],
                 "trust_anchor: the fingerprint is not the SHA-256 of the published DER")
        # the attempt's four receipts: REQUIRED, each published here
        _require(type(self.attempt) is dict and sorted(self.attempt) == sorted(_ATTEMPT_PARTS), "attempt: {}".format(_ATTEMPT_PARTS))
        for part in _ATTEMPT_PARTS:
            p = self.attempt[part]
            _require(p in seen and seen[p].route == "repository", "attempt {}: {!r} is not a path published here".format(part, p))
        # a published output is published where R0 says it was written
        for o in self.objects:
            for p in o.paths:
                if self.outputs_root in PurePosixPath(p).parents:
                    _require(any(x.startswith("R0:/outputs/") for x in o.named_by),
                             "object {}: {} is under outputs/ but R0 names it as no output".format(o.sha256[:12], p))
        # claims, ratios, closures
        _require(all(type(c) is TransferClaim for c in self.claims) and len({c.id for c in self.claims}) == len(self.claims),
                 "claims: ids")
        _require(all(type(r) is ps.Ratio for r in self.ratios) and len({r.id for r in self.ratios}) == len(self.ratios), "ratios: ids")
        _require(all(type(c) is ps.Closure for c in self.closures) and len({c.id for c in self.closures}) == len(self.closures),
                 "closures: ids")
        for c in self.claims:
            if c.source == "sealed_output":
                _require(c.location in seen and self.outputs_root in PurePosixPath(c.location).parents,
                         "claim {}: {} is not a published output".format(c.id, c.location))
            elif c.source == "parent_claim":
                _require(c.location in self.family, "claim {}: {} is not a family record".format(c.id, c.location))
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
                "base_commit": self.base_commit, "inventory_preregistered": False, "family": list(self.family),
                "freezes": self.freezes, "trust_anchor": self.trust_anchor, "attempt": self.attempt,
                "objects": [o.as_record() for o in self.objects], "claims": [c.as_record() for c in self.claims],
                "ratios": [r.as_record() for r in self.ratios], "closures": [c.as_record() for c in self.closures],
                "chronology": [e.as_record() for e in self.chronology]}

    def render(self) -> bytes:
        return (json.dumps(self.payload(), indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")

    @classmethod
    def parse(cls, raw: bytes) -> "TransferStudyRecord":
        doc = ps._strict_load(raw, "manifest")
        ps._keys(doc, _TOP, (), "manifest")
        _require(doc["schema"] == SCHEMA, "schema is {!r}".format(doc["schema"]))
        _require(type(doc["schema_version"]) is int and doc["schema_version"] == SCHEMA_VERSION, "schema_version")
        _require(doc["role"] == ps.ROLE.value, "role")
        _require(doc["inventory_preregistered"] is False, "inventory_preregistered: the inventory is post-study and says so")
        for k in ("family", "objects", "claims", "ratios", "closures", "chronology"):
            _require(type(doc[k]) is list, "{}: must be a list".format(k))
        record = cls(RecordId(doc["record_id"]), doc["study"], doc["executed_on"], doc["as_of"], doc["approval"],
                     doc["base_commit"], tuple(doc["family"]), doc["freezes"], doc["trust_anchor"], doc["attempt"],
                     tuple(TransferObject.from_record(o) for o in doc["objects"]),
                     tuple(TransferClaim.from_record(c) for c in doc["claims"]),
                     tuple(ps.Ratio.from_record(r) for r in doc["ratios"]),
                     tuple(ps.Closure.from_record(c) for c in doc["closures"]),
                     tuple(ps.ChronologyEvent.from_record(e) for e in doc["chronology"]))
        _require(record.render() == raw, "manifest: not in its deterministic rendering (round-trip differs)")
        return record

    # ---- lookups

    def published_paths(self) -> dict:
        """repository path -> object, for the objects published in this record's artifacts/ (not the study_freeze paths)."""
        return {p: o for o in self.objects if o.route == "repository" for p in o.paths}

    def study_freeze_paths(self) -> dict:
        return {p: o for o in self.objects if o.route == "study_freeze" for p in o.paths}

    def _family_record(self, repository_root, record_id: str):
        from .preregistered_census import parse_study_record
        path = Path(repository_root).joinpath(*(ps.family_root() / record_id / "manifest.json").parts)
        _require(path.is_file(), "family: {} has no manifest in this repository".format(record_id))
        return parse_study_record(path.read_bytes())

    # ---- verification, stage by stage (each raises on the first failure, with a message naming it)

    def read_preserved(self, repository_root) -> dict:
        """STAGE 1 -- the exact inventory of artifacts/ and the exact bytes; and the exact bytes of every study_freeze path, plus
        the exact membership of the T1 package folder. Returns path -> bytes for both."""
        out = ps.read_published(repository_root, self.root / "artifacts", self.published_paths())
        root = Path(repository_root)
        for path, o in sorted(self.study_freeze_paths().items()):
            p = root.joinpath(*PurePosixPath(path).parts)
            _require(p.is_file() and not p.is_symlink(), "{}: missing (the T1 freeze must be in this checkout)".format(path))
            raw = p.read_bytes()
            _require(len(raw) == o.size and hashlib.sha256(raw).hexdigest() == o.sha256, "{}: differs from the T1 freeze".format(path))
            out[path] = raw
        on_disk = {q.relative_to(root).as_posix() for q in root.joinpath(*STUDY_FREEZE_ROOT.parts).rglob("*") if q.is_file()}
        _require(on_disk == set(self.study_freeze_paths()), "{}: holds {} files the record does not index, and lacks {}".format(
            STUDY_FREEZE_ROOT, sorted(on_disk - set(self.study_freeze_paths())), sorted(set(self.study_freeze_paths()) - on_disk)))
        return out

    def verify_inventory(self, preserved: dict, repository_root) -> dict:
        """STAGE 2 -- every digest a freeze names has exactly one inventory entry carrying that pointer; every family object
        agrees with its family record's entry; T1's package members are the study_freeze objects at T1's own member names; every
        output R0 names is inventoried with R0's byte count. Returns the four freeze documents."""
        docs = {name: ps._load_freeze(preserved[self.freezes[name]["manifest"]], name) for name in FREEZES}
        named = {}
        for name in FREEZES:
            named.update(ps.freeze_digest_pointers(docs[name], name))
        declared = {p: o.sha256 for o in self.objects for p in o.named_by}
        _require(set(named) == set(declared), "inventory: named by a freeze but not inventoried {}; inventoried but not named {}".format(
            sorted(set(named) - set(declared))[:5], sorted(set(declared) - set(named))[:5]))
        wrong = sorted(p for p in named if named[p] != declared[p])
        _require(not wrong, "inventory: pointers whose digest differs from the freeze: {}".format(wrong[:5]))
        for name in FREEZES:
            _require(docs[name].get("study") == self.study, "{}: not this study's freeze".format(name))
        by_sha = {o.sha256: o for o in self.objects}
        # family objects: one disposition per object across the family
        records = {}
        for o in self.objects:
            if o.route != "family":
                continue
            if o.reference not in records:
                fam = self._family_record(repository_root, o.reference)
                records[o.reference] = {x.sha256: x for x in fam.objects}
            entry = records[o.reference].get(o.sha256)
            _require(entry is not None, "object {}: routed to {}, which does not inventory it".format(o.sha256[:12], o.reference))
            _require(entry.size == o.size and entry.disclosure is o.disclosure and entry.role == o.role
                     and entry.members == o.members,
                     "object {}: size, disclosure, role or members differ from {}'s entry".format(o.sha256[:12], o.reference))
            _require(entry.route != "family", "object {}: {} routes it onward; name the record that holds it".format(
                o.sha256[:12], o.reference))
        # T1's package, published before execution under STUDY_FREEZE_ROOT
        package = docs["T1"].get("package", {})
        _require(type(package.get("members")) is dict and package["members"], "T1: no package members")
        base = STUDY_FREEZE_ROOT / package["folder"]
        expected = {(base / name).as_posix(): digest for name, digest in package["members"].items()}
        expected[self.freezes["T1"]["manifest"]] = hashlib.sha256(preserved[self.freezes["T1"]["manifest"]]).hexdigest()
        actual = {p: o.sha256 for p, o in self.study_freeze_paths().items()}
        _require(actual == expected, "study_freeze: the objects are not exactly T1's manifest and its package members at their names")
        # R0's outputs: every one inventoried with R0's digest and byte count; a published one at outputs/<R0 path>
        outputs = docs["R0"].get("outputs")
        _require(type(outputs) is list and outputs, "R0: no outputs")
        for i, entry in enumerate(outputs):
            o = by_sha.get(entry.get("sha256"))
            _require(o is not None and "R0:/outputs/{}/sha256".format(i) in o.named_by, "R0 output {}: not inventoried".format(i))
            _require(o.size == entry.get("bytes"), "R0 output {} ({}): R0 says {} bytes, the inventory {}".format(
                i, entry.get("path"), entry.get("bytes"), o.size))
            published = (self.outputs_root / entry["path"]).as_posix()
            if o.route == "repository":
                _require(published in o.paths, "R0 output {}: published, but not at {}".format(i, published))
        named_paths = {(self.outputs_root / e["path"]).as_posix() for e in outputs}
        for p, o in self.published_paths().items():
            if self.outputs_root in PurePosixPath(p).parents:
                _require(p in named_paths, "{}: published as an output, but R0 names no output at that path".format(p))
        return docs

    def verify_chronology(self, preserved: dict, docs: dict) -> dict:
        """STAGE 3 -- the four tokens verify offline against their nonce-bearing requests, the exact freeze bytes and the
        published root, each carrying exactly that root; their genTimes are strictly ordered T0 < T1 < E0 < R0; each later freeze
        commits the earlier one; the attempt's receipts are bound to E0 and R0 and ordered by them; and the digest-citation
        lattice holds. Returns the token facts by freeze."""
        root_der = preserved[self.trust_anchor["root_der"]]
        _require(pem_to_der(preserved[self.trust_anchor["root_pem"]]) == root_der, "trust anchor: the PEM is not the DER")
        digest = lambda path: hashlib.sha256(preserved[path]).hexdigest()  # noqa: E731
        f = {name: {part: digest(self.freezes[name][part]) for part in _FREEZE_PARTS} for name in FREEZES}
        facts = {}
        for name in FREEZES:
            parts = self.freezes[name]
            facts[name] = verify_reply(preserved[parts["tsr"]], request=preserved[parts["tsq"]],
                                       data=preserved[parts["manifest"]], trusted_root_der=root_der)
            _require(facts[name].other_certificates_sha256 == (self.trust_anchor["fingerprint_sha256"],),
                     "{}: the token's other certificate is not exactly the published root".format(name))
        for earlier, later in zip(FREEZES, FREEZES[1:]):
            _require(facts[earlier].gen_time < facts[later].gen_time,
                     "the {} token ({}) is not earlier than the {} token ({})".format(earlier, facts[earlier].gen_time, later,
                                                                                     facts[later].gen_time))
        stamp = lambda name: facts[name].gen_time.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
        size = lambda name: len(preserved[self.freezes[name]["manifest"]])  # noqa: E731
        t1, e0, r0 = docs["T1"].get("authority", {}), docs["E0"], docs["R0"]
        checks = (
            ("T1 commits T0's manifest", t1.get("t0_sha256"), f["T0"]["manifest"]),
            ("T1 commits T0's byte count", t1.get("t0_bytes"), size("T0")),
            ("T1 commits T0's reply", t1.get("t0_tsr_sha256"), f["T0"]["tsr"]),
            ("E0 commits T1's manifest", e0.get("t1_sha256"), f["T1"]["manifest"]),
            ("E0 commits T1's manifest (t1 section)", e0.get("t1", {}).get("manifest_sha256"), f["T1"]["manifest"]),
            ("E0 commits T1's byte count", e0.get("t1", {}).get("manifest_bytes"), size("T1")),
            ("E0 commits T1's reply", e0.get("t1", {}).get("reply_sha256"), f["T1"]["tsr"]),
            ("E0 names the published root", e0.get("timestamp", {}).get("root_der_sha256"), self.trust_anchor["fingerprint_sha256"]),
            ("R0 commits T1's manifest", r0.get("t1_manifest_sha256"), f["T1"]["manifest"]),
            ("R0 commits E0's manifest", r0.get("e0_sha256"), f["E0"]["manifest"]),
            ("R0 commits E0's request", r0.get("e0_request_sha256"), f["E0"]["tsq"]),
            ("R0 commits E0's reply", r0.get("e0_reply_sha256"), f["E0"]["tsr"]),
            ("R0 records E0's genTime", r0.get("e0_gen_time"), stamp("E0")),
        )
        for what, have, want in checks:
            _require(have == want, "{}: it records {!r}, the evidence gives {!r}".format(what, have, want))
        # the attempt
        start = ps._load_freeze(preserved[self.attempt["start_receipt"]], "start receipt")
        completion = ps._load_freeze(preserved[self.attempt["completion_receipt"]], "completion receipt")
        release = ps._load_freeze(preserved[self.attempt["release_receipt"]], "release receipt")
        header = ps._load_freeze(preserved[self.attempt["interpretation_header"]], "interpretation header")
        attempt = r0.get("attempt_id")
        checks = (
            ("R0 names the start receipt", r0.get("start_sha256"), digest(self.attempt["start_receipt"])),
            ("R0 names the completion receipt", r0.get("completion_sha256"), digest(self.attempt["completion_receipt"])),
            ("the start receipt names E0", start.get("e0_sha256"), f["E0"]["manifest"]),
            ("the start receipt names E0's request", start.get("e0_request_sha256"), f["E0"]["tsq"]),
            ("the start receipt names E0's reply", start.get("e0_token_sha256"), f["E0"]["tsr"]),
            ("the start receipt records E0's genTime", start.get("e0_gen_time"), stamp("E0")),
            ("the start receipt names T1", start.get("t1_sha256"), f["T1"]["manifest"]),
            ("the start receipt says the analytic reader starts after it", start.get("analytic_reader_starts_after_this_receipt"), True),
            ("the start receipt's attempt", start.get("attempt_id"), attempt),
            ("the completion receipt names the start receipt", completion.get("start_sha256"), digest(self.attempt["start_receipt"])),
            ("the completion receipt names E0", completion.get("e0_sha256"), f["E0"]["manifest"]),
            ("the completion receipt names E0's reply", completion.get("e0_token_sha256"), f["E0"]["tsr"]),
            ("the completion receipt's reconciliation", completion.get("reconciliation"), "passed"),
            ("the completion receipt's attempt", completion.get("attempt_id"), attempt),
            ("the release receipt names R0", release.get("r0_sha256"), f["R0"]["manifest"]),
            ("the release receipt names R0's request", release.get("r0_request_sha256"), f["R0"]["tsq"]),
            ("the release receipt names R0's reply", release.get("r0_reply_sha256"), f["R0"]["tsr"]),
            ("the release receipt records R0's genTime", release.get("r0_gen_time"), stamp("R0")),
            ("the release receipt names E0", release.get("e0_sha256"), f["E0"]["manifest"]),
            ("the release receipt names E0's reply", release.get("e0_reply_sha256"), f["E0"]["tsr"]),
            ("the release receipt re-verified every output R0 names", release.get("outputs_reverified"), len(r0.get("outputs", []))),
            ("the release receipt's attempt", release.get("attempt_id"), attempt),
            ("the header names the release receipt", header.get("release_receipt_sha256"), digest(self.attempt["release_receipt"])),
            ("the header names R0", header.get("r0_sha256"), f["R0"]["manifest"]),
            ("the header names R0's reply", header.get("r0_reply_sha256"), f["R0"]["tsr"]),
            ("the header names E0", header.get("e0_sha256"), f["E0"]["manifest"]),
            ("the header carries E0's interpretation rule verbatim", header.get("interpretation_rule", {}).get("text"),
             e0.get("interpretation", {}).get("text")),
            ("the header's attempt", header.get("attempt_id"), attempt),
        )
        for what, have, want in checks:
            _require(have == want and want is not None, "{}: it records {!r}, the evidence gives {!r}".format(what, have, want))
        started = _utc(start.get("verified_then_started_utc"), "start receipt verified_then_started_utc")
        completed = _utc(completion.get("completed_at_utc"), "completion receipt completed_at_utc")
        released = _utc(release.get("released_at_utc"), "release receipt released_at_utc")
        _require(facts["E0"].gen_time < started, "the analytic reader started at {}, not after the E0 token ({})".format(
            started, facts["E0"].gen_time))
        _require(started < completed < facts["R0"].gen_time,
                 "the attempt ({} to {}) did not complete before the R0 token ({})".format(started, completed, facts["R0"].gen_time))
        _require(facts["R0"].gen_time < released, "released at {}, not after the R0 token ({})".format(released, facts["R0"].gen_time))
        for e in self.chronology:
            if not e.artifact:
                continue
            raw = preserved[e.artifact]
            for d in e.cites:
                _require(d.encode("ascii") in raw, "event {}: {} does not cite {}".format(e.id, e.artifact, d[:12]))
            for d in e.must_not_cite:
                _require(d.encode("ascii") not in raw, "event {}: {} cites {} after all".format(e.id, e.artifact, d[:12]))
        return facts

    def verify_execution(self, preserved: dict, docs: dict) -> dict:
        """STAGE 4 -- R0 is the lock of one completed and reconciled attempt, and its reconciliation evidence is the published
        result: the reconciliation result and the entry-manifest check that R0 names are the published bytes, closed, with the
        controls passing and the two implementations' records identical. Returns the reconciliation result."""
        r0 = docs["R0"]
        _require(r0.get("status") == "completed_and_reconciled", "R0: status {!r}".format(r0.get("status")))
        evidence = r0.get("reconciliation_evidence", {})
        _require(evidence.get("status") == "closed" and evidence.get("controls_pass") is True
                 and evidence.get("primary_reconciled") is True and evidence.get("execute_exit") == 0,
                 "R0: the reconciliation evidence is not closed, passing and reconciled")
        history = r0.get("attempt_history", {}).get("attempts")
        _require(type(history) is list and len(history) == 1 and history[0].get("terminal") == "attempt_completed"
                 and history[0].get("attempt_id") == r0.get("attempt_id"), "R0: not exactly one attempt, completed")
        located = {}
        for key, rel in (("reconcile_result", "run/reconcile/reconcile_result.json"),
                         ("entry_manifest_check", "run/entry_manifest_check.json")):
            path = (self.outputs_root / rel).as_posix()
            _require(path in preserved, "{}: not published".format(path))
            raw = preserved[path]
            _require(evidence.get(key) == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()},
                     "R0's {} is not the published {}".format(key, path))
            located[key] = ps._load_freeze(raw, path)
        result, entry = located["reconcile_result"], located["entry_manifest_check"]
        _require(result.get("schema") == "gvc.transfer.reconcile-sharded/1" and result.get("status") == "closed"
                 and result.get("controls_pass") is True, "the reconciliation result is not a closed sharded result")
        rec = result.get("reconciliation", {})
        _require(rec.get("primary_reconciled") is True and rec.get("records_differing") == 0 and rec.get("differences") == [],
                 "the reconciliation result: the implementations differ")
        inputs = result.get("inputs", {})
        by_sha = {o.sha256: o for o in self.objects}
        records_sha = inputs.get("records_A_sha256")
        _require(records_sha == inputs.get("records_B_sha256") and records_sha in by_sha
                 and by_sha[records_sha].role == "row_stream", "the reconciliation result does not reconcile one inventoried records file")
        # both implementations' record files are that one object, at the two paths R0 gives them
        r0_paths = {e["path"]: e["sha256"] for e in r0["outputs"]}
        _require(r0_paths.get("run/census_A/records_A.jsonl") == records_sha == r0_paths.get("run/census_B/records_B.jsonl"),
                 "R0's two record files are not the records the reconciliation result names")
        # the program that reconciled is the one T1 pins, and every shard's result is an output R0 seals
        pins = docs["T1"].get("fixed_inputs", {}).get("pins", {})
        _require(result.get("program") == {"reconcile.py": pins.get("reconcile_py"), "record_multiset.py": pins.get("record_multiset_py")},
                 "the reconciliation program is not the one T1 pins")
        runs = result.get("runs")
        _require(type(runs) is list and len(runs) == result.get("shards") and [r.get("shard") for r in runs] == list(range(len(runs))),
                 "the reconciliation result does not list one run per shard")
        for r in runs:
            path = "run/reconcile/shard_{:02d}_result.json".format(r["shard"])
            _require(r.get("exit") == 0 and r0_paths.get(path) == r.get("result_sha256"),
                     "shard {}: its result is not the output R0 seals at {}".format(r["shard"], path))
        for side in ("A", "B"):
            part = entry.get(side, {})
            _require(part.get("passes") is True and part.get("emitted") == part.get("expected") == rec.get("records_" + side)
                     and part.get("missing") == [] and part.get("relabelled") == [] and part.get("unexpected") == [],
                     "the entry-manifest check of implementation {} did not pass".format(side))
        _require(sorted(entry) == ["A", "B"], "the entry-manifest check covers exactly implementations A and B")
        return result

    def verify_claims(self, preserved: dict, docs: dict, repository_root) -> dict:
        """STAGE 5 -- every claim's value read again from its source. Returns claim id -> value."""
        out = {}
        family_values = {}
        for c in self.claims:
            if c.source == "parent_claim":
                if c.location not in family_values:
                    fam = self._family_record(repository_root, c.location)
                    pres = fam.read_preserved(repository_root)
                    if type(fam) is ps.PreregisteredStudyRecord:
                        values = fam.verify_claims(pres, fam.verify_inventory(pres), repository_root)
                    else:
                        values = fam.verify_claims(pres, fam.verify_inventory(pres, repository_root), repository_root)
                    family_values[c.location] = (values, {x.id: x for x in fam.claims})
                values, claims = family_values[c.location]
                _require(c.pointers[0] in values, "claim {}: {} has no claim {!r}".format(c.id, c.location, c.pointers[0]))
                pc = claims[c.pointers[0]]
                _require((pc.unit, pc.population) == (c.unit, c.population),
                         "claim {}: unit or population differs from {}'s claim {}".format(c.id, c.location, pc.id))
                _require(values[c.pointers[0]] == c.value,
                         "claim {}: {} gives {:,}, the record {:,}".format(c.id, c.location, values[c.pointers[0]], c.value))
                out[c.id] = c.value
                continue
            doc = docs[c.location] if c.source == "freeze" else ps._load_freeze(preserved[c.location], c.location)
            total = 0
            for p in c.pointers:
                v = ps._resolve(doc, p, "claim {}".format(c.id))
                _require(type(v) is int and type(v) is not bool, "claim {}: {} is not an integer".format(c.id, p))
                total += v
            _require(total == c.value, "claim {}: the source gives {:,}, the record {:,}".format(c.id, total, c.value))
            out[c.id] = total
        return out

    def verify(self, repository_root) -> dict:
        """All five stages, in order. Returns a summary for the caller to report."""
        preserved = self.read_preserved(repository_root)
        docs = self.verify_inventory(preserved, repository_root)
        facts = self.verify_chronology(preserved, docs)
        self.verify_execution(preserved, docs)
        values = self.verify_claims(preserved, docs, repository_root)
        routes = {}
        for o in self.objects:
            routes[o.route] = routes.get(o.route, 0) + 1
        return {"published_files": len(self.published_paths()), "study_freeze_files": len(self.study_freeze_paths()),
                "objects": len(self.objects), "routes": dict(sorted(routes.items())),
                "gen_time": {k: v.gen_time.isoformat() for k, v in facts.items()}, "claims": len(values)}


def transfer_claims_table_markdown(record: TransferStudyRecord) -> str:
    """The reader guide's claims table, rendered from the record so that no displayed number is a second hand-edited copy."""
    claims = {c.id: c for c in record.claims}

    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    lines = ["| Claim | Count | Unit | Population | Evidence |", "|---|---:|---|---|---|"]
    for c in record.claims:
        if c.source == "freeze":
            where = "{} `{}`".format(c.location, " + ".join(c.pointers))
        elif c.source == "sealed_output":
            where = "`{}` (sealed by R0) `{}`".format(PurePosixPath(c.location).relative_to(record.outputs_root).as_posix(),
                                                      " + ".join(c.pointers))
        else:
            where = "family record {} claim `{}`".format(c.location[:12], c.pointers[0])
        lines.append("| {} | {:,} | {} | {} | {} |".format(cell(c.statement), c.value, cell(c.unit), cell(c.population), cell(where)))
    lines += ["", "| Ratio ({} retrospective) | Numerator / denominator | Value |".format(record.as_of[:10]), "|---|---|---:|"]
    for r in record.ratios:
        lines.append("| {} | {:,} {} / {:,} {} | {} |".format(cell(r.statement), claims[r.numerator].value, r.numerator,
                                                             claims[r.denominator].value, r.denominator, r.display))
    return "\n".join(lines) + "\n"
