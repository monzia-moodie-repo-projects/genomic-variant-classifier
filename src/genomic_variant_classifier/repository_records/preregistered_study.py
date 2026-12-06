"""The PREREGISTERED-STUDY evidence record: the published freezes of one study, their tokens, the reviewed methods, and a
disposition for every object the freezes name -- indexed by one typed owner.

Owner ruling 2026-11-29 (decision file SHA-256 4a2abac48aa7ec35d2c35cd82a350f09b5853b7a4ba12ad1e3acef0b59a8198c), adopted
2026-11-30 for study GVC-SHADOW-RUN15-0606 (freezes F0 and F1). ADR-0004: the freezes, their RFC 3161 (Request for Comments 3161)
time-stamp requests and replies, the approved root and the stage receipts are durable facts EMITTED while the study ran, so they
are an EXECUTION_MEASUREMENT placed by role -- records/measurements/preregistered-studies/<REC id>/ -- and the authored
interpretation stays in docs/measurements/.

WHAT ONE RECORD HOLDS
---------------------
    artifacts/   the published objects, exact bytes (`-text` in .gitattributes), in the groups the study produced them
    manifest.json   AUTHORED: an `objects` inventory with ONE disposition per object -- every object F0 or F1 names, plus the
                    reviewed members of the study's packages -- and a machine-checkable claims table

Each object carries its full SHA-256 (Secure Hash Algorithm, 256-bit), its size, its artifact role, the freeze pointers that name
it, the archives that contain it, its disclosure class, and exactly ONE resolution route:

    repository   published here, verbatim, at the listed paths              DisclosureClass.PUBLIC_VERBATIM
    upstream     an upstream product, resolved by its publisher reference   DisclosureClass.HASH_ONLY_PUBLIC
    custody      held in the owner's custody, cited by digest and size      DisclosureClass.HASH_ONLY_PUBLIC

A withheld object is therefore DISTINGUISHABLE from an accidentally incomplete archive: its digest, size and reason are public.
The inventory is POST-STUDY (`inventory_preregistered` is false and must stay false): it describes the freezes; it was not itself
frozen, and F0 and F1 are never rebuilt or re-timestamped to carry it.

THREE SEPARATE VERIFICATION CLAIMS (owner ruling, section 3)
------------------------------------------------------------
    1 chronology    both tokens verify offline against their nonce-bearing requests, the exact freeze bytes and the approved root;
                    F1 commits F0's digest and the verified F0 reply's digest; the digest-citation lattice orders the stages
    2 method        the frozen sources resolve to the digests the freezes name, and the frozen tests run as separate
                    subprocesses from a temporary copy (never on a production import path)
    3 cohort        full replay needs the controlled inputs the inventory names with a custody or upstream route
Claim 1's trust in the root is only as good as the root's fingerprint, obtained OUTSIDE this tree (the reader guide says how);
a root packaged beside a token is convenient for replay and establishes no trust by itself.

THE CLAIMS TABLE
----------------
Every displayed number is derived from this record: a claim is a count with a unit, a named population and ONE evidence source --
a JSON (JavaScript Object Notation) pointer into F0 or F1, into an artifact F1 seals by digest, or an exact phrase of the merged
report -- with `score_basis` stating what it rests on: `score_free` (no score value was needed), `prior_known` (score-derived,
known before F0 and recorded by a freeze as a prior result or expectation), or `score_pass` (measured by this study's score
pass). A closure that relates a prior-known count to a score-free count is REFUSED unless a score-pass count stands between them:
exact agreement of two counts cannot give a score-free stage access to values it never read (owner ruling 2026-11-30: F0 records
the previously known alias changes, F1 the score-free reachability, the score pass the numerical changes).
Ratios name their numerator and denominator CLAIMS and the populations those claims must have, so substituting the all-nuclear
denominator for the historically supported one is refused by name, not merely caught by a plausibility range. Closures state sums that must hold; they are the negative controls the owner
specified (moving one observation from conclusive to unresolved keeps coarse retention and breaks the reason closure).
Ratios, closures and this inventory are retrospective additions dated `as_of`.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

from .classification import DisclosureClass, PreservationDisposition, ProvenanceRelation, RetentionClass
from .identity import RecordId
from .path_budget import require_within_budget
from .roles import ArtifactRole, RecordsOntologyError, canonical_root
from .timestamp_token import pem_to_der, verify_reply

logger = logging.getLogger(__name__)

__all__ = ["SCHEMA", "SCHEMA_VERSION", "ROLE", "FAMILY", "OBJECT_ROLES", "ROUTES", "CLAIM_SOURCES", "SCORE_BASES",
           "PreregisteredStudyError", "ArchiveMember", "StudyObject", "Claim", "Ratio", "Closure", "ChronologyEvent", "PreregisteredStudyRecord",
           "family_root", "freeze_digest_pointers", "evaluate_closures", "evaluate_ratios", "claims_table_markdown", "read_published"]

SCHEMA = "gvc.preregistered-study-record"
SCHEMA_VERSION = 1
ROLE = ArtifactRole.EXECUTION_MEASUREMENT
FAMILY = PurePosixPath("preregistered-studies")

#: The kinds of object a study produces or consumes. A fixed vocabulary: an inventory cannot define its own categories.
OBJECT_ROLES = frozenset({
    "freeze", "timestamp_request", "timestamp_reply", "trust_anchor", "anchor_capture", "registration_capture", "receipt",
    "census", "configuration", "protocol", "code", "test", "archive", "upstream_product", "derived_product", "row_stream",
    "result", "log",
})
ROUTES = ("repository", "upstream", "custody")
#: where a claim's value is read from
CLAIM_SOURCES = ("freeze", "sealed_artifact", "report")
#: what a claim's value rests on (see the module docstring)
SCORE_BASES = ("score_free", "prior_known", "score_pass")
FREEZES = ("F0", "F1")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_ID = re.compile(r"[a-z][a-z0-9_]*")
_AS_OF = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_DATE = re.compile(r"\d{4}-\d\d-\d\d")
_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z")
_POINTER = re.compile(r"(F0|F1):(/[^/]+)+")
_PROVENANCE = frozenset({ProvenanceRelation.IMPORTED_FROM_STAGING, ProvenanceRelation.CAPTURED_FROM_EXTERNAL_TOOL})


class PreregisteredStudyError(RecordsOntologyError):
    """The preregistered-study record does not satisfy its own contract, or the evidence does not satisfy the record."""


def _require(condition, message):
    if not condition:
        raise PreregisteredStudyError(message)


def family_root() -> PurePosixPath:
    return canonical_root(ROLE) / FAMILY


def _text(value, what):
    _require(type(value) is str and value.strip() != "" and value == value.strip(), "{}: non-empty trimmed text".format(what))


def _sha(value, what):
    _require(type(value) is str and _SHA256.fullmatch(value) is not None, "{}: a full lowercase SHA-256".format(what))


def _count(value, what):
    _require(type(value) is int and value >= 0, "{}: a non-negative integer (not a bool or a float)".format(what))


def _keys(doc, required, optional, what):
    _require(type(doc) is dict, "{}: must be an object".format(what))
    missing = sorted(set(required) - set(doc))
    unknown = sorted(set(doc) - set(required) - set(optional))
    _require(not missing, "{}: missing {}".format(what, missing))
    _require(not unknown, "{}: undeclared key(s) {}".format(what, unknown))


def _strict_load(raw: bytes, what: str):
    """Duplicate keys, non-finite constants, floats and a byte-order mark are refused: every number in this record is a count."""
    _require(type(raw) is bytes and raw != b"", "{}: empty or not bytes".format(what))
    _require(not raw.startswith(b"\xef\xbb\xbf"), "{}: byte-order mark".format(what))

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "{}: duplicate key {!r}".format(what, key))
            result[key] = value
        return result

    def refuse(token):
        raise PreregisteredStudyError("{}: non-integer number {!r}".format(what, token))

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=refuse, parse_constant=refuse)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreregisteredStudyError("{}: invalid JSON: {}".format(what, exc)) from None


def _load_freeze(raw: bytes, name: str):
    """A freeze as published. Its own floats, if any, are accepted: it is PRESERVED, not authored by this owner."""
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreregisteredStudyError("{}: invalid JSON: {}".format(name, exc)) from None


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _resolve(doc, pointer: str, what: str):
    """RFC 6901 JSON pointer. Every step must exist; a list index must be a canonical decimal."""
    _require(pointer.startswith("/"), "{}: pointer must start with '/'".format(what))
    node = doc
    for raw in pointer[1:].split("/"):
        step = raw.replace("~1", "/").replace("~0", "~")
        if type(node) is dict:
            _require(step in node, "{}: {!r} is not in the document".format(what, pointer))
            node = node[step]
        elif type(node) is list:
            _require(step.isdigit() and str(int(step)) == step and int(step) < len(node), "{}: bad index in {!r}".format(what, pointer))
            node = node[int(step)]
        else:
            raise PreregisteredStudyError("{}: {!r} descends into a scalar".format(what, pointer))
    return node


def freeze_digest_pointers(doc, freeze: str) -> dict:
    """Every SHA-256 a freeze names, as `pointer -> digest` (`F0:/candidate/archive_sha256`). A digest is any string value that
    is exactly 64 lowercase hexadecimal characters; MEASURED 2026-11-30 on F0 and F1, no digest occurs as a key or inside a
    longer string, and no other hexadecimal identifier of 40 or more characters occurs at all."""
    out = {}

    def walk(node, pointer):
        if type(node) is dict:
            for k, v in node.items():
                walk(v, pointer + "/" + _escape(k))
        elif type(node) is list:
            for i, v in enumerate(node):
                walk(v, "{}/{}".format(pointer, i))
        elif type(node) is str and _SHA256.fullmatch(node):
            out["{}:{}".format(freeze, pointer)] = node

    walk(doc, "")
    return out


# ------------------------------------------------------------------ the inventory

@dataclass(frozen=True)
class ArchiveMember:
    """One member of an archive object, as the archive holds it."""

    name: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _text(self.name, "archive member name")
        _require(not self.name.startswith("/") and "\\" not in self.name and ".." not in PurePosixPath(self.name).parts,
                 "archive member {!r}: not a plain relative POSIX name".format(self.name))
        _sha(self.sha256, "archive member {} sha256".format(self.name))
        _count(self.size, "archive member {} size".format(self.name))

    def as_record(self) -> dict:
        return {"name": self.name, "sha256": self.sha256, "size": self.size}


@dataclass(frozen=True)
class StudyObject:
    """One object, one disposition, one resolution route."""

    sha256: str
    size: int
    role: str
    named_by: tuple          # freeze pointers ("F1:/stage2/censuses_sha256"); empty for a reviewed package member no freeze names
    disclosure: DisclosureClass
    route: str
    paths: tuple             # repository route: where the exact bytes are published
    reference: str           # upstream route: the publisher reference
    reason: str              # upstream and custody routes: why the bytes are not here
    provenance: tuple
    dated: str               # "" for an object a freeze names (its label is that freeze); otherwise the date it was written
    members: tuple = ()      # archive objects: what the archive holds
    git_blob_sha1: str = ""  # withheld objects whose bytes the owner holds: the git blob id, for the publication guard

    # The profile's grammar, as class attributes (not fields): this study's freezes in order, the pointer form that names them,
    # and the resolution routes. A census record's objects (preregistered_census.CensusObject) declare their own; these values
    # are the F0/F1 profile's and are unchanged.
    _FREEZE_ORDER = FREEZES
    _POINTER_GRAMMAR = _POINTER
    _ROUTE_VOCABULARY = ROUTES

    def __post_init__(self) -> None:
        _sha(self.sha256, "object sha256")
        what = "object {}".format(self.sha256[:12])
        self._check_size(what)
        _require(self.role in OBJECT_ROLES, "{}: role {!r} is not in the vocabulary".format(what, self.role))
        grammar = type(self)._POINTER_GRAMMAR
        _require(type(self.named_by) is tuple and all(type(p) is str and grammar.fullmatch(p) for p in self.named_by),
                 "{}: named_by must be freeze pointers".format(what))
        _require(len(set(self.named_by)) == len(self.named_by), "{}: duplicate pointer".format(what))
        _require(type(self.disclosure) is DisclosureClass, "{}: disclosure".format(what))
        _require(self.route in type(self)._ROUTE_VOCABULARY, "{}: route {!r}".format(what, self.route))
        _require(type(self.paths) is tuple and type(self.reference) is str and type(self.reason) is str, "{}: types".format(what))
        if self.route == "repository":
            _require(self.disclosure is DisclosureClass.PUBLIC_VERBATIM, "{}: a published object is PUBLIC_VERBATIM".format(what))
            _require(self.paths and len(set(self.paths)) == len(self.paths), "{}: a published object needs distinct paths".format(what))
            _require(self.reference == "" and self.reason == "", "{}: a published object carries no reference or reason".format(what))
            _require(self.git_blob_sha1 == "", "{}: a published object's blob is in the tree, not withheld".format(what))
        elif self.route not in ROUTES:
            self._check_profile_route(what)
        else:
            _require(self.disclosure is DisclosureClass.HASH_ONLY_PUBLIC,
                     "{}: an object that is not published is HASH_ONLY_PUBLIC (digest and size public)".format(what))
            _require(self.paths == (), "{}: an unpublished object has no repository path".format(what))
            _text(self.reason, "{} reason".format(what))
            if self.route == "upstream":
                _text(self.reference, "{} reference".format(what))
            else:
                _require(self.reference == "", "{}: a custody object carries no upstream reference".format(what))
        for p in self.paths:
            _require(type(p) is str and p == p.strip() and "\\" not in p and not PurePosixPath(p).is_absolute(),
                     "{}: {!r} is not a repository-relative POSIX path".format(what, p))
            require_within_budget(p)
        _require(type(self.provenance) is tuple and self.provenance and all(type(x) is ProvenanceRelation for x in self.provenance)
                 and len(set(self.provenance)) == len(self.provenance) and set(self.provenance) <= _PROVENANCE,
                 "{}: provenance must be distinct members of {}".format(what, sorted(p.value for p in _PROVENANCE)))
        # Retrospective additions are DATED (owner ruling: "any example written after F1 is labelled with its date"); an object a
        # freeze names is labelled by the earliest freeze that names it, and a date beside that would be a second, competing label.
        if self.named_by:
            _require(self.dated == "", "{}: named by {}, so it carries no date".format(what, self.sealed_by))
        else:
            _require(type(self.dated) is str and _DATE.fullmatch(self.dated) is not None,
                     "{}: named by no freeze, so it must carry the date it was written".format(what))
        _require(type(self.members) is tuple and all(type(m) is ArchiveMember for m in self.members), "{}: members".format(what))
        _require((self.role == "archive") == bool(self.members), "{}: exactly archive objects list members".format(what))
        _require(len({m.name for m in self.members}) == len(self.members), "{}: duplicate archive member".format(what))
        _require(self.git_blob_sha1 == "" or _SHA1.fullmatch(self.git_blob_sha1) is not None, "{}: git_blob_sha1".format(what))

    def _check_size(self, what: str) -> None:
        """The size rule of this profile: a positive integer. A profile whose freezes name an empty file, or an object whose size
        was never recorded, declares its own rule (preregistered_transfer.TransferObject); this one is unchanged."""
        _require(type(self.size) is int and self.size > 0, "{}: size must be a positive integer".format(what))

    def _check_profile_route(self, what: str) -> None:
        """A route beyond the three shared ones. The F0/F1 profile declares none, so it is unreachable here."""
        raise PreregisteredStudyError("{}: route {!r} is not in this profile".format(what, self.route))

    @property
    def published(self) -> bool:
        return self.route == "repository"

    @property
    def sealed_by(self) -> str:
        """The earliest freeze that names this object, or "none"."""
        for name in type(self)._FREEZE_ORDER:
            if any(p.startswith(name + ":") for p in self.named_by):
                return name
        return "none"

    def as_record(self) -> dict:
        record = {"sha256": self.sha256, "size": self.size, "role": self.role, "named_by": list(self.named_by),
                  "disclosure": self.disclosure.value, "route": self.route, "paths": list(self.paths),
                  "reference": self.reference, "reason": self.reason, "provenance": sorted(p.value for p in self.provenance),
                  "dated": self.dated, "members": [m.as_record() for m in self.members]}
        if self.git_blob_sha1:
            record["git_blob_sha1"] = self.git_blob_sha1
        return record

    @classmethod
    def from_record(cls, r) -> "StudyObject":
        _keys(r, ("sha256", "size", "role", "named_by", "disclosure", "route", "paths", "reference", "reason", "provenance",
                  "dated", "members"), ("git_blob_sha1",), "object")
        for k in ("named_by", "paths", "provenance", "members"):
            _require(type(r[k]) is list, "object: {} must be a list".format(k))
        try:
            disclosure = DisclosureClass(r["disclosure"])
            provenance = tuple(ProvenanceRelation(p) for p in r["provenance"])
        except ValueError as exc:
            raise PreregisteredStudyError("object: unrecognised vocabulary term: {}".format(exc)) from None
        members = []
        for m in r["members"]:
            _keys(m, ("name", "sha256", "size"), (), "archive member")
            members.append(ArchiveMember(m["name"], m["sha256"], m["size"]))
        return cls(r["sha256"], r["size"], r["role"], tuple(r["named_by"]), disclosure, r["route"], tuple(r["paths"]),
                   r["reference"], r["reason"], provenance, r["dated"], tuple(members), r.get("git_blob_sha1", ""))


# ------------------------------------------------------------------ the claims table

@dataclass(frozen=True)
class Claim:
    """One count, with its unit, its named population and ONE evidence source."""

    id: str
    statement: str
    value: int
    unit: str
    population: str
    source: str              # freeze | sealed_artifact | report
    location: str            # freeze: "F1"; sealed_artifact: a repository path; report: a repository path
    pointers: tuple          # freeze and sealed_artifact: JSON pointers whose integer values SUM to value
    phrase: str              # report: an exact phrase of the report that states the value
    score_basis: str         # score_free | prior_known | score_pass

    def __post_init__(self) -> None:
        _require(type(self.id) is str and _ID.fullmatch(self.id) is not None, "claim id {!r}".format(self.id))
        for k in ("statement", "unit", "population"):
            _text(getattr(self, k), "claim {} {}".format(self.id, k))
        _count(self.value, "claim {} value".format(self.id))
        _require(self.source in CLAIM_SOURCES, "claim {}: source {!r}".format(self.id, self.source))
        _require(self.score_basis in SCORE_BASES, "claim {}: score_basis must be one of {}".format(self.id, SCORE_BASES))
        _require(type(self.pointers) is tuple and type(self.phrase) is str, "claim {}: types".format(self.id))
        if self.source == "report":
            _text(self.phrase, "claim {} phrase".format(self.id))
            _require(self.pointers == (), "claim {}: a report claim has a phrase, not pointers".format(self.id))
            _require("{:,}".format(self.value) in self.phrase, "claim {}: the phrase does not state {:,}".format(self.id, self.value))
        else:
            _require(self.pointers and all(type(p) is str and p.startswith("/") for p in self.pointers),
                     "claim {}: pointers required".format(self.id))
            _require(self.phrase == "", "claim {}: a pointer claim has no phrase".format(self.id))
        if self.source == "freeze":
            _require(self.location in FREEZES, "claim {}: a freeze claim's location is F0 or F1".format(self.id))
        else:
            _require(type(self.location) is str and self.location.startswith(("records/", "docs/")), "claim {}: location".format(self.id))
        if self.source != "report":
            _require(self.score_basis != "score_pass",
                     "claim {}: {} preceded the score pass, so nothing it states was measured by it".format(self.id, self.location))
        if self.source == "sealed_artifact" or self.location == "F1":
            _require(self.score_basis == "score_free", "claim {}: Stage 1, Stage 2 and F1 read no score".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "value": self.value, "unit": self.unit, "population": self.population,
                "source": self.source, "location": self.location, "pointers": list(self.pointers), "phrase": self.phrase,
                "score_basis": self.score_basis}

    @classmethod
    def from_record(cls, r) -> "Claim":
        _keys(r, ("id", "statement", "value", "unit", "population", "source", "location", "pointers", "phrase",
                  "score_basis"), (), "claim")
        _require(type(r["pointers"]) is list, "claim: pointers must be a list")
        return cls(r["id"], r["statement"], r["value"], r["unit"], r["population"], r["source"], r["location"],
                   tuple(r["pointers"]), r["phrase"], r["score_basis"])


@dataclass(frozen=True)
class Ratio:
    """A derived proportion, retrospective, displayed as a percentage with a fixed number of decimals."""

    id: str
    statement: str
    numerator: str
    denominator: str
    numerator_population: str
    denominator_population: str
    decimals: int
    display: str

    def __post_init__(self) -> None:
        _require(type(self.id) is str and _ID.fullmatch(self.id) is not None, "ratio id {!r}".format(self.id))
        for k in ("statement", "numerator", "denominator", "numerator_population", "denominator_population", "display"):
            _text(getattr(self, k), "ratio {} {}".format(self.id, k))
        _require(type(self.decimals) is int and 0 <= self.decimals <= 6, "ratio {}: decimals 0..6".format(self.id))
        _require(self.display.endswith("%"), "ratio {}: display is a percentage".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "numerator": self.numerator, "denominator": self.denominator,
                "numerator_population": self.numerator_population, "denominator_population": self.denominator_population,
                "decimals": self.decimals, "display": self.display}

    @classmethod
    def from_record(cls, r) -> "Ratio":
        _keys(r, ("id", "statement", "numerator", "denominator", "numerator_population", "denominator_population", "decimals",
                  "display"), (), "ratio")
        return cls(r["id"], r["statement"], r["numerator"], r["denominator"], r["numerator_population"],
                   r["denominator_population"], r["decimals"], r["display"])


@dataclass(frozen=True)
class Closure:
    """sum(left claims) == sum(right claims)."""

    id: str
    statement: str
    left: tuple
    right: tuple

    def __post_init__(self) -> None:
        _require(type(self.id) is str and _ID.fullmatch(self.id) is not None, "closure id {!r}".format(self.id))
        _text(self.statement, "closure {} statement".format(self.id))
        _require(type(self.left) is tuple and type(self.right) is tuple and self.left and self.right,
                 "closure {}: both sides name claims".format(self.id))
        _require(not set(self.left) & set(self.right), "closure {}: a claim on both sides is vacuous".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "left": list(self.left), "right": list(self.right)}

    @classmethod
    def from_record(cls, r) -> "Closure":
        _keys(r, ("id", "statement", "left", "right"), (), "closure")
        _require(type(r["left"]) is list and type(r["right"]) is list, "closure: sides must be lists")
        return cls(r["id"], r["statement"], tuple(r["left"]), tuple(r["right"]))


def _percent(numerator: int, denominator: int, decimals: int) -> str:
    """Exact rational rounding, half away from zero, of 100 * numerator / denominator."""
    _require(type(denominator) is int and denominator > 0, "a percentage needs a positive denominator")
    scaled = Fraction(100 * numerator, denominator) * (10 ** decimals)
    whole = int(scaled)
    if scaled - whole >= Fraction(1, 2):
        whole += 1
    text = str(whole).rjust(decimals + 1, "0")
    return (text[:-decimals] + "." + text[-decimals:] if decimals else text) + "%"


def evaluate_closures(closures, values: dict) -> list:
    """Every closure that FAILS on `values` (claim id -> count), as messages; empty when all hold."""
    failures = []
    for c in closures:
        for name in c.left + c.right:
            _require(name in values, "closure {}: unknown claim {!r}".format(c.id, name))
        left, right = sum(values[n] for n in c.left), sum(values[n] for n in c.right)
        if left != right:
            failures.append("closure {}: {} = {:,} but {} = {:,}".format(c.id, "+".join(c.left), left, "+".join(c.right), right))
    return failures


def evaluate_ratios(ratios, claims: dict) -> list:
    """Every ratio whose populations or display do not follow from the claims, as messages; empty when all hold."""
    failures = []
    for r in ratios:
        for name in (r.numerator, r.denominator):
            _require(name in claims, "ratio {}: unknown claim {!r}".format(r.id, name))
        num, den = claims[r.numerator], claims[r.denominator]
        if num.population != r.numerator_population:
            failures.append("ratio {}: numerator {} counts {!r}, not the declared {!r}".format(
                r.id, num.id, num.population, r.numerator_population))
        if den.population != r.denominator_population:
            failures.append("ratio {}: denominator {} counts {!r}, not the declared {!r}".format(
                r.id, den.id, den.population, r.denominator_population))
        if num.unit != den.unit:
            failures.append("ratio {}: numerator unit {!r} differs from denominator unit {!r}".format(r.id, num.unit, den.unit))
        shown = _percent(num.value, den.value, r.decimals)
        if shown != r.display:
            failures.append("ratio {}: {:,} / {:,} displays {}, not the recorded {}".format(r.id, num.value, den.value, shown, r.display))
    return failures


def claims_table_markdown(record: "PreregisteredStudyRecord") -> str:
    """The reader guide's claims table, rendered from the record so that no displayed number is a second hand-edited copy."""
    claims = {c.id: c for c in record.claims}
    artifacts = record.root / "artifacts"

    def cell(text: str) -> str:                       # a pipe inside a cell would end it (the reason pointers hold pipes)
        return text.replace("|", "\\|")

    lines = ["| Claim | Count | Unit | Population | Evidence | Score basis |", "|---|---:|---|---|---|---|"]
    for c in record.claims:
        if c.source == "freeze":
            where = "{} `{}`".format(c.location, " + ".join(c.pointers))
        elif c.source == "sealed_artifact":
            where = "`{}` (sealed by F1) `{}`".format(PurePosixPath(c.location).relative_to(artifacts).as_posix(), " + ".join(c.pointers))
        else:
            where = "merged report: \"{}\"".format(c.phrase)
        lines.append("| {} | {:,} | {} | {} | {} | {} |".format(cell(c.statement), c.value, cell(c.unit), cell(c.population),
                                                             cell(where), c.score_basis.replace("_", " ")))
    lines += ["", "| Ratio ({} retrospective) | Numerator / denominator | Value |".format(record.as_of[:10]), "|---|---|---:|"]
    for r in record.ratios:
        lines.append("| {} | {:,} {} / {:,} {} | {} |".format(cell(r.statement), claims[r.numerator].value, r.numerator,
                                                             claims[r.denominator].value, r.denominator, r.display))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ chronology

def _instant(utc: str):
    """A UTC (Coordinated Universal Time) timestamp as an aware datetime, so that bounds compare as instants, never as text."""
    from datetime import datetime
    return datetime.fromisoformat(utc[:-1] + "+00:00")


@dataclass(frozen=True)
class ChronologyEvent:
    """One event and the strongest bounds the evidence gives it. A bound is `cryptographic` (a verified token), `registration`
    (a public GitHub record), `citation` (this artifact quotes a token-bound digest, so it was written after that token) or
    `self_reported` (a timestamp the producing program wrote). An event with no cryptographic lower bound says so."""

    id: str
    statement: str
    artifact: str            # the repository path of the artifact the bounds are about ("" for a registration)
    lower_kind: str
    lower_utc: str
    lower_evidence: str
    upper_kind: str
    upper_utc: str
    upper_evidence: str
    cites: tuple             # digests the artifact's bytes must contain (the citation bounds); () when none
    must_not_cite: tuple     # digests the artifact must NOT contain (an explicit absence of a citation bound)

    KINDS = ("cryptographic", "registration", "citation", "self_reported", "none")

    def __post_init__(self) -> None:
        _require(type(self.id) is str and _ID.fullmatch(self.id) is not None, "event id {!r}".format(self.id))
        _text(self.statement, "event {} statement".format(self.id))
        for side in ("lower", "upper"):
            kind, utc, evidence = getattr(self, side + "_kind"), getattr(self, side + "_utc"), getattr(self, side + "_evidence")
            _require(kind in self.KINDS, "event {}: {} kind {!r}".format(self.id, side, kind))
            if kind == "none":
                _require(utc == "", "event {}: no {} bound, so no time".format(self.id, side))
            else:
                _require(type(utc) is str and _UTC.fullmatch(utc) is not None, "event {}: {} time".format(self.id, side))
            _text(evidence, "event {} {} evidence".format(self.id, side))
        if self.lower_utc and self.upper_utc:
            _require(_instant(self.lower_utc) <= _instant(self.upper_utc), "event {}: lower bound after upper bound".format(self.id))
        for d in self.cites + self.must_not_cite:
            _sha(d, "event {} digest".format(self.id))
        _require((self.lower_kind == "citation") <= bool(self.cites), "event {}: a citation bound names its digests".format(self.id))

    def as_record(self) -> dict:
        return {"id": self.id, "statement": self.statement, "artifact": self.artifact, "lower_kind": self.lower_kind,
                "lower_utc": self.lower_utc, "lower_evidence": self.lower_evidence, "upper_kind": self.upper_kind,
                "upper_utc": self.upper_utc, "upper_evidence": self.upper_evidence, "cites": list(self.cites),
                "must_not_cite": list(self.must_not_cite)}

    @classmethod
    def from_record(cls, r) -> "ChronologyEvent":
        _keys(r, ("id", "statement", "artifact", "lower_kind", "lower_utc", "lower_evidence", "upper_kind", "upper_utc",
                  "upper_evidence", "cites", "must_not_cite"), (), "event")
        _require(type(r["cites"]) is list and type(r["must_not_cite"]) is list, "event: digest lists")
        return cls(r["id"], r["statement"], r["artifact"], r["lower_kind"], r["lower_utc"], r["lower_evidence"], r["upper_kind"],
                   r["upper_utc"], r["upper_evidence"], tuple(r["cites"]), tuple(r["must_not_cite"]))


# ------------------------------------------------------------------ shared stage 1

def read_published(repository_root, artifacts_rel: PurePosixPath, published: dict) -> dict:
    """The exact inventory of a record's artifacts/ folder and the exact bytes, for every profile: no symbolic link, no empty
    directory, no file that is not indexed, no indexed path that is missing, and every file's size and SHA-256 equal to its
    object's. `published` maps repository path -> object (anything with `size` and `sha256`). Returns path -> bytes."""
    root = Path(repository_root)
    artifacts = root.joinpath(*artifacts_rel.parts)
    _require(artifacts.is_dir() and not artifacts.is_symlink(), "{}: missing".format(artifacts))
    actual = set()
    for p in sorted(artifacts.rglob("*")):
        _require(not p.is_symlink(), "{}: a symbolic link".format(p))
        if p.is_dir():
            _require(any(p.iterdir()), "{}: an empty directory".format(p))
            continue
        _require(p.is_file(), "{}: not a regular file".format(p))
        actual.add(p.relative_to(root).as_posix())
    _require(actual == set(published), "inventory: on disk but not indexed {}; indexed but not on disk {}".format(
        sorted(actual - set(published)), sorted(set(published) - actual)))
    out = {}
    for path, o in sorted(published.items()):
        raw = root.joinpath(*PurePosixPath(path).parts).read_bytes()
        _require(len(raw) == o.size, "{}: {} bytes, not {}".format(path, len(raw), o.size))
        _require(hashlib.sha256(raw).hexdigest() == o.sha256, "{}: digest differs".format(path))
        out[path] = raw
    return out


# ------------------------------------------------------------------ the record

_FREEZE_PARTS = ("manifest", "tsq", "tsr")
_TOP = ("schema", "schema_version", "record_id", "role", "study", "as_of", "approval", "decision_sha256", "base_commit",
        "inventory_preregistered", "freezes", "trust_anchor", "objects", "claims", "ratios", "closures", "chronology")


@dataclass(frozen=True)
class PreregisteredStudyRecord:
    """The index of one study's published evidence. Construction IS validation."""

    record_id: RecordId
    study: str
    as_of: str
    approval: str
    decision_sha256: str
    base_commit: str
    freezes: dict            # {"F0": {"manifest": path, "tsq": path, "tsr": path}, "F1": {...}}
    trust_anchor: dict       # {"root_der": path, "root_pem": path, "fingerprint_sha256": digest of the DER}
    objects: tuple
    claims: tuple
    ratios: tuple
    closures: tuple
    chronology: tuple

    @property
    def root(self) -> PurePosixPath:
        return family_root() / self.record_id.value

    def __post_init__(self) -> None:
        _require(type(self.record_id) is RecordId, "record_id: a RecordId")
        _text(self.study, "study")
        _require(type(self.as_of) is str and _AS_OF.fullmatch(self.as_of) is not None, "as_of: YYYY-MM-DDTHH:MM:SSZ")
        _text(self.approval, "approval")
        _sha(self.decision_sha256, "decision_sha256")
        _require(type(self.base_commit) is str and _SHA1.fullmatch(self.base_commit) is not None, "base_commit: a full commit id")
        for kind, items in (("objects", self.objects), ("claims", self.claims), ("ratios", self.ratios),
                            ("closures", self.closures), ("chronology", self.chronology)):
            _require(type(items) is tuple, "{}: a tuple".format(kind))
        # canonical order at construction so that parse(render(m)) == m
        object.__setattr__(self, "objects", tuple(sorted(self.objects, key=lambda o: o.sha256)))
        _require(all(type(o) is StudyObject for o in self.objects), "objects: StudyObject only")
        _require(len({o.sha256 for o in self.objects}) == len(self.objects), "objects: a digest listed twice")
        artifacts = self.root / "artifacts"
        seen = {}
        for o in self.objects:
            for p in o.paths:
                _require(artifacts in PurePosixPath(p).parents,
                         "object {}: {} is not beneath {}".format(o.sha256[:12], p, artifacts))
                _require(p not in seen, "path {} is claimed by two objects".format(p))
                seen[p] = o
        lowered = {}
        for p in seen:
            _require(p.lower() not in lowered, "paths {} and {} differ only in case (one file on Windows)".format(p, lowered.get(p.lower())))
            lowered[p.lower()] = p
        by_sha = {o.sha256: o for o in self.objects}
        # members of a published archive are inventoried, and every withheld object is withheld at the level of bytes
        for o in self.objects:
            for m in o.members:
                _require(m.sha256 in by_sha, "archive {}: member {} ({}) has no inventory entry".format(o.sha256[:12], m.name, m.sha256[:12]))
                _require(by_sha[m.sha256].size == m.size, "archive {}: member {} size differs from its inventory entry".format(
                    o.sha256[:12], m.name))
                if o.published:
                    _require(by_sha[m.sha256].published, "archive {} is published but member {} is withheld: withholding at the "
                             "level of bytes means a containing archive is withheld too".format(o.sha256[:12], m.name))
        # the freezes and the trust anchor are published objects
        _require(type(self.freezes) is dict and sorted(self.freezes) == list(FREEZES), "freezes: exactly F0 and F1")
        for name in FREEZES:
            parts = self.freezes[name]
            _require(type(parts) is dict and sorted(parts) == sorted(_FREEZE_PARTS), "freezes {}: {}".format(name, _FREEZE_PARTS))
            for part in _FREEZE_PARTS:
                _require(parts[part] in seen, "freezes {} {}: {!r} is not a published path".format(name, part, parts[part]))
        _require(type(self.trust_anchor) is dict and sorted(self.trust_anchor) == ["fingerprint_sha256", "root_der", "root_pem"],
                 "trust_anchor: root_der, root_pem, fingerprint_sha256")
        for part in ("root_der", "root_pem"):
            _require(self.trust_anchor[part] in seen, "trust_anchor {}: not a published path".format(part))
        _sha(self.trust_anchor["fingerprint_sha256"], "trust_anchor fingerprint")
        _require(seen[self.trust_anchor["root_der"]].sha256 == self.trust_anchor["fingerprint_sha256"],
                 "trust_anchor: the fingerprint is not the SHA-256 of the published DER")
        # claims, ratios, closures
        _require(all(type(c) is Claim for c in self.claims) and len({c.id for c in self.claims}) == len(self.claims), "claims: ids")
        _require(all(type(r) is Ratio for r in self.ratios) and len({r.id for r in self.ratios}) == len(self.ratios), "ratios: ids")
        _require(all(type(c) is Closure for c in self.closures) and len({c.id for c in self.closures}) == len(self.closures),
                 "closures: ids")
        claims = {c.id: c for c in self.claims}
        for c in self.claims:
            if c.source != "freeze":
                _require(c.location in seen or c.source == "report", "claim {}: {} is not a published path".format(c.id, c.location))
            if c.source == "sealed_artifact":
                sealed = seen[c.location]
                _require(any(p.startswith("F1:") for p in sealed.named_by), "claim {}: {} is not sealed by F1".format(c.id, c.location))
        for c in self.closures:
            bases = {claims[n].score_basis for n in c.left + c.right if n in claims}
            _require(not ({"prior_known", "score_free"} <= bases) or "score_pass" in bases,
                     "closure {}: it relates a prior-known score-derived count to score-free counts with no score-pass count between "
                     "them; agreement of counts cannot give a score-free stage access to values it never read".format(c.id))
        values = {c.id: c.value for c in self.claims}
        problems = evaluate_closures(self.closures, values) + evaluate_ratios(self.ratios, claims)
        _require(not problems, "claims table: {}".format("; ".join(problems)))
        _require(all(type(e) is ChronologyEvent for e in self.chronology) and len({e.id for e in self.chronology}) == len(self.chronology),
                 "chronology: ids")
        for e in self.chronology:
            _require(e.artifact == "" or e.artifact in seen, "event {}: {} is not a published path".format(e.id, e.artifact))
            _require(e.artifact or not (e.cites or e.must_not_cite), "event {}: a citation check needs an artifact".format(e.id))

    # ---- rendering

    def payload(self) -> dict:
        return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "record_id": self.record_id.value, "role": ROLE.value,
                "study": self.study, "as_of": self.as_of, "approval": self.approval, "decision_sha256": self.decision_sha256,
                "base_commit": self.base_commit, "inventory_preregistered": False, "freezes": self.freezes,
                "trust_anchor": self.trust_anchor, "objects": [o.as_record() for o in self.objects],
                "claims": [c.as_record() for c in self.claims], "ratios": [r.as_record() for r in self.ratios],
                "closures": [c.as_record() for c in self.closures], "chronology": [e.as_record() for e in self.chronology]}

    def render(self) -> bytes:
        """Deterministic and diffable. AUTHORED, so it ends with a newline."""
        return (json.dumps(self.payload(), indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")

    @classmethod
    def parse(cls, raw: bytes) -> "PreregisteredStudyRecord":
        doc = _strict_load(raw, "manifest")
        _keys(doc, _TOP, (), "manifest")
        _require(doc["schema"] == SCHEMA, "schema is {!r}".format(doc["schema"]))
        _require(type(doc["schema_version"]) is int and doc["schema_version"] == SCHEMA_VERSION, "schema_version")
        _require(doc["role"] == ROLE.value, "role")
        _require(doc["inventory_preregistered"] is False, "inventory_preregistered: the inventory is post-study and says so")
        for k in ("objects", "claims", "ratios", "closures", "chronology"):
            _require(type(doc[k]) is list, "{}: must be a list".format(k))
        record = cls(RecordId(doc["record_id"]), doc["study"], doc["as_of"], doc["approval"], doc["decision_sha256"],
                     doc["base_commit"], doc["freezes"], doc["trust_anchor"],
                     tuple(StudyObject.from_record(o) for o in doc["objects"]),
                     tuple(Claim.from_record(c) for c in doc["claims"]), tuple(Ratio.from_record(r) for r in doc["ratios"]),
                     tuple(Closure.from_record(c) for c in doc["closures"]),
                     tuple(ChronologyEvent.from_record(e) for e in doc["chronology"]))
        _require(record.render() == raw, "manifest: not in its deterministic rendering (round-trip differs)")
        return record

    # ---- lookups

    def published_paths(self) -> dict:
        """repository path -> the object published there."""
        return {p: o for o in self.objects for p in o.paths}

    def object_at(self, path: str) -> StudyObject:
        found = self.published_paths().get(path)
        _require(found is not None, "{} is not a published path of this record".format(path))
        return found

    # ---- verification, stage by stage (each raises on the first failure, with a message naming it)

    def read_preserved(self, repository_root) -> dict:
        """STAGE 1 -- the exact inventory of artifacts/ and the exact bytes. Returns path -> bytes."""
        return read_published(repository_root, self.root / "artifacts", self.published_paths())

    def verify_inventory(self, preserved: dict) -> dict:
        """STAGE 2 -- every digest F0 or F1 names has exactly one inventory entry, each entry's pointers resolve to its own digest,
        and every published archive holds exactly its declared members, each equal to its inventory entry."""
        docs = {name: _load_freeze(preserved[self.freezes[name]["manifest"]], name) for name in FREEZES}
        named = {}
        for name in FREEZES:
            named.update(freeze_digest_pointers(docs[name], name))
        declared = {p: o.sha256 for o in self.objects for p in o.named_by}
        _require(set(named) == set(declared), "inventory: named by a freeze but not inventoried {}; inventoried but not named {}".format(
            sorted(set(named) - set(declared))[:5], sorted(set(declared) - set(named))[:5]))
        wrong = sorted(p for p in named if named[p] != declared[p])
        _require(not wrong, "inventory: pointers whose digest differs from the freeze: {}".format(wrong[:5]))
        for o in self.objects:
            if o.role != "archive" or not o.published:
                continue
            with zipfile.ZipFile(io.BytesIO(preserved[o.paths[0]])) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                found = {i.filename: z.read(i) for i in infos}
            _require(len(found) == len(infos), "archive {}: duplicate member names".format(o.paths[0]))
            _require(sorted(found) == sorted(m.name for m in o.members), "archive {}: members differ from the declaration".format(o.paths[0]))
            for m in o.members:
                data = found[m.name]
                _require(len(data) == m.size and hashlib.sha256(data).hexdigest() == m.sha256,
                         "archive {}: member {} differs from its declaration".format(o.paths[0], m.name))
        return docs

    def verify_chronology(self, preserved: dict, docs: dict) -> dict:
        """STAGE 3 -- claim 1 of the reader guide. Both tokens verify offline against their nonce-bearing requests, the exact
        freeze bytes and the published root; the published PEM decodes to the published DER; the root copy each token carries
        is the published root; F1 commits F0's manifest, request, reply, root and anchor-record digests; the genTimes are
        ordered; and the digest-citation lattice holds. Returns the token facts by freeze."""
        root_der = preserved[self.trust_anchor["root_der"]]
        _require(pem_to_der(preserved[self.trust_anchor["root_pem"]]) == root_der, "trust anchor: the PEM is not the DER")
        facts = {}
        for name in FREEZES:
            parts = self.freezes[name]
            facts[name] = verify_reply(preserved[parts["tsr"]], request=preserved[parts["tsq"]],
                                       data=preserved[parts["manifest"]], trusted_root_der=root_der)
            _require(facts[name].other_certificates_sha256 == (self.trust_anchor["fingerprint_sha256"],),
                     "{}: the token's other certificate is not exactly the published root".format(name))
        f0 = docs["F1"].get("f0")
        _require(type(f0) is dict, "F1: no f0 section")
        digest = lambda path: hashlib.sha256(preserved[path]).hexdigest()  # noqa: E731
        commitments = {"manifest_sha256": digest(self.freezes["F0"]["manifest"]), "tsq_sha256": digest(self.freezes["F0"]["tsq"]),
                       "tsr_sha256": digest(self.freezes["F0"]["tsr"]), "root_der_sha256": self.trust_anchor["fingerprint_sha256"]}
        for key, value in commitments.items():
            _require(f0.get(key) == value, "F1 does not commit F0's {} ({})".format(key, value[:12]))
        _require(f0.get("manifest_bytes") == len(preserved[self.freezes["F0"]["manifest"]]), "F1: F0's byte count")
        _require(f0.get("gen_time_utc") == facts["F0"].gen_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "F1 records F0's genTime as {!r}, the token says {}".format(f0.get("gen_time_utc"), facts["F0"].gen_time))
        _require(facts["F0"].gen_time < facts["F1"].gen_time, "the F0 token is not earlier than the F1 token")
        for e in self.chronology:
            if not e.artifact:
                continue
            raw = preserved[e.artifact]
            for d in e.cites:
                _require(d.encode("ascii") in raw, "event {}: {} does not cite {}".format(e.id, e.artifact, d[:12]))
            for d in e.must_not_cite:
                _require(d.encode("ascii") not in raw, "event {}: {} cites {} after all".format(e.id, e.artifact, d[:12]))
        return facts

    def verify_claims(self, preserved: dict, docs: dict, repository_root) -> dict:
        """STAGE 4 -- every claim's value is read again from its source: the freeze pointers, the F1-sealed artifact's pointers, or
        the exact phrase in the merged report. Returns claim id -> value."""
        root = Path(repository_root)
        out = {}
        for c in self.claims:
            if c.source == "report":
                text = root.joinpath(*PurePosixPath(c.location).parts).read_text(encoding="utf-8")
                _require(c.phrase in text, "claim {}: the phrase is not in {}".format(c.id, c.location))
                out[c.id] = c.value
                continue
            doc = docs[c.location] if c.source == "freeze" else _load_freeze(preserved[c.location], c.location)
            total = 0
            for p in c.pointers:
                v = _resolve(doc, p, "claim {}".format(c.id))
                _require(type(v) is int, "claim {}: {} is not an integer".format(c.id, p))
                total += v
            _require(total == c.value, "claim {}: the source gives {:,}, the record {:,}".format(c.id, total, c.value))
            out[c.id] = total
        return out

    def verify(self, repository_root) -> dict:
        """All four stages, in order. Returns a summary for the caller to report."""
        preserved = self.read_preserved(repository_root)
        docs = self.verify_inventory(preserved)
        facts = self.verify_chronology(preserved, docs)
        values = self.verify_claims(preserved, docs, repository_root)
        return {"published_files": len(preserved), "objects": len(self.objects),
                "withheld": sum(1 for o in self.objects if not o.published),
                "gen_time": {k: v.gen_time.isoformat() for k, v in facts.items()}, "claims": len(values)}
