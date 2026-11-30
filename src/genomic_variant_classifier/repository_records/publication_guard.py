"""The PUBLICATION GUARD: inspect the Git objects that will become public, not the working directory that produced them.

Owner ruling 2026-11-29 (decision file SHA-256 4a2abac48aa7ec35d2c35cd82a350f09b5853b7a4ba12ad1e3acef0b59a8198c, section 4),
adopted 2026-11-30 with its reference `verify_public_tree`. A working-directory check cannot see what Git will publish: a text
conversion on commit, a symbolic link, an accidentally staged extra, a withheld object renamed to an innocuous filename, or -- the
case a final-tree check can never see -- a withheld object committed in commit 1 and deleted in commit 2, which a push publishes
anyway. So the guard reads Git:

    verify_public_tree         one revision's tree: every family path is an approved blob with the approved raw SHA-256 and
                               length; no withheld blob id appears ANYWHERE in the tree; the approved set is complete
    verify_commit_range        EVERY commit from base (exclusive) to head: the same, with completeness required at head only
    withheld_objects_present   the whole object store (`git cat-file --batch-all-objects`): a withheld blob that was ever
                               written, reachable or not, would leave with a careless push of the wrong ref
    scan_new_blobs             every blob new in base..head: the header-name markers of the withheld captures, plainly and in
                               base64 at all three alignments, and -- where the caller holds the originals -- any exact
                               withheld value and any run of 64 or more bytes shared with the withheld part of an original
                               that was not already public in base's tree

Withheld blob ids are computed from the originals with `git hash-object --no-filters` WITHOUT `-w` (or `git_blob_sha1`, which
gives the same identifier for the SHA-1 object format and is checked against Git in the tests), so computing them writes nothing.

The markers are stored as hexadecimal so that this module's own source -- itself a new blob -- does not contain them.

WHAT A PASS MEANS (owner ruling 2026-11-30): the declared detectors above found nothing and every byte comparison held. That
complements, and does not replace, the human reading of every published artifact; no detector can prove the absence of every
possible representation of sensitive content, and this module is deliberately not a general-purpose secret scanner.

Author: Monzia Moodie
"""
from __future__ import annotations

import base64
import hashlib
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .roles import RecordsOntologyError

logger = logging.getLogger(__name__)

__all__ = ["PublicationGuardError", "PublicObject", "WITHHELD_HEADER_MARKERS", "git_blob_sha1", "verify_public_tree",
           "verify_commit_range", "withheld_objects_present", "marker_forms", "scan_new_blobs"]

#: Header names that occur in the two withheld GitHub creation responses and nowhere in the published family (MEASURED
#: 2026-11-30 over every candidate file). Hexadecimal of the ASCII names; `marker_forms` adds the lower-case and base64 forms.
WITHHELD_HEADER_MARKERS = tuple(bytes.fromhex(h) for h in (
    "582d4f617574682d53636f706573",                     # the token-scopes header
    "582d4f617574682d436c69656e742d4964",               # the OAuth client identifier header
    "582d41636365707465642d4f617574682d53636f706573",   # the accepted-scopes header
))


class PublicationGuardError(RecordsOntologyError):
    """A Git object that would become public is not an approved object."""


def _require(condition, message):
    if not condition:
        raise PublicationGuardError(message)


@dataclass(frozen=True)
class PublicObject:
    sha256: str
    size: int


def git_blob_sha1(data: bytes) -> str:
    """The Git blob id of `data` in the SHA-1 object format: SHA-1 over `blob <length>NUL<data>`."""
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def _git(repo, *args, stdin: bytes = None) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _require(result.returncode == 0, "git {} failed: {}".format(" ".join(args), result.stderr.decode("utf-8", "replace").strip()))
    return result.stdout


def _tree_entries(repo, revision: str):
    tree = _git(repo, "rev-parse", "--verify", "{}^{{tree}}".format(revision)).decode("ascii").strip()
    listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", tree)
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode("ascii").split()
        yield mode, kind, oid, raw_path.decode("utf-8", errors="surrogateescape")


def _blob(repo, oid: str) -> bytes:
    return _git(repo, "cat-file", "blob", oid)


def verify_public_tree(repo, revision: str, family: str, allowed: dict, withheld_git_oids, *, complete: bool = True) -> int:
    """The owner's reference, kept and extended: a symbolic link or any non-blob anywhere under `family` is refused, a withheld
    blob id anywhere in the tree is refused, and every family path must be an approved blob with the approved bytes. With
    `complete`, every approved path must be present. Returns the number of family blobs checked."""
    withheld = frozenset(withheld_git_oids)
    prefix = family.rstrip("/") + "/"
    seen = set()
    for mode, kind, oid, path in _tree_entries(repo, revision):
        _require(not (kind == "blob" and oid in withheld), "{}: withheld object present at {!r}".format(revision, path))
        if not path.startswith(prefix):
            continue
        _require(path in allowed, "{}: unapproved study-family path {!r}".format(revision, path))
        _require(kind == "blob" and mode == "100644", "{}: {!r} is a {} with mode {}, not a regular non-executable file".format(
            revision, path, kind, mode))
        data = _blob(repo, oid)
        expected = allowed[path]
        _require(len(data) == expected.size, "{}: {!r} is {} bytes, not {}".format(revision, path, len(data), expected.size))
        _require(hashlib.sha256(data).hexdigest() == expected.sha256, "{}: {!r} raw SHA-256 differs".format(revision, path))
        seen.add(path)
    if complete:
        missing = sorted(set(allowed) - seen)
        _require(not missing, "{}: approved paths missing: {}".format(revision, missing[:5]))
    return len(seen)


def verify_commit_range(repo, base: str, head: str, family: str, allowed: dict, withheld_git_oids) -> list:
    """Every commit in base..head (base exclusive), oldest first, through `verify_public_tree`; completeness at head only.
    Returns the commit ids checked. An empty range is refused: a guard that checked nothing must not report success."""
    commits = _git(repo, "rev-list", "--reverse", "{}..{}".format(base, head)).decode("ascii").split()
    _require(commits, "no commits in {}..{}".format(base, head))
    for c in commits:
        verify_public_tree(repo, c, family, allowed, withheld_git_oids, complete=(c == commits[-1]))
    return commits


def withheld_objects_present(repo, withheld_git_oids) -> list:
    """The withheld blob ids that exist ANYWHERE in the object store, reachable or not."""
    listing = _git(repo, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)").decode("ascii").split()
    return sorted(set(listing) & set(withheld_git_oids))


def marker_forms(markers=WITHHELD_HEADER_MARKERS) -> tuple:
    """Each marker as written, in lower case, and its base64 text at all three byte alignments (the characters that depend on
    nothing but the marker: the first group when it contains a preceding byte, and the trailing partial group, are dropped)."""
    out = set()
    for m in markers:
        for form in (m, m.lower()):
            out.add(form)
            for k in range(3):
                enc = base64.b64encode(b"\0" * k + form)
                stable = enc[4 if k else 0: 4 * ((k + len(form)) // 3)]
                if len(stable) >= 12:
                    out.add(stable)
    return tuple(sorted(out))


def _blobs_of_tree(repo, revision: str):
    """Every blob of a revision's tree, read through one `git cat-file --batch` process."""
    oids = sorted({oid for _mode, kind, oid, _path in _tree_entries(repo, revision) if kind == "blob"})
    if not oids:
        return
    proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for oid in oids:
            proc.stdin.write(oid.encode("ascii") + b"\n")
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            _require(len(header) == 3 and header[1] == b"blob", "git cat-file --batch: unexpected header {!r}".format(header))
            data = proc.stdout.read(int(header[2]))
            proc.stdout.read(1)
            yield data
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.wait()


def scan_new_blobs(repo, base: str, head: str, *, originals=(), secrets=(), public=(), markers=WITHHELD_HEADER_MARKERS) -> dict:
    """Every blob reachable from head but not from base. Refuses a blob that holds a marker form, an exact `secret` (any byte
    string of at least 16 bytes the caller derives at run time from a withheld original and never stores), or a run of 64 or
    more bytes shared with an `original` -- unless that whole run was already public in base's tree, or lies inside one of the
    caller's `public` byte strings (each a reviewed public value, such as the address of the issue a capture created). Pass only
    the withheld PART of an original (an HTTP capture's header block, not the resource it returned). Returns {"blobs",
    "windows", "public_runs": [(path, the shared run as text)]} so that every exemption is itself reviewable."""
    forms = marker_forms(markers)
    for x in secrets:
        _require(type(x) is bytes and len(x) >= 16, "a secret must be bytes of at least 16")
    for p in public:
        _require(type(p) is bytes and p, "a public value must be non-empty bytes")
    windows = set()
    for data in originals:
        _require(type(data) is bytes and len(data) >= 64, "an original must be bytes of at least 64")
        windows.update(data[i:i + 64] for i in range(len(data) - 63))
    listing = _git(repo, "rev-list", "--objects", head, "--not", base).decode("utf-8", "surrogateescape").splitlines()
    paths = {}
    for line in listing:
        oid, _, path = line.partition(" ")
        paths.setdefault(oid, path)
    _require(paths, "no new objects in {}..{}: nothing was scanned".format(base, head))
    kinds = _git(repo, "cat-file", "--batch-check=%(objectname) %(objecttype)",
                 stdin=("\n".join(paths) + "\n").encode("ascii")).decode("ascii").split("\n")
    blobs, runs = 0, []
    for line in kinds:
        if not line:
            continue
        oid, kind = line.split()
        if kind != "blob":
            continue
        data = _blob(repo, oid)
        blobs += 1
        for f in forms:
            _require(f not in data, "blob {} ({}) holds a withheld header marker".format(oid[:12], paths[oid]))
        for x in secrets:
            _require(x not in data and x.lower() not in data.lower(), "blob {} ({}) holds a withheld value".format(oid[:12], paths[oid]))
        if windows:
            i, n = 0, len(data)
            while i <= n - 64:
                if data[i:i + 64] in windows:
                    j = i
                    while j + 1 <= n - 64 and data[j + 1:j + 65] in windows:
                        j += 1
                    runs.append((oid, paths[oid], i, data[i:j + 64]))
                    i = j + 64
                else:
                    i += 1
    exempt = []
    if runs:
        pending = {r[3] for r in runs if not any(r[3] in p for p in public)}
        for data in _blobs_of_tree(repo, base):
            pending = {r for r in pending if r not in data}
            if not pending:
                break
        for oid, path, offset, run in runs:
            _require(run not in pending, "blob {} ({}) shares {} bytes with a withheld original at offset {}, and they were not public "
                     "before".format(oid[:12], path, len(run), offset))
            exempt.append((path, run.decode("utf-8", "replace")))
    _require(blobs > 0, "no new blobs in {}..{}: nothing was scanned".format(base, head))
    return {"blobs": blobs, "windows": len(windows), "public_runs": exempt}
