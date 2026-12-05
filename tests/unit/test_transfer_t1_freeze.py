"""The T1 protocol freeze of study GVC-AM-NSR-TRANSFER-2612 is published byte for byte (owner ruling 2026-12-04, option (a)).

`studies/GVC-AM-NSR-TRANSFER-2612/T1/` holds the frozen manifest BESIDE the package folder `GVC_T1_package_20261203/`, under
its original name, because the owner's verifier `check_t1.py` requires both the folder name the manifest states and exact
membership beneath it (flattening breaks the first; a manifest inside the package would be a 27th member).

The manifest is anchored (FreeTSA RFC 3161 (Request for Comments 3161) reply SHA-256 37d14bad..., genTime 2026-12-04T06:25:39Z;
issue #88 comment 7403446567; independently verified, Downloads\\GVC_T1_verification_20261204). Its SHA-256 is pinned HERE,
independently of the manifest: a test reading every expected digest from an unpinned manifest would accept a coordinated edit
of a member and the manifest. The pin can itself be edited, so the external anchor stays the authority for what was frozen.

Two tests:
* the CHECKOUT: the manifest's size and SHA-256, its identity fields, exact membership (no extra file, no link, no cache) and
  every member's SHA-256 -- standard library only, so it runs without Git metadata;
* the INDEX (what a commit publishes): every path under T1 is an ordinary file (mode 100644) whose Git blob is the checkout's
  bytes, and the subtree those entries form has the identity computed from the anchored bytes before any commit existed
  (STUDY-FREEZE-T1-TREE-1). A mode change or a blob the checkout does not hold is a different published object, which the
  first test cannot see.

The synthetic controls (73 tests) and the mutation check (35 of 35) belong to the frozen package's own evidence: they run in a
disposable copy under the declared interpreter, never in place (an exact-membership test must refuse a `__pycache__` written
into the freeze). Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
STUDY = "GVC-AM-NSR-TRANSFER-2612"
FREEZE_PATH = f"studies/{STUDY}/T1"
FREEZE = REPO / "studies" / STUDY / "T1"
MANIFEST_NAME = f"T1_{STUDY}.json"
PACKAGE_NAME = "GVC_T1_package_20261203"
MANIFEST_SHA256 = (
    "2c04079ef0b8c538c2d9f1569dc46459"
    "d4aac26bc16391c34b2d1e20b6bc014f"
)
#: Git's identity of the T1 subtree: every file mode 100644, blobs of the anchored bytes. Computed from the anchored package by a
#: pure-Python tree builder and by `git write-tree --prefix` (both cbd8a97c...), before the commit existed.
T1_TREE = "cbd8a97cfb6d2cb96c56a51e8d50053078cb116d"


def test_transfer_t1_freeze_matches_its_recorded_digest():
    assert {p.name for p in FREEZE.iterdir()} == {MANIFEST_NAME, PACKAGE_NAME}

    manifest_path = FREEZE / MANIFEST_NAME
    package = FREEZE / PACKAGE_NAME
    assert manifest_path.is_file() and not manifest_path.is_symlink()
    assert package.is_dir() and not package.is_symlink()

    raw = manifest_path.read_bytes()
    assert len(raw) == 11_171
    assert hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256

    manifest = json.loads(raw)
    assert (manifest["study"], manifest["freeze"], manifest["kind"]) == (
        STUDY, "T1", "protocol"
    )
    assert manifest["package"]["folder"] == PACKAGE_NAME
    expected = manifest["package"]["members"]
    assert len(expected) == 26

    actual = {}
    for path in package.rglob("*"):
        relative = path.relative_to(package).as_posix()
        assert not path.is_symlink(), f"unexpected symbolic link: {relative}"
        if path.is_dir():
            continue
        assert path.is_file(), f"unexpected filesystem entry: {relative}"
        with path.open("rb") as stream:
            actual[relative] = hashlib.file_digest(stream, "sha256").hexdigest()

    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    assert not missing and not extra, {"missing": missing, "extra": extra}

    changed = sorted(name for name in expected if actual[name] != expected[name])
    assert not changed, {"changed": changed}


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(("git", "-C", str(REPO)) + args, capture_output=True, timeout=120)


_HAS_GIT = (REPO / ".git").exists() and _git("rev-parse", "--git-dir").returncode == 0


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def _tree_id(entries: dict) -> str:
    """Git's tree object: entries in Git's order (a directory compares as if its name ended in "/")."""
    def key(item):
        name, (mode, _) = item
        return name.encode() + (b"/" if mode == "40000" else b"")
    body = b"".join(f"{mode} {name}".encode() + b"\x00" + bytes.fromhex(oid)
                    for name, (mode, oid) in sorted(entries.items(), key=key))
    return hashlib.sha1(b"tree %d\x00" % len(body) + body).hexdigest()


def _subtree(index: dict, prefix: str) -> str:
    entries = {}
    for path, oid in index.items():
        if path.startswith(prefix):
            head, sep, _ = path[len(prefix):].partition("/")
            entries[head] = ("40000", None) if sep else ("100644", oid)
    for name, (mode, _) in list(entries.items()):
        if mode == "40000":
            entries[name] = ("40000", _subtree(index, prefix + name + "/"))
    return _tree_id(entries)


@pytest.mark.skipif(not _HAS_GIT, reason=f"{REPO} is not a git working tree; there is no index to read")
def test_the_index_publishes_exactly_the_anchored_bytes_as_the_predicted_tree():
    out = _git("ls-files", "-s", "-z", "--", FREEZE_PATH)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    index = {}
    for entry in filter(None, out.stdout.split(b"\0")):
        header, _, raw_path = entry.partition(b"\t")
        mode, oid, stage = header.decode("ascii").split()
        path = raw_path.decode("utf-8")
        assert (mode, stage) == ("100644", "0"), f"{path}: mode {mode}, stage {stage}"
        relative = path[len(FREEZE_PATH) + 1:]
        assert path.startswith(FREEZE_PATH + "/") and relative not in index, path
        index[relative] = oid
    manifest = json.loads((FREEZE / MANIFEST_NAME).read_bytes())
    assert sorted(index) == sorted([MANIFEST_NAME] + [f"{PACKAGE_NAME}/{m}" for m in manifest["package"]["members"]])
    differs = sorted(p for p, oid in index.items() if _blob_id((FREEZE / p).read_bytes()) != oid)
    assert not differs, {"index blob is not the checkout's bytes": differs}
    assert _subtree(index, "") == T1_TREE
