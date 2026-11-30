"""The publication guard, on synthetic repositories with PLANTED offenders, and on this repository's own HEAD.

A guard that has only ever seen clean input has never been shown to see anything: every refusal below is exercised by an
offender it must find -- a withheld blob committed and then deleted, renamed, reachable from nothing, smuggled as a symbolic
link or an executable, or embedded as a fragment or as base64 at each alignment. Owner ruling 2026-11-29, section 4.

Author: Monzia Moodie
"""
from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from genomic_variant_classifier.repository_records.preregistered_study import PreregisteredStudyRecord, family_root
from genomic_variant_classifier.repository_records.publication_guard import (
    WITHHELD_HEADER_MARKERS, PublicationGuardError, PublicObject, git_blob_sha1, marker_forms, scan_new_blobs,
    verify_commit_range, verify_public_tree, withheld_objects_present)

ROOT = Path(__file__).resolve().parents[2]
RECORD = "REC-61d096aaf39043cda3a450d1a5ee1251"
FAMILY = "records/x/study"
SECRET = b"HTTP/1.1 201 Created\r\n" + WITHHELD_HEADER_MARKERS[0] + b": repo\r\n" + bytes(range(32, 127)) * 2
PUBLIC = b"a reviewed public artifact\n"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed here")


def _git(repo, *args, stdin=None):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.invalid", GIT_CONFIG_NOSYSTEM="1", HOME=str(repo))
    out = subprocess.run(["git", "-C", str(repo), *args], input=stdin, capture_output=True, env=env)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout.decode("utf-8", "replace").strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "core.autocrlf", "false")
    (r / "README").write_bytes(b"base\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "base")
    return r


def _commit(repo, files: dict, message="c", remove=()):
    for rel, data in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    for rel in remove:
        (repo / rel).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _allowed():
    return {FAMILY + "/artifacts/a.txt": PublicObject(hashlib.sha256(PUBLIC).hexdigest(), len(PUBLIC))}


def test_the_blob_id_is_gits_own_without_writing_an_object(repo):
    for data in (SECRET, PUBLIC, b"crlf\r\nline\r\n"):
        p = repo / "probe.bin"
        p.write_bytes(data)
        assert _git(repo, "hash-object", "--no-filters", str(p)) == git_blob_sha1(data)
        p.unlink()
    assert withheld_objects_present(repo, {git_blob_sha1(SECRET)}) == []


def test_a_clean_range_passes(repo):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {FAMILY + "/artifacts/a.txt": PUBLIC})
    assert verify_commit_range(repo, base, head, FAMILY, _allowed(), {git_blob_sha1(SECRET)}) == [head]
    assert scan_new_blobs(repo, base, head, originals=(SECRET,))["blobs"] == 1


def test_a_withheld_object_committed_then_deleted_is_found_in_the_earlier_commit(repo):
    base = _git(repo, "rev-parse", "HEAD")
    first = _commit(repo, {FAMILY + "/artifacts/a.txt": PUBLIC, "elsewhere/notes.bin": SECRET})
    head = _commit(repo, {}, remove=("elsewhere/notes.bin",))
    verify_public_tree(repo, head, FAMILY, _allowed(), {git_blob_sha1(SECRET)})            # the final tree alone looks clean
    with pytest.raises(PublicationGuardError, match="withheld object present"):
        verify_commit_range(repo, base, head, FAMILY, _allowed(), {git_blob_sha1(SECRET)})
    with pytest.raises(PublicationGuardError, match="withheld object present"):
        verify_public_tree(repo, first, FAMILY, _allowed(), {git_blob_sha1(SECRET)}, complete=False)


def test_a_renamed_withheld_object_and_an_unreachable_one_are_found(repo):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {FAMILY + "/artifacts/a.txt": PUBLIC, "docs/innocuous.txt": SECRET})
    with pytest.raises(PublicationGuardError, match="withheld object present at 'docs/innocuous.txt'"):
        verify_commit_range(repo, base, head, FAMILY, _allowed(), {git_blob_sha1(SECRET)})
    other = repo.parent / "other"
    other.mkdir()
    _git(other, "init", "-q")
    p = other / "x"
    p.write_bytes(SECRET)
    _git(other, "hash-object", "-w", str(p))
    assert withheld_objects_present(other, {git_blob_sha1(SECRET)}) == [git_blob_sha1(SECRET)]


def test_an_unapproved_path_a_symlink_an_executable_and_changed_bytes_are_refused(repo):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {FAMILY + "/artifacts/a.txt": PUBLIC, FAMILY + "/artifacts/extra.txt": b"x"})
    with pytest.raises(PublicationGuardError, match="unapproved study-family path"):
        verify_commit_range(repo, base, head, FAMILY, _allowed(), set())
    _git(repo, "reset", "-q", "--hard", base)
    head = _commit(repo, {FAMILY + "/artifacts/a.txt": PUBLIC + b"!"})
    with pytest.raises(PublicationGuardError, match="bytes, not"):
        verify_commit_range(repo, base, head, FAMILY, _allowed(), set())
    _git(repo, "reset", "-q", "--hard", base)
    _commit(repo, {FAMILY + "/artifacts/a.txt": PUBLIC})
    _git(repo, "update-index", "--chmod=+x", FAMILY + "/artifacts/a.txt")
    _git(repo, "commit", "-q", "-m", "x")
    with pytest.raises(PublicationGuardError, match="mode 100755"):
        verify_commit_range(repo, base, _git(repo, "rev-parse", "HEAD"), FAMILY, _allowed(), set())
    _git(repo, "reset", "-q", "--hard", base)
    blob = _git(repo, "hash-object", "-w", "--stdin", stdin=b"../../../etc/passwd")
    _git(repo, "update-index", "--add", "--cacheinfo", "120000,{},{}".format(blob, FAMILY + "/artifacts/a.txt"))
    _git(repo, "commit", "-q", "-m", "link")
    with pytest.raises(PublicationGuardError, match="mode 120000"):
        verify_commit_range(repo, base, _git(repo, "rev-parse", "HEAD"), FAMILY, _allowed(), set())


def test_an_incomplete_head_and_an_empty_range_are_refused(repo):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {"unrelated.txt": b"u"})
    with pytest.raises(PublicationGuardError, match="approved paths missing"):
        verify_commit_range(repo, base, head, FAMILY, _allowed(), set())
    with pytest.raises(PublicationGuardError, match="no commits"):
        verify_commit_range(repo, head, head, FAMILY, _allowed(), set())


@pytest.mark.parametrize("offset", [0, 1, 2])
@pytest.mark.parametrize("marker", range(len(WITHHELD_HEADER_MARKERS)))
def test_a_header_marker_is_found_plainly_lowercased_and_in_base64_at_every_alignment(repo, marker, offset):
    m = WITHHELD_HEADER_MARKERS[marker]
    for payload in (m, m.lower(), base64.b64encode(b"z" * offset + m + b": scope")):
        _git(repo, "reset", "-q", "--hard", "HEAD")
        base = _git(repo, "rev-parse", "HEAD")
        head = _commit(repo, {"docs/n{}.txt".format(offset): b"prefix " + payload + b" suffix"})
        with pytest.raises(PublicationGuardError, match="header marker"):
            scan_new_blobs(repo, base, head)
        _git(repo, "reset", "-q", "--hard", base)


def test_a_64_byte_fragment_of_an_original_is_found_and_63_bytes_are_not(repo):
    base = _git(repo, "rev-parse", "HEAD")
    fragment = SECRET[40:104]
    assert not any(f in fragment for f in marker_forms())
    head = _commit(repo, {"docs/embedded.txt": b"quoted: " + fragment + b"\n"})
    with pytest.raises(PublicationGuardError, match="shares 64 bytes with a withheld original"):
        scan_new_blobs(repo, base, head, originals=(SECRET,))
    other = bytes(range(256)) * 2                        # every original contributes its windows, whatever else is passed
    with pytest.raises(PublicationGuardError, match="shares 64 bytes with a withheld original"):
        scan_new_blobs(repo, base, head, originals=(SECRET, other), public=(b"an unrelated public value",))
    with pytest.raises(PublicationGuardError, match="shares 64 bytes with a withheld original"):
        scan_new_blobs(repo, base, head, originals=(other, SECRET), public=(b"x", b"y"))
    _git(repo, "reset", "-q", "--hard", base)
    head = _commit(repo, {"docs/embedded.txt": b"quoted: " + SECRET[40:103] + b"\n"})
    assert scan_new_blobs(repo, base, head, originals=(SECRET,))["blobs"] == 1


def test_a_run_that_was_already_public_in_base_is_not_a_disclosure_and_an_exact_secret_is(repo):
    shared = b"https://example.invalid/repos/owner/project/issues/88 is a public address of the issue"
    original = b"HTTP/2.0 201 Created\r\nLocation: " + shared + b"\r\n"
    _commit(repo, {"docs/already_public.md": b"see " + shared + b"\n"})
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {"docs/new.md": b"again " + shared + b"\n"})
    assert [p for p, _ in scan_new_blobs(repo, base, head, originals=(original,))["public_runs"]] == ["docs/new.md"]
    secret = b"0123456789abcdefSECRETVALUE"
    _git(repo, "reset", "-q", "--hard", base)
    head = _commit(repo, {"docs/new.md": b"id " + secret.lower() + b"\n"})
    with pytest.raises(PublicationGuardError, match="withheld value"):
        scan_new_blobs(repo, base, head, secrets=(secret,))


def test_the_markers_are_not_written_plainly_in_the_guards_own_source():
    source = (ROOT / "src/genomic_variant_classifier/repository_records/publication_guard.py").read_bytes()
    assert not any(f in source for f in marker_forms())


def _head_has_the_family() -> bool:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "--name-only", "HEAD", str(family_root() / RECORD)],
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() != ""


@pytest.mark.skipif(not (ROOT / ".git").exists() or not _head_has_the_family(),
                    reason="not a git checkout whose HEAD holds the evidence record (it is checked before commit by the installer)")
def test_this_repositorys_head_publishes_exactly_the_approved_family():
    manifest_rel = (family_root() / RECORD / "manifest.json").as_posix()
    record = PreregisteredStudyRecord.parse((ROOT / manifest_rel).read_bytes())
    allowed = {p: PublicObject(o.sha256, o.size) for p, o in record.published_paths().items()}
    raw = (ROOT / manifest_rel).read_bytes()
    allowed[manifest_rel] = PublicObject(hashlib.sha256(raw).hexdigest(), len(raw))
    withheld = {o.git_blob_sha1 for o in record.objects if o.git_blob_sha1}
    assert len(withheld) == 11
    assert verify_public_tree(ROOT, "HEAD", (family_root() / RECORD).as_posix(), allowed, withheld) == len(allowed)
    assert withheld_objects_present(ROOT, withheld) == []
