"""Admission check for release approvals, read ONLY from Git objects at a commit.

Created 2026-09-26 (change A). Run by CI before the test suite, after fetching the
evidence commits (`--list-evidence-commits`) and the base commit. Read-only: it
never fetches, checks out, writes or pushes; Git 2.45+ is required.

EVERY RECORD, NOT ONLY THE ACTIVE ONE (2026-12-01, CI-EVIDENCE-FETCH-1). Until set ay
this listed and verified the evidence of the ACTIVE approvals only. When 4.1.2 superseded
4.1.1, the 4.1.1 record's evidence commit (38987f54) stopped being listed, so CI's shallow
checkout no longer fetched it: pull request #92's pytest jobs failed on both Python versions,
and on that same shallow checkout (refs/pull/92/merge, fetched as CI fetches) the two tests
that read the commit from real Git fail, while every full-history clone passes. The records are
append-only history; a superseded record's evidence must stay verifiable as long as the
record exists. Both the list and the verification now cover every record in docs/approvals.

For the commit checked (default HEAD):
  1. the manifest at that commit selects each active approval ({record, sha256});
  2. each selected record is read as a Git blob, hashed and parsed from the SAME
     bytes; target, scope and dates are validated (release_approval.parse_approval);
  3. every evidence item OF EVERY RECORD in docs/approvals (active and superseded) is
     verified from Git objects: commit/path membership, then size, SHA-256 and blob
     identifier -- never a working-tree file;
  4. the verifier's independent pin (request_verifier) must agree at runtime;
  5. with --base: the COMPLETE docs/approvals directory at the base must survive
     byte-for-byte (append-only), and a changed active approval must supersede
     the base's active approval.
Without --base, it says so: append-only was NOT evaluated.

Exit 0 admitted; 1 refused (the reason is printed).

Author: Monzia Moodie
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from genomic_variant_classifier.data import release_approval as ra  # noqa: E402
from genomic_variant_classifier.data.source_registry import SourceRegistry, SourceRegistryError  # noqa: E402

MANIFEST = "configs/data_manifest.yaml"
APPROVALS_DIR = "docs/approvals"


def _approvals_at(git, commit):
    """Complete docs/approvals snapshot at a commit: {path: bytes}. Every entry must be a
    regular blob -- a symlink or submodule there is refused, not skipped."""
    listing = git("ls-tree", "-r", "-z", commit, "--", APPROVALS_DIR)
    out = {}
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        header, path = entry.split(b"\t", 1)
        mode, kind, oid = header.split(b" ")
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            raise ra.PolicyError(f"{path.decode('utf-8', 'replace')}: not a regular file in {APPROVALS_DIR}")
        out[path.decode("utf-8")] = git("cat-file", "blob", oid.decode("ascii"))
    return out


def _records_at(git, commit):
    """Every record in docs/approvals at a commit, parsed from its Git blob: {path: Approval}. A file there that is not
    a valid approval record is refused (release_approval.parse_approval), not skipped."""
    return {path: ra.parse_approval(raw) for path, raw in sorted(_approvals_at(git, commit).items())}


def _evidence_commits(records):
    """The commits holding the evidence of EVERY record (active and superseded), sorted and unique."""
    return sorted({e.commit for a in records.values() for e in a.evidence})


def _verify_superseded(git, records, active_shas):
    """Verify, from Git objects, the evidence of every record that is not active; one line per record. Raises PolicyError."""
    lines = []
    for path, old in records.items():
        if old.record_sha256 in active_shas:
            continue
        for ref in old.evidence:
            ra.verify_git_evidence(ref, git)
        lines.append(f"VERIFIED  {path} (superseded): release {old.approved_release}, record {old.record_sha256}, "
                     f"{len(old.evidence)} evidence item(s) verified")
    return lines


def _registry_at(git, commit):
    _, raw = ra.read_blob_at(git, commit, MANIFEST, max_size=1024 * 1024)
    return SourceRegistry.from_text(raw.decode("utf-8"), f"{commit}:{MANIFEST}")


def _active(git, commit, registry):
    active = {}
    for ptr in registry.release_approvals:
        approval = ra.load_approval(ptr.target, ptr.record, ptr.sha256,
                                    lambda path: ra.read_blob_at(git, commit, path,
                                                                 max_size=ra.MAX_RECORD_BYTES)[1])
        active[ptr.target] = approval
    return active


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(_ROOT))
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--base", default=None, help="trusted base commit for the append-only check")
    parser.add_argument("--list-evidence-commits", action="store_true")
    args = parser.parse_args(argv)
    try:
        git = ra.git_reader(args.repo)
        commit = git("rev-parse", "--verify", args.commit + "^{commit}").strip().decode("ascii")
        registry = _registry_at(git, commit)
        active = _active(git, commit, registry)
        records = _records_at(git, commit)
        active_shas = {a.record_sha256 for a in active.values()}
        if not active_shas <= {a.record_sha256 for a in records.values()}:
            raise ra.PolicyError(f"an active approval is not a record in {APPROVALS_DIR} at {commit}")
        if args.list_evidence_commits:
            for c in _evidence_commits(records):
                print(c)
            return 0
        from genomic_variant_classifier.source_monitor import request_verifier as rv
        for target, approval in active.items():
            for ref in approval.evidence:
                ra.verify_git_evidence(ref, git)
            if target == rv.APPROVAL_TARGET:
                ra.require_verifier_pin(approval, target=rv.APPROVAL_TARGET,
                                        approved_release=rv.APPROVED_BASELINE,
                                        record_sha256=rv.APPROVED_RECORD_SHA256)
            print(f"ADMITTED  {target}: release {approval.approved_release}, scope {approval.scope}, "
                  f"record {approval.record_sha256}, {len(approval.evidence)} evidence item(s) verified")
        if rv.APPROVAL_TARGET not in active:
            raise ra.PolicyError(f"the manifest at {commit} selects no approval for {rv.APPROVAL_TARGET}")
        for line in _verify_superseded(git, records, active_shas):
            print(line)
        if args.base is None:
            print("APPEND-ONLY NOT EVALUATED: no --base given")
        else:
            base = git("rev-parse", "--verify", args.base + "^{commit}").strip().decode("ascii")
            before, after = _approvals_at(git, base), _approvals_at(git, commit)
            ra.require_append_only(before, after)
            base_active = _active(git, base, _registry_at(git, base))
            for target, previous in base_active.items():
                if target not in active:
                    raise ra.PolicyError(f"active approval for {target} removed relative to {base}")
                ra.require_successor(previous, active[target])
            print(f"APPEND-ONLY OK against {base}: {len(before)} existing record(s) unchanged, "
                  f"{len(set(after) - set(before))} added")
    except (ra.PolicyError, SourceRegistryError, UnicodeError, ValueError) as exc:
        print(f"REFUSED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
