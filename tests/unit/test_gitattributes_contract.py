"""The .gitattributes rules are a contract, not a convention.

GITATTRIBUTES-UNGATED-1
=======================
MEASURED 2026-08-19: .gitattributes carries 37 rule lines and a documented
near-corruption of a test fixture, and NO test asserted any of them. Delete
`*.py text eol=lf` and nothing failed.

WHY THIS MATTERS MORE FOR THE BINARY RULES
The file records the incident that produced them, on 2026-07-12:

    tests/fixtures/alphafold/AF-E7ENB7-F1-model_v4.cif was committed as a
    99,647-byte blob while the working copy was 101,171 bytes -- exactly 1,524
    carriage returns stripped, one per line.

Benign there, because the mmCIF parser is line-ending-agnostic. But the file
states the consequence plainly:

    had this fixture been genuinely binary (a parquet, an .npy),
    normalization would have SILENTLY CORRUPTED it rather than merely
    shortening it.

A .npy whose bytes git has "helpfully" rewritten does not fail loudly. It
loads, and the numbers are wrong.

WHY git check-attr AND NOT PARSING THE FILE
Parsing .gitattributes here would reproduce git's pattern semantics --
precedence, `**` matching, later rules overriding earlier -- which is a second
implementation of someone else's parser, and the parallel-vocabulary defect
this project keeps removing. `git check-attr` is GIT ANSWERING FOR ITSELF, so
these tests assert what git will actually do.

It also works on paths that DO NOT EXIST, which is the point: the guard
protects the next .npy someone adds, not only the fixtures present today.
MEASURED: 0 tracked .npy, .gz, .sqlite, .joblib, .pkl or .png files, and every
one of those rules still resolves.

THE INVARIANT IS ABOUT THE INDEX, NOT THE WORKING TREE
124 of 981 tracked Python files are CRLF in this Windows working tree, and that
is CORRECT -- `core.autocrlf=true` with `eol=lf` means LF in the repository and
native endings on checkout. WORKTREE-EOL-DRIFT-1 recorded this on 2026-08-11 as
"benign for commits; load-bearing for byte-exact tooling."

So the assertion is that nothing ENTERS the repository with carriage returns.
MEASURED 2026-08-19: 981 tracked .py files, 0 with CRLF in the committed blob.

Author: Monzia Moodie
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_ATTRIBUTES = _REPO / ".gitattributes"


def _git(*args) -> str:
    """Run git IN THE REPOSITORY THIS FILE BELONGS TO, never the caller's cwd.

    Measured 2026-08-19: run from a temporary directory, an earlier draft had
    37 of 38 cases fail loudly on the wrong _REPO -- which is correct -- while
    ONE passed, because it read `git ls-files` output that had inherited the
    shell's working directory. A test that passes wherever a clean repository
    happens to be current is not testing this repository.

    -C forces the directory, and check=False keeps a non-repository answerable
    rather than raising something unrelated to what is being asserted.
    """
    if not (_REPO / ".git").exists():
        return ""
    return subprocess.run(("git", "-C", str(_REPO)) + args, capture_output=True,
                          text=True, timeout=120).stdout


def _attrs(path: str) -> dict:
    """What GIT says the attributes are. The path need not exist."""
    out = _git("check-attr", "text", "eol", "binary", "--", path)
    found = {}
    for line in out.strip().splitlines():
        # Format: <path>: <attr>: <value>; the path may itself contain colons.
        parts = line.rsplit(": ", 2)
        if len(parts) == 3:
            found[parts[1]] = parts[2]
    return found


#: Every assertion here asks GIT. Without a working tree there is nothing to
#: ask, and a silent pass would be worse than a skip.
_HAS_GIT = (_REPO / ".git").exists() and bool(_git("rev-parse", "--git-dir").strip())
pytestmark = pytest.mark.skipif(
    not _HAS_GIT,
    reason="{} is not a git working tree; check-attr cannot answer".format(_REPO))


def test_the_repository_root_is_THIS_repository():
    """The anchor itself, asserted. If parents[2] ever stops naming the
    repository root, every other test in this file becomes a statement about
    some other directory -- and one of them would PASS."""
    assert (_REPO / ".git").exists(), _REPO
    assert _ATTRIBUTES.is_file(), _ATTRIBUTES
    assert (_REPO / "tests" / "unit").is_dir(), _REPO


# ---- text extensions resolve to LF --------------------------------------
@pytest.mark.parametrize("suffix", [
    ".py", ".json", ".yaml", ".yml", ".toml", ".md", ".txt", ".lock", ".sh",
])
def test_text_extensions_resolve_to_LF(suffix):
    """Source, configuration, documentation and shell scripts are LF in the
    repository regardless of the platform that wrote them."""
    a = _attrs("probe_gitattributes_contract" + suffix)
    assert a.get("text") == "set", (suffix, a)
    assert a.get("eol") == "lf", (suffix, a)


@pytest.mark.parametrize("suffix", [".ps1", ".bat", ".cmd"])
def test_windows_script_extensions_resolve_to_CRLF(suffix):
    """Windows-native scripts are checked out CRLF deliberately. cmd.exe and
    older PowerShell hosts are not reliably LF-tolerant."""
    a = _attrs("probe_gitattributes_contract" + suffix)
    assert a.get("text") == "set", (suffix, a)
    assert a.get("eol") == "crlf", (suffix, a)


# ---- binary extensions are NEVER normalised -----------------------------
@pytest.mark.parametrize("suffix", [
    ".gz", ".zip", ".sqlite", ".db", ".pkl", ".joblib", ".parquet", ".feather",
    ".npy", ".npz", ".png", ".jpg", ".jpeg", ".pdf",
])
def test_binary_extensions_are_never_normalised(suffix):
    """THE ONE THAT MATTERS.

    A text file git normalises is merely shortened. A BINARY file git
    normalises is silently corrupted -- it still loads, and the numbers are
    wrong. `binary` sets text=unset, which is what forbids the rewrite.
    """
    a = _attrs("probe_gitattributes_contract" + suffix)
    assert a.get("binary") == "set", (suffix, a)
    assert a.get("text") == "unset", (
        "{}: text is {!r}; git would normalise a binary payload"
        .format(suffix, a.get("text")))


# ---- the fixture overrides protect files not yet added ------------------
@pytest.mark.parametrize("suffix", [".parquet", ".npy", ".npz", ".gz", ".sqlite"])
def test_fixture_binaries_are_protected_on_NONEXISTENT_paths(suffix):
    """MEASURED 2026-08-19: 0 tracked .npy, .gz or .sqlite fixtures exist. The
    protection must therefore cover the NEXT one added, which is exactly what
    check-attr on a nonexistent path verifies.

    A NOTE ON WHAT THIS DOES NOT PROVE. The `tests/fixtures/**` overrides are
    REDUNDANT while the general `*.parquet binary` rules exist -- measured by
    building two repositories differing only in those lines and comparing
    git's answers, which were byte-identical for both a fixture path and a
    root-level one. Sabotage confirmed it: deleting the override changes
    nothing and no test can detect it, because there is nothing to detect.

    They are defence-in-depth, kept so that narrowing a general rule later does
    not silently unprotect the fixtures. This test asserts the PROTECTION,
    which is what matters; it deliberately does not claim the override line is
    load-bearing, because it is not.
    """
    probe = "tests/fixtures/not_yet_added/probe" + suffix
    assert not (_REPO / probe).exists(), "the probe path must NOT exist"
    a = _attrs(probe)
    assert a.get("binary") == "set", (probe, a)
    assert a.get("text") == "unset", (probe, a)


def test_the_alphafold_fixture_rule_survives():
    """The rule the 2026-07-12 incident produced. A .cif is text, but its
    line endings must be the canonical LF the European Bioinformatics
    Institute serves -- not whatever the download cache wrote on Windows."""
    a = _attrs("tests/fixtures/alphafold/probe.cif")
    assert a.get("text") == "set", a
    assert a.get("eol") == "lf", a


@pytest.mark.parametrize("path", [
    "tests/fixtures/uniprot/esm2_real_mode_BRCA1_TP53_PTEN.fasta",
    "tests/fixtures/not_yet_added/probe.fasta",
])
def test_fasta_fixtures_are_pinned_to_LF(path):
    """FASTA-FIXTURE-EOL-1 (2026-11-06). MEASURED before the rule: the UniProt fixture resolved to `text=auto`, and a clone under
    core.autocrlf=true (the owner's Windows configuration) wrote it with 49 carriage returns, which
    test_uniprot_sequence_fixture.py refuses. Today's fixture and the next one."""
    a = _attrs(path)
    assert a.get("text") == "set", (path, a)
    assert a.get("eol") == "lf", (path, a)


def test_the_extensionless_ratchet_file_is_pinned():
    """EXPECTED_SUITE_SIZE has no extension, so only `* text=auto` matched it
    -- and that means CRLF in a Windows working tree while every other
    governed text file is LF. Pinned 2026-07-18."""
    a = _attrs("tests/EXPECTED_SUITE_SIZE")
    assert a.get("text") == "set", a
    assert a.get("eol") == "lf", a


@pytest.mark.parametrize("path", [".gitattributes", ".gitignore"])
def test_repository_metadata_is_pinned_to_LF(path):
    a = _attrs(path)
    assert a.get("text") == "set", (path, a)
    assert a.get("eol") == "lf", (path, a)


# ---- and the invariant the rules exist to produce -----------------------
def test_no_tracked_python_file_has_CRLF_in_the_INDEX():
    """THE INVARIANT. Not that the working tree is LF -- MEASURED 2026-08-19,
    124 of 981 tracked .py files are CRLF here, and that is correct under
    core.autocrlf=true. The assertion is that nothing ENTERS the repository
    with carriage returns.

    Reads `git ls-files --eol`, which reports the index and working-tree
    endings side by side, rather than materialising 981 blobs.

    THE GUARDED STATE IS REACHABLE, not hypothetical. Measured 2026-08-19 in an
    isolated repository with `* -text`: a file written with carriage returns
    committed as `i/crlf`, and its blob carried them. Normalisation is what
    prevents that here, and normalisation is exactly what the rules configure.
    """
    out = _git("ls-files", "--eol", "--", "*.py")
    bad = []
    for line in out.strip().splitlines():
        # Format: i/<index-eol> w/<worktree-eol> attr/<attrs>\t<path>
        fields, _, path = line.partition("\t")
        index_eol = next((f[2:] for f in fields.split() if f.startswith("i/")), "")
        if index_eol not in ("lf", "none", ""):
            bad.append((path.strip(), index_eol))
    assert not bad, (
        "{} tracked Python file(s) are not LF in the index: {}"
        .format(len(bad), bad[:10]))


def test_the_attributes_file_itself_is_LF_and_ASCII():
    """A rules file that is itself inconsistent with its rules would be a poor
    advertisement for them."""
    raw = _ATTRIBUTES.read_bytes()
    assert raw.count(b"\r\n") == 0, "CRLF in .gitattributes"
    assert not any(b > 0x7F for b in raw), "non-ASCII in .gitattributes"


def test_every_rule_line_is_reachable_by_check_attr():
    """A rule that git does not honour is a comment with extra steps.

    Parses only the PATTERN column -- which is unambiguous -- and asks git
    whether any attribute resolves for a path matching it. Deliberately does
    NOT reimplement git's matching to predict WHICH attribute.
    """
    lines = _ATTRIBUTES.read_text(encoding="utf-8").splitlines()
    patterns = [l.split()[0] for l in lines
                if l.strip() and not l.strip().startswith("#")]
    assert len(patterns) >= 30, len(patterns)
    unreachable = []
    for pat in patterns:
        if pat == "*":
            continue                      # the text=auto default; always applies
        probe = pat.replace("**/", "not_yet_added/").replace("*", "probe")
        a = _attrs(probe)
        if not any(v not in ("unspecified", "") for v in a.values()):
            unreachable.append(pat)
    assert not unreachable, (
        "rule(s) for which git resolves NO attribute: {}".format(unreachable))


@pytest.mark.parametrize("path,expected", [
    ("docs/approvals/APPROVAL_2026-09-24_gnomad-4.1.1.json", "unset"),
    ("docs/approvals/APPROVAL_next_not_yet_added.json", "unset"),
    ("docs/approvals/nested/not_a_record.json", "set"),
])
def test_approval_records_are_byte_pinned_narrowly(path, expected):
    """APPROVAL-RECORDS-PINNED-1 (2026-09-26, owner ruling: narrow). The manifest selects each
    record by its full SHA-256, so git must never rewrite a record's bytes -- today's or the
    next one (a path that does not exist yet). Direct children only, matching the record-path
    rule, which refuses nested records anyway."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("configs/source_monitor_interpretation.json", "unset"),
    ("configs/some_other_config.json", "set"),
])
def test_the_interpretation_policy_is_byte_pinned_exactly(path, expected):
    """INTERPRETATION-POLICY-PINNED-1 (2026-09-29). The version-2 fingerprint binds the SHA-256 of the committed policy
    file while the producer hashes the checkout's bytes; git must never rewrite them. Exactly that one path."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("configs/source_monitor_deployment.json", "unset"),
    ("configs/another_deployment.json", "set"),
])
def test_the_deployment_configuration_is_byte_pinned_exactly(path, expected):
    """DEPLOYMENT-CONFIG-PINNED-1 (2026-10-01): its digest enters the effective verification policy. Exactly one path."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("records/verification/environment-qualification/artifact-inventory/REC-0123456789abcdef0123456789abcdef.json", "unset"),
    ("records/verification/environment-qualification/artifact-inventory/REC-next_not_yet_added.json", "unset"),
    ("records/verification/environment-qualification/artifact-inventory/index.json", "set"),
    ("records/verification/environment-qualification/artifact-inventory/nested/REC-x.json", "set"),
])
def test_artifact_inventory_records_are_byte_pinned_and_the_index_is_not(path, expected):
    """ARTIFACT-INVENTORY-RECORDS-PINNED-1 (2026-10-09). A record is permanent evidence bound by its SHA-256 (today's and the next
    one); the index is a replaceable projection derived from the records and stays normalised text. Direct children only, matching
    scan_records, which refuses anything else in the family directory."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("records/migrations/environment-qualification/lockfile/REC-0123456789abcdef0123456789abcdef/artifacts/candidate.lock", "unset"),
    ("records/migrations/environment-qualification/lockfile/REC-0123456789abcdef0123456789abcdef/artifacts/replay_plan.json", "unset"),
    ("records/migrations/environment-qualification/lockfile/REC-0123456789abcdef0123456789abcdef/manifest.json", "set"),
    ("renv.lock", "set"),
])
def test_migration_artifacts_are_byte_pinned_and_their_manifest_and_the_live_lockfile_are_not(path, expected):
    """MIGRATION-ARTIFACTS-PRESERVED-1 (2026-10-09). The preserved candidate lockfile is CRLF as renv wrote it, and `*.lock text
    eol=lf` would rewrite it on commit; the manifest is authored, and the live renv.lock is canonical LF text."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("records/verification/repository-history/branches/REC-9ccf9fa0863b447292230fe1130850b0.json", "unset"),
    ("records/verification/repository-history/branches/REC-next_not_yet_added.json", "unset"),
    ("records/verification/repository-history/branches/index.json", "set"),
    ("records/verification/repository-history/branches/nested/REC-x.json", "set"),
])
def test_branch_equivalence_records_are_byte_pinned_narrowly(path, expected):
    """BRANCH-EQUIVALENCE-RECORDS-PINNED-1 (2026-10-10). The record is re-derived from the owner's preserved bundle and compared BYTE
    for byte, and its SHA-256 is quoted; git must never rewrite it (today's record or the next). Direct children only."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/artifacts/f0-anchor/F0.tsr", "unset"),
    ("records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/artifacts/freezes/F1_GVC-SHADOW-RUN15-0606.json",
     "unset"),
    ("records/measurements/preregistered-studies/REC-next_not_yet_added/artifacts/stage2/tests/test_stage2.py", "unset"),
    ("records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/manifest.json", "set"),
    ("records/measurements/preregistered-studies/REC-2cb5d60494664529ab711816d589d1a4/artifacts/c0-anchor/C0.tsr", "unset"),
    ("records/measurements/preregistered-studies/REC-2cb5d60494664529ab711816d589d1a4/artifacts/freezes/C0_GVC-AM-NSR-CENSUS-1130.json",
     "unset"),
    ("records/measurements/preregistered-studies/REC-2cb5d60494664529ab711816d589d1a4/manifest.json", "set"),
    ("records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b/artifacts/r0-anchor/R0.tsr", "unset"),
    ("records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b/artifacts/outputs/run/report.json", "unset"),
    ("records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b/manifest.json", "set"),
    ("records/measurements/other-family/REC-x/artifacts/x.json", "set"),
])
def test_study_evidence_artifacts_are_byte_pinned_and_their_manifest_is_not(path, expected):
    """STUDY-EVIDENCE-PRESERVED-1 (2026-11-30). A time-stamp token signs the SHA-256 of a freeze's exact bytes; a freeze, request or
    reply git had rewritten would no longer verify. The manifest is authored text; another measurement family is not swept in."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("records/verification/source-monitor-transitions/REC-96b130258069485cae8896d7345753ed/artifacts/46797035982_verdict-attempt-1.zip",
     "unset"),
    ("records/verification/source-monitor-transitions/REC-96b130258069485cae8896d7345753ed/artifacts/issue27_comment_7333120067.md",
     "unset"),
    ("records/verification/source-monitor-transitions/REC-next_not_yet_added/artifacts/subject.json", "unset"),
    ("records/verification/source-monitor-transitions/REC-96b130258069485cae8896d7345753ed/manifest.json", "set"),
    ("records/verification/other-family/REC-x/artifacts/x.json", "set"),
])
def test_transition_evidence_is_byte_pinned_and_its_manifest_is_not(path, expected):
    """TRANSITION-EVIDENCE-PRESERVED-1 (2026-12-02). A receipt's checksum and a comment's byte-exact replay are the record's claim;
    git must never rewrite those bytes. The manifest is authored text; another verification family is not swept in."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))


@pytest.mark.parametrize("path,expected", [
    ("studies/GVC-AM-NSR-TRANSFER-2612/T1/T1_GVC-AM-NSR-TRANSFER-2612.json", "unset"),
    ("studies/GVC-AM-NSR-TRANSFER-2612/T1/GVC_T1_package_20261203/PROTOCOL.md", "unset"),
    ("studies/GVC-AM-NSR-TRANSFER-2612/T1/GVC_T1_package_20261203/t1_adapter.py", "unset"),
    ("studies/GVC-AM-NSR-TRANSFER-2612/T1/GVC_T1_package_20261203/tests/test_t1_report.py", "unset"),
    ("studies/GVC-AM-NSR-TRANSFER-2612/T2/not_yet_added.json", "set"),
    ("studies/ANOTHER-STUDY/T1/not_yet_added.py", "set"),
])
def test_the_t1_freeze_is_byte_pinned_narrowly(path, expected):
    """STUDY-FREEZE-PRESERVED-1 (2026-12-04, owner ruling on the T1 placement). A time-stamp token signs the T1 manifest's SHA-256
    and the manifest pins every member's, so git must never rewrite those bytes. Measured: every member is LF already, so deleting
    the rule changes no byte today and only this test can detect it. Narrow: another freeze or study is not swept in."""
    assert _attrs(path).get("text") == expected, (path, _attrs(path))
