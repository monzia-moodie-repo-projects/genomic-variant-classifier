"""The COMMITTED evidence record of the census study GVC-AM-NSR-CENSUS-1130 (freeze C0), and the decisive tests of its profile.

Owner decision 2026-12-02 (Delivery 1) names four release tests that must be decisive, each a specific way the new record could
make a false claim:

    1 removing deviation C0-D1 while retaining the result it produced must fail
    2 substituting the parent's 51,329 support losses for the census's 49,183 no_source_row observations must fail
    3 exchanging a positive-control count with a population count must fail even though the grand total survives
    4 the original F0/F1 record must still reject a missing F1 commitment

Plus the method claim, live: the frozen census tests run, as subprocesses from a temporary copy, under the frozen reconcile.py AND
under C0-D1 -- the equivalence the record asserts is re-measured on every run, not read from a file.

Author: Monzia Moodie
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from genomic_variant_classifier.repository_records import preregistered_census as pc
from genomic_variant_classifier.repository_records import preregistered_study as ps
from genomic_variant_classifier.repository_records.path_budget import budget_violations
from genomic_variant_classifier.repository_records.publication_guard import (
    WITHHELD_HEADER_MARKERS, PublicObject, marker_forms, verify_public_tree, withheld_objects_present)
from genomic_variant_classifier.repository_hygiene.child_output import report as child_report
from genomic_variant_classifier.deps.wmi_containment import verification_child_argv

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT.joinpath(*ps.family_root().parts)
RECORD = "REC-2cb5d60494664529ab711816d589d1a4"
PARENT = "REC-61d096aaf39043cda3a450d1a5ee1251"
PINNED_SHA256 = "5c7d93d0c9ce5cca32d083fd1545c9eb301e2bba762da8f57e54bb91143fd748"
ART = FAMILY / RECORD / "artifacts"
GUIDE = ROOT / "docs/measurements/MEASUREMENT_2026-12-02_no-source-row-census-evidence-record-reader-guide.md"


def _load() -> pc.CensusStudyRecord:
    return pc.parse_study_record((FAMILY / RECORD / "manifest.json").read_bytes())


def test_the_manifest_is_exactly_the_reviewed_bytes_and_dispatches_to_the_census_profile():
    raw = (FAMILY / RECORD / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINNED_SHA256
    record = pc.parse_study_record(raw)
    assert type(record) is pc.CensusStudyRecord and record.render() == raw and record.study == "GVC-AM-NSR-CENSUS-1130"
    assert json.loads(raw)["inventory_preregistered"] is False
    assert sorted(p.name for p in (FAMILY / RECORD).iterdir()) == ["artifacts", "manifest.json"]
    parent = pc.parse_study_record((FAMILY / PARENT / "manifest.json").read_bytes())
    assert type(parent) is ps.PreregisteredStudyRecord


def test_all_five_stages_verify_from_the_repository_alone():
    assert _load().verify(ROOT) == {
        "published_files": 47, "objects": 68, "withheld": 6, "family": 17, "deleted": 2, "deviations": ["C0-D1"],
        "records_sha256": "2783cc90db8141002f60d523e2939ea91bfad009c7b841ea04227f36130179cc",
        "gen_time": "2026-11-30T16:46:43+00:00", "claims": 45}


def test_execution_and_publication_are_dated_separately():
    record = _load()
    assert record.executed_on == "2026-11-30" and record.as_of[:10] >= "2026-12-02"


def test_the_denominator_table_is_the_owners():
    ratios = {r.id: r.display for r in _load().ratios}
    assert ratios == {"explanatory_fraction": "99.97357%", "absence_burden": "25.95176%", "counterpart_burden": "25.94490%",
                      "other_gene_share": "0.59980%", "other_gene_burden": "0.15566%", "loss_coverage": "95.81913%"}
    claims = {c.id: c.value for c in _load().claims}
    assert claims["parent_lost"] - claims["pop"] == 2146      # the parent support losses that belong to other reasons


def test_every_object_c0_names_has_one_disposition_across_the_family():
    record = _load()
    routes = {(o.route, o.disclosure.value) for o in record.objects}
    assert {r for r, _ in routes} == {"repository", "custody", "family"}
    assert all(o.reference == PARENT for o in record.objects if o.route == "family")
    c0 = json.loads((ART / "freezes/C0_GVC-AM-NSR-CENSUS-1130.json").read_bytes())
    assert len(ps.freeze_digest_pointers(c0, "C0")) == sum(len(o.named_by) for o in record.objects) == 32


def test_the_deleted_intermediates_state_only_their_recorded_identity():
    deleted = {x.id: x for x in _load().deleted}
    assert deleted["b_reference_database"].sha256 == "" and deleted["b_reference_database"].digest_prefix == "3ad70d8a"
    assert deleted["records_b"].sha256 == "2783cc90db8141002f60d523e2939ea91bfad009c7b841ea04227f36130179cc"
    with pytest.raises(ps.PreregisteredStudyError, match="exactly one of a full digest or a recorded prefix"):
        dataclasses.replace(deleted["records_b"], digest_prefix="2783cc90")


def test_nothing_published_holds_a_withheld_header_marker_and_every_path_fits_the_budget():
    forms = marker_forms()
    for p in ART.rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            assert not any(f in data for f in forms), p
            assert b"PRIVATE KEY" not in data, p
    assert not any(m in (FAMILY / RECORD / "manifest.json").read_bytes() for m in WITHHELD_HEADER_MARKERS)
    assert not list(ART.rglob("*.http"))
    paths = list(_load().published_paths()) + [(ps.family_root() / RECORD / "manifest.json").as_posix()]
    assert all(budget_violations(p) == [] for p in paths)


def test_no_record_file_is_ignored():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git or a work tree is not available here")
    paths = [(ps.family_root() / RECORD / "manifest.json").as_posix()] + sorted(_load().published_paths())
    out = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=ROOT,
                         input=("\0".join(paths + ["probe_not_evidence.log"]) + "\0").encode("utf-8"), capture_output=True)
    assert out.returncode in (0, 1), out.stderr.decode("utf-8", "replace")
    assert [x for x in out.stdout.decode("utf-8").split("\0") if x] == ["probe_not_evidence.log"]


def _head_has_the_record() -> bool:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        return False
    out = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "--name-only", "HEAD", str(ps.family_root() / RECORD)],
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() != ""


@pytest.mark.skipif(not _head_has_the_record(),
                    reason="not a git checkout whose HEAD holds the census record (it is checked before commit by the installer)")
def test_this_repositorys_head_publishes_exactly_the_census_record_and_no_withheld_blob():
    manifest_rel = (ps.family_root() / RECORD / "manifest.json").as_posix()
    record = _load()
    allowed = {p: PublicObject(o.sha256, o.size) for p, o in record.published_paths().items()}
    raw = (ROOT / manifest_rel).read_bytes()
    allowed[manifest_rel] = PublicObject(hashlib.sha256(raw).hexdigest(), len(raw))
    withheld = {o.git_blob_sha1 for o in record.objects if o.git_blob_sha1}
    assert len(withheld) == 6
    assert verify_public_tree(ROOT, "HEAD", (ps.family_root() / RECORD).as_posix(), allowed, withheld) == len(allowed)
    assert withheld_objects_present(ROOT, withheld) == []


# ------------------------------------------------------------------ the four decisive tests

def test_decisive_1_removing_c0_d1_while_retaining_its_result_is_refused():
    record = _load()
    with pytest.raises(ps.PreregisteredStudyError, match="not the frozen program and is declared by 0 deviation"):
        dataclasses.replace(record, deviations=())
    # the other way to drop it: claim the frozen program produced the result. The record then constructs, and verification refuses:
    # the merged report, written with the result, quotes the full digest of C0-D1 and only a prefix of the frozen program.
    swapped = dataclasses.replace(record, deviations=(), reconciliation=dict(record.reconciliation,
                                                                             program_used=record.reconciliation["frozen_program"]))
    preserved = swapped.read_preserved(ROOT)
    c0 = swapped.verify_inventory(preserved, ROOT)
    with pytest.raises(ps.PreregisteredStudyError, match="does not quote the full digest of .*package/reconcile.py"):
        swapped.verify_execution(preserved, c0, ROOT)
    # and a manifest without the part does not parse at all
    doc = json.loads((FAMILY / RECORD / "manifest.json").read_bytes())
    del doc["deviations"]
    with pytest.raises(ps.PreregisteredStudyError, match="missing"):
        pc.parse_study_record((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("ascii"))


def test_decisive_2_substituting_the_parents_51329_losses_for_the_49183_is_refused_by_population():
    record = _load()
    claims = {c.id: c for c in record.claims}
    explanatory = [r for r in record.ratios if r.id == "explanatory_fraction"][0]
    assert ps.evaluate_ratios([explanatory], claims) == []
    swapped = dataclasses.replace(explanatory, denominator="parent_lost", display="95.79380%")
    failures = ps.evaluate_ratios([swapped], claims)
    assert failures and "denominator parent_lost counts" in failures[0] and "not the declared" in failures[0]
    assert claims["parent_lost"].value == 51329 and claims["pop"].value == 49183
    with pytest.raises(ps.PreregisteredStudyError, match="denominator parent_lost counts"):
        dataclasses.replace(record, ratios=tuple(swapped if r is explanatory else r for r in record.ratios))


def test_decisive_3_exchanging_a_control_count_with_the_population_keeps_the_total_and_breaks_the_population():
    record = _load()
    values = {c.id: c.value for c in record.claims}
    assert ps.evaluate_closures(record.closures, values) == []
    swapped = dict(values, pop=values["pc"], pc=values["pop"])
    failures = ps.evaluate_closures(record.closures, swapped)
    assert not any(f.startswith("closure records_are_units:") for f in failures)       # the grand total survives
    assert sorted(f.split(":")[0][len("closure "):] for f in failures) == [
        "controls_are_parent_bound", "dispositions", "frozen_pc", "frozen_pop", "population_is_parent_reason", "receipt_pc",
        "receipt_pop", "reconciled_population"]


def test_decisive_4_the_f0_f1_record_still_rejects_a_missing_f1_commitment():
    parent = ps.PreregisteredStudyRecord.parse((FAMILY / PARENT / "manifest.json").read_bytes())
    preserved = parent.read_preserved(ROOT)
    docs = parent.verify_inventory(preserved)
    for key in ("manifest_sha256", "tsq_sha256", "tsr_sha256", "root_der_sha256"):
        bad = dict(docs, F1=json.loads(json.dumps(docs["F1"])))
        del bad["F1"]["f0"][key]
        with pytest.raises(ps.PreregisteredStudyError, match="does not commit F0's {}".format(key)):
            parent.verify_chronology(preserved, bad)


def test_a_record_cannot_change_its_profile_by_relabelling_its_schema():
    parent = json.loads((FAMILY / PARENT / "manifest.json").read_bytes())
    parent["schema"] = pc.SCHEMA
    with pytest.raises(ps.PreregisteredStudyError, match="missing"):
        pc.parse_study_record((json.dumps(parent, indent=2, sort_keys=True) + "\n").encode("ascii"))
    census = json.loads((FAMILY / RECORD / "manifest.json").read_bytes())
    census["schema"] = ps.SCHEMA
    with pytest.raises(ps.PreregisteredStudyError, match="missing|undeclared"):
        pc.parse_study_record((json.dumps(census, indent=2, sort_keys=True) + "\n").encode("ascii"))
    with pytest.raises(ps.PreregisteredStudyError, match="unknown schema"):
        pc.parse_study_record(b'{"schema": "gvc.something-else"}')


def test_each_obligation_is_required_by_the_census_profile():
    record = _load()
    with pytest.raises(ps.PreregisteredStudyError, match="exactly A and B"):
        dataclasses.replace(record, implementations={"A": record.implementations["A"]})
    with pytest.raises(ps.PreregisteredStudyError, match="must be different programs"):
        dataclasses.replace(record, implementations=dict(record.implementations, B=dict(record.implementations["B"],
                                                         program=record.implementations["A"]["program"])))
    with pytest.raises(ps.PreregisteredStudyError, match="freeze"):
        dataclasses.replace(record, freeze={"manifest": record.freeze["manifest"]})


def test_a_family_object_must_agree_with_the_parents_entry():
    record = _load()
    family = [o for o in record.objects if o.route == "family"][0]
    wrong = dataclasses.replace(family, size=family.size + 1)
    changed = dataclasses.replace(record, objects=tuple(wrong if o is family else o for o in record.objects))
    with pytest.raises(ps.PreregisteredStudyError, match="size or disclosure differs from the parent's entry"):
        changed.verify_inventory(changed.read_preserved(ROOT), ROOT)


def test_a_deviation_whose_line_difference_is_misdeclared_is_refused():
    record = _load()
    d = record.deviations[0]
    assert (d.added_lines, d.removed_lines) == (4, 0)
    changed = dataclasses.replace(record, deviations=(dataclasses.replace(d, added_lines=2),))
    preserved = changed.read_preserved(ROOT)
    with pytest.raises(ps.PreregisteredStudyError, match=r"differ by \+4 -0 lines, not the declared \+2 -0"):
        changed.verify_execution(preserved, changed.verify_inventory(preserved, ROOT), ROOT)


def test_the_claims_table_in_the_reader_guide_is_rendered_from_the_record():
    text = GUIDE.read_text(encoding="utf-8")
    begin, end = "<!-- claims-table:begin -->\n", "<!-- claims-table:end -->"
    assert text.count(begin) == 1 and text.count(end) == 1
    assert text.split(begin)[1].split(end)[0] == pc.census_claims_table_markdown(_load())


# ------------------------------------------------------------------ the method claim, live

_SANDBOX = "/tmp/claude-0"
_FIXTURE_RECORD_LINE = ('RECORD = "/tmp/claude-0/s1x/main764/records/measurements/preregistered-studies/'
                        'REC-61d096aaf39043cda3a450d1a5ee1251"')
#: The parent's frozen Stage 2 fixture (which the census fixture imports) names three more paths of the analysis sandbox, each
#: read when the census world is built: revision 4's planner, the aj package and the A4 adjudication. The parent record publishes
#: each with the bytes the run needs -- the planner is the F1 planner its manifest verifies, and Stage 2 imports the other two
#: only after every module equals its own pin -- so the temporary copy points at those copies. Found 2026-12-03, when GitHub's
#: runner, which has no sandbox, failed both live runs (ModuleNotFoundError: locus_plan). The repository's bytes never change.
_PARENT_FIXTURE_LINES = (
    ('REV4 = "/tmp/claude-0/s1x/aq/rev4/GVC_shadow_comparison_v4"', "REV4 = {!r}", "revision4"),
    ('paths["aj_package_dir"] = "/tmp/claude-0/s1x/aj/pkg"', 'paths["aj_package_dir"] = {!r}', "crosswalk"),
    ('paths["adjudication"] = "/tmp/claude-0/s1x/an/a4/adjudication.py"', 'paths["adjudication"] = {!r}',
     "a4/adjudication.py"),
)


def _relocate(path: Path, line: str, replacement: str) -> None:
    """Replace `line`, asserted to occur exactly once, byte for byte (no newline translation on any platform)."""
    data = path.read_bytes()
    old, new = line.encode("utf-8"), replacement.encode("utf-8")
    assert data.count(old) == 1, (path, line)
    path.write_bytes(data.replace(old, new))


def _census_package(tmp: Path, reconcile: Path) -> Path:
    """A temporary copy of the frozen package with `reconcile` as reconcile.py, and of the parent's artifacts; the census
    fixture's sandbox path (its RECORD line) and the parent Stage 2 fixture's three (above), each asserted to occur exactly once,
    point at that copy. Nothing runs inside the repository."""
    pkg = tmp / "package"
    shutil.copytree(ART / "package", pkg)
    shutil.copyfile(reconcile, pkg / "reconcile.py")
    parent = tmp / "parent"
    shutil.copytree(FAMILY / PARENT / "artifacts", parent / "artifacts")       # Stage 2 reads its sibling genome/ folder too
    _relocate(pkg / "tests/census_fixture.py", _FIXTURE_RECORD_LINE, "RECORD = {!r}".format(str(parent)))
    for line, form, rel in _PARENT_FIXTURE_LINES:
        _relocate(parent / "artifacts/stage2/tests/fixture.py", line, form.format(str(parent / "artifacts" / rel)))
    return pkg


def _executed_by_the_live_run(pkg: Path) -> list:
    """Every file the live run executes: the census package and its tests, and the parent's Stage 2 fixture, Stage 2, the
    genome script, the planner, the aj package and the adjudication (measured from their imports; each imports only the
    standard library besides these)."""
    art = pkg.parent / "parent" / "artifacts"
    return (sorted(pkg.rglob("*.py")) + [art / "stage2/tests/fixture.py", art / "stage2/stage2.py",
                                          art / "genome/gvc_as_genome_bases.py", art / "revision4/locus_plan.py",
                                          art / "a4/adjudication.py"]
            + sorted((art / "crosswalk/gvc_stage2b_aj").glob("*.py")))


def test_the_live_runs_copy_names_no_sandbox_path_and_each_relocated_path_holds_the_bytes_the_run_requires(tmp_path):
    pkg = _census_package(tmp_path, ART / "package/reconcile.py")
    executed = _executed_by_the_live_run(pkg)
    assert len(executed) == 5 + 2 + 5 + 12            # the package's programs and tests; the parent's five files; the aj package
    # The relocations write paths under tmp_path (as repr() spells them); where tmp_path itself lies under the sandbox prefix (a
    # basetemp there), those must not count: the copy's own root is removed, in both spellings, before the prefix is looked for.
    own = (str(tmp_path), repr(str(tmp_path))[1:-1])
    def foreign(p: Path) -> bool:
        text = p.read_text(encoding="utf-8")
        for form in own:
            text = text.replace(form, "")
        return _SANDBOX in text
    assert [p for p in executed if foreign(p)] == []
    art = tmp_path / "parent" / "artifacts"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()                 # noqa: E731
    # the planner is the parent record's F1 planner, at the digest its manifest verifies
    planner = (ps.family_root() / PARENT / "artifacts/revision4/locus_plan.py").as_posix()
    entry = [o for o in json.loads((FAMILY / PARENT / "manifest.json").read_bytes())["objects"] if planner in o["paths"]]
    assert len(entry) == 1 and "F1:/stage1/planner/sha256" in entry[0]["named_by"]
    assert sha(art / "revision4/locus_plan.py") == entry[0]["sha256"]
    # the aj package and the adjudication are the bytes Stage 2's own pins require (read without executing Stage 2)
    tree = ast.parse((art / "stage2/stage2.py").read_text(encoding="utf-8"))
    pins = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            and [getattr(t, "id", None) for t in n.targets] == ["PRODUCTION_PINS"]]
    assert len(pins) == 1
    aj = art / "crosswalk/gvc_stage2b_aj"
    assert sorted(p.name for p in aj.glob("*.py")) == sorted(pins[0]["aj_modules"])
    assert {n: sha(aj / n) for n in pins[0]["aj_modules"]} == pins[0]["aj_modules"]
    assert sha(art / "a4/adjudication.py") == pins[0]["adjudication"]


#: Implementation B's frozen pipeline reads the product through `bash -c "gzip -dc | cut | mawk"`. These tools are not assumed on
#: Windows (a `bash` found there may be WSL's, which cannot read a Windows path), so the live runs execute where the gate runs
#: (Linux) and are SKIPPED on Windows with exactly this reason; the validation installer requires precisely that.
_POSIX_TOOLS = ("bash", "gzip", "cut", "mawk")
POSIX_REASON = "the frozen implementation B needs bash, gzip, cut and mawk: "
_MISSING = [t for t in _POSIX_TOOLS if shutil.which(t) is None]


@pytest.mark.skipif(os.name == "nt" or bool(_MISSING), reason=POSIX_REASON + (
    "not run on Windows (a bash found there may be WSL's)" if os.name == "nt" else "missing " + ", ".join(_MISSING)))
@pytest.mark.parametrize("program", ["package/reconcile.py", "deviation-c0-d1/reconcile.py"])
def test_the_frozen_census_tests_pass_under_the_frozen_program_and_under_c0_d1(tmp_path, program):
    pkg = _census_package(tmp_path, ART / program)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run(verification_child_argv("-m", "unittest", "discover", "-v", "-s", "tests", interpreter_flags=("-I",))[0], cwd=pkg, capture_output=True,
                         text=True, env=env)
    assert out.returncode == 0, child_report(out, "test_the_frozen_census_tests_pass_under_the_frozen_program_and_under_c0_d1")
    assert out.stderr.strip().splitlines()[-1] == "OK"
    assert "Ran 17 tests" in out.stderr
