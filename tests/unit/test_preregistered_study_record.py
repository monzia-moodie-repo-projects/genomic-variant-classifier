"""The COMMITTED evidence record of study GVC-SHADOW-RUN15-0606 (freezes F0 and F1), and the three claims it lets a reader check.

    1 chronology   both RFC 3161 tokens verify offline; F1 commits F0; the digest-citation lattice holds
    2 method       the frozen sources resolve to the digests the freezes name; the frozen tests run, as subprocesses from a
                   temporary copy -- never imported, never on a production import path -- and revision 3's verifier ACCEPTS the
                   two counterexamples revision 4's refuses, exactly as RELEASE_CHECK_FAILURE_v3 records
    3 cohort       full replay needs controlled inputs: every object with a custody or upstream route is named with its digest

Plus the owner's negative controls for the claims table: moving one observation from conclusive to unresolved keeps coarse
retention and breaks the reason closure; substituting the all-nuclear denominator is refused by population, not by range.

Author: Monzia Moodie
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

import pytest

from genomic_variant_classifier.repository_records.classification import DisclosureClass
from genomic_variant_classifier.repository_records.path_budget import budget_violations
from genomic_variant_classifier.repository_records.preregistered_study import (
    ArchiveMember, Claim, Closure, PreregisteredStudyError, PreregisteredStudyRecord, StudyObject, claims_table_markdown, evaluate_closures,
    evaluate_ratios, family_root)
from genomic_variant_classifier.repository_records.publication_guard import WITHHELD_HEADER_MARKERS, marker_forms
from genomic_variant_classifier.repository_records.timestamp_token import TimestampTokenError
from genomic_variant_classifier.repository_hygiene.child_output import report as child_report
from genomic_variant_classifier.deps.wmi_containment import verification_child_argv

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT.joinpath(*family_root().parts)
RECORD = "REC-61d096aaf39043cda3a450d1a5ee1251"
#: the committed record by id -> SHA-256 of its manifest's exact bytes (a new study is a NEW record added here)
PINNED = {RECORD: "6625f2c367b409143f45563872278b4b8945294376d815c1662970d82586b23b",
          "REC-2cb5d60494664529ab711816d589d1a4": "5c7d93d0c9ce5cca32d083fd1545c9eb301e2bba762da8f57e54bb91143fd748",  # the census record (preregistered_census.py)
          "REC-ccd9ee0fc88942ccbbaecdd01977989b": "6ba7c54f8466152313099bd86f0477cecfd4f52f74dc0bc1d1cc88cc1bbeecb7"}  # the transfer record (preregistered_transfer.py)
ART = FAMILY / RECORD / "artifacts"
GUIDE = ROOT / "docs/measurements/MEASUREMENT_2026-11-30_run15-shadow-evidence-family-reader-guide.md"


def _load() -> PreregisteredStudyRecord:
    return PreregisteredStudyRecord.parse((FAMILY / RECORD / "manifest.json").read_bytes())


def test_the_family_holds_exactly_the_pinned_records():
    assert sorted(p.name for p in FAMILY.iterdir()) == sorted(PINNED)
    assert sorted(p.name for p in (FAMILY / RECORD).iterdir()) == ["artifacts", "manifest.json"]


def test_the_manifest_is_exactly_the_reviewed_bytes_and_round_trips():
    raw = (FAMILY / RECORD / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINNED[RECORD]
    record = PreregisteredStudyRecord.parse(raw)
    assert record.render() == raw and record.record_id.value == RECORD and record.study == "GVC-SHADOW-RUN15-0606"
    assert json.loads(raw)["inventory_preregistered"] is False


def test_all_four_stages_verify_from_the_repository_alone():
    summary = _load().verify(ROOT)
    assert summary == {"published_files": 148, "objects": 186, "withheld": 56, "claims": 63,
                       "gen_time": {"F0": "2026-11-29T05:46:54+00:00", "F1": "2026-11-29T12:23:39+00:00"}}


def test_every_object_the_freezes_name_has_one_disposition_and_one_route():
    record = _load()
    named = [o for o in record.objects if o.named_by]
    assert len(named) == 121
    routes = {(o.route, o.disclosure) for o in record.objects}
    assert routes == {("repository", DisclosureClass.PUBLIC_VERBATIM), ("custody", DisclosureClass.HASH_ONLY_PUBLIC),
                      ("upstream", DisclosureClass.HASH_ONLY_PUBLIC)}
    assert all(o.reason for o in record.objects if not o.published)
    assert {o.sealed_by for o in named} == {"F0", "F1"}
    dates = {o.dated for o in record.objects if not o.named_by}
    assert dates == {"2026-11-19", "2026-11-28", "2026-11-29"}
    revision3 = [o for o in record.objects if any("/artifacts/revision3/" in p for p in o.paths) and not o.named_by]
    assert len(revision3) == 5 and all(o.dated == "2026-11-28" for o in revision3)


def test_the_mane_acquisition_record_is_withheld_and_its_public_facts_are_inventoried():
    """Owner ruling 2026-11-30: the 2026-11-19 acquisition record stays hash-only (six private storage identifiers); the address
    and digests of every public NCBI file it acquired are published through the inventory, read from the record's bytes."""
    record = _load()
    acquisition = [o for o in record.objects if o.sha256.startswith("19b92c6e")]
    assert len(acquisition) == 1 and acquisition[0].route == "custody" and acquisition[0].size == 20104
    assert acquisition[0].named_by == ("F1:/inputs/mane_v1_5/acquire_records/GVC_mane15_acquire_20261119T093129Z.json",)
    ncbi = [o for o in record.objects if o.route == "upstream" and o.reference.startswith("https://ftp.ncbi.nlm.nih.gov/refseq/MANE/")]
    assert len(ncbi) == 7 and all(o.disclosure is DisclosureClass.HASH_ONLY_PUBLIC for o in ncbi)
    assert sum(1 for o in ncbi if o.dated == "2026-11-19") == 5


def test_the_two_github_creation_responses_are_withheld_with_digest_size_and_reason():
    record = _load()
    captures = [o for o in record.objects if o.role == "registration_capture" and not o.published]
    assert sorted((o.sha256[:8], o.size) for o in captures) == [("2dc5064a", 3937), ("fd4c2f48", 4800)]
    assert all(o.reason.startswith("authenticated HTTP transport metadata retained in owner custody") for o in captures)
    assert all(len(o.git_blob_sha1) == 40 for o in captures)
    assert not list(ART.rglob("*.http"))


def test_nothing_published_holds_a_withheld_header_marker_or_a_private_key():
    forms = marker_forms()
    for p in ART.rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            assert not any(f in data for f in forms), p
            assert b"PRIVATE KEY" not in data, p
    raw = (FAMILY / RECORD / "manifest.json").read_bytes()
    assert not any(m in raw for m in WITHHELD_HEADER_MARKERS)


def test_every_path_fits_the_repository_path_budget():
    paths = list(_load().published_paths()) + [(family_root() / RECORD / "manifest.json").as_posix()]
    assert all(budget_violations(p) == [] for p in paths), [budget_violations(p) for p in paths if budget_violations(p)]
    assert max(len(p) for p in paths) == 147


def test_no_record_file_is_ignored():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git or a work tree is not available here")
    paths = [(family_root() / RECORD / "manifest.json").as_posix()] + sorted(_load().published_paths())
    sentinel = "probe_not_evidence.log"
    out = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=ROOT,
                         input=("\0".join(paths + [sentinel]) + "\0").encode("utf-8"), capture_output=True)
    assert out.returncode in (0, 1), out.stderr.decode("utf-8", "replace")
    assert [x for x in out.stdout.decode("utf-8").split("\0") if x] == [sentinel]


# ------------------------------------------------------------------ claim 1: chronology

def test_the_digest_citation_lattice_states_what_it_cannot_bound():
    events = {e.id: e for e in _load().chronology}
    assert events["stage1"].lower_kind == "self_reported" and events["stage1"].must_not_cite
    assert events["stage2"].lower_kind == "citation" and events["f1"].lower_kind == "citation"
    assert events["score_pass"].lower_kind == "citation" and events["score_pass"].upper_kind == "registration"


def test_the_score_pass_verified_f1_before_its_first_score_bearing_read():
    lines = [json.loads(x) for x in (ART / "score-pass/attempts.jsonl").read_bytes().splitlines()]
    order = [x["event"] for x in lines]
    assert order.index("f1_verified") < order.index("first_score_bearing_access")
    f1 = hashlib.sha256((ART / "freezes/F1_GVC-SHADOW-RUN15-0606.json").read_bytes()).hexdigest()
    assert lines[order.index("f1_verified")]["f1_sha256"] == f1


def test_a_changed_root_copy_or_a_changed_f1_commitment_is_refused(tmp_path):
    record = _load()
    preserved = record.read_preserved(ROOT)
    docs = record.verify_inventory(preserved)
    bad = dict(docs)
    bad["F1"] = json.loads(json.dumps(docs["F1"]))
    bad["F1"]["f0"]["tsr_sha256"] = "0" * 64
    with pytest.raises(PreregisteredStudyError, match="does not commit F0's tsr_sha256"):
        record.verify_chronology(preserved, bad)
    swapped = dict(preserved)
    swapped[record.freezes["F0"]["tsr"]] = preserved[record.freezes["F1"]["tsr"]]
    with pytest.raises(TimestampTokenError):
        record.verify_chronology(swapped, docs)


# ------------------------------------------------------------------ claim 2: method

def _python(cwd: Path, *args) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["GVC_V50_GTF"] = str(cwd / "no-pinned-annotation-here.gtf.gz")
    kind, payload, *rest = args                       # "-m", "unittest", ...: every caller runs a module
    return subprocess.run(verification_child_argv(kind, payload, *rest, interpreter_flags=("-I", "-W", "error"))[0], cwd=cwd,
                          capture_output=True, text=True, env=env)


def _extract(zip_path: Path, dest: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    tops = sorted({PurePosixPath(n).parts[0] for n in zipfile.ZipFile(zip_path).namelist()})
    return dest / tops[0] if len(tops) == 1 and (dest / tops[0]).is_dir() else dest


def test_revision_4s_frozen_tests_pass_with_only_the_pinned_annotation_test_skipped(tmp_path):
    pkg = _extract(ART / "revision4/GVC_shadow_comparison_v4.zip", tmp_path)
    out = _python(pkg, "-m", "unittest", "discover", "-v")
    assert out.returncode == 0, child_report(out, "test_revision_4s_frozen_tests_pass_with_only_the_pinned_annotation_test_skipped")
    assert out.stderr.strip().splitlines()[-1] == "OK (skipped=1)"
    assert "test_pinned_v50_has_no_mitochondrial_mane_select_cds" in out.stderr and "skipped" in out.stderr


def test_revision_3s_verifier_accepts_exactly_the_two_counterexamples_revision_4s_refuses(tmp_path):
    """The negative control behind RELEASE_CHECK_FAILURE_v3.json: revision 4's release checks, run against revision 3's
    verifier, FAIL on the two counterexamples the failure record lists as ACCEPTED and pass on the other release checks."""
    v3 = _extract(ART / "revision3/GVC_shadow_comparison_v3.zip", tmp_path / "v3")
    v4 = _extract(ART / "revision4/GVC_shadow_comparison_v4.zip", tmp_path / "v4")
    for name in ("test_revision4.py", "test_verifier.py", "interaction_oracle.py"):
        shutil.copyfile(v4 / name, v3 / name)
    out = _python(v3, "-m", "unittest", "discover", "-v", "-p", "test_revision4.py")
    results = dict(line.split(" ... ") for line in out.stderr.splitlines() if " ... " in line)
    status = {k.split(" ")[0]: v for k, v in results.items()}
    assert status["test_bound_mt_in_arm_11_only_refused"] == "FAIL"
    assert status["test_in_scope_mt_mislabeled_positional_refused"] == "FAIL"
    assert status["test_equal_but_wrong_bound_mt_rows_refused"] == "ok"
    assert status["test_off_mt_equal_bits_different_row_refused"] == "ok"
    failure = json.loads((ART / "revision3/RELEASE_CHECK_FAILURE_v3.json").read_bytes())["check_3_through_the_actual_verifier"]
    assert failure["literal_MT_bound_in_arm_11_only (the revision-2/3 fixture base case)"].startswith("ACCEPTED")
    assert failure["in_scope_literal_MT_labelled_no_mane_cds_in_both_selected_arms"].startswith("ACCEPTED")
    assert failure["equal_but_wrong_bound_literal_MT_in_both_selected_arms"].startswith("REFUSED")
    out4 = _python(v4, "-m", "unittest", "discover", "-v", "-p", "test_revision4.py")
    assert out4.returncode == 0, child_report(out4, "test_revision_3s_verifier_accepts_exactly_the_two_counterexamples_revision_4s_refuses")


def test_the_historical_half_is_distinguished_from_a_coverage_change(tmp_path):
    """The 0.5 distinction: a genuine publisher 0.5 bound in a selected arm changes no byte against the default 0.5 encoding,
    and the verifier still counts it as a state change (unreachable -> bound), never as an unchanged cell."""
    pkg = _extract(ART / "revision4/GVC_shadow_comparison_v4.zip", tmp_path)
    out = _python(pkg, "-m", "unittest", "discover", "-v", "-p", "test_verifier.py", "-k", "test_equal_value_coverage_change",
                  "-k", "test_half_unit_and_signed_zero")
    assert out.returncode == 0 and out.stderr.count(" ... ok") == 2, child_report(out, "test_the_historical_half_is_distinguished_from_a_coverage_change")


def test_the_a4_classification_tests_pass(tmp_path):
    shutil.copytree(ART / "a4", tmp_path / "a4")
    out = _python(tmp_path / "a4", "-m", "unittest", "discover", "-v")
    assert out.returncode == 0 and out.stderr.strip().splitlines()[-1] == "OK", child_report(out, "test_the_a4_classification_tests_pass")


def test_the_loose_copies_are_the_archive_members():
    record = _load()
    for o in record.objects:
        if o.role == "archive" and o.published:
            for m in o.members:
                member = [x for x in record.objects if x.sha256 == m.sha256][0]
                assert member.published, (o.paths[0], m.name)


# ------------------------------------------------------------------ the claims table and its negative controls

def test_moving_one_observation_from_conclusive_to_unresolved_breaks_the_reason_closure_and_not_coarse_retention():
    record = _load()
    values = {c.id: c.value for c in record.claims}
    assert evaluate_closures(record.closures, values) == []
    moved = dict(values, conclusive=values["conclusive"] - 1, unresolved=values["unresolved"] + 1,
                 conclusive_train=values["conclusive_train"] - 1, unresolved_train=values["unresolved_train"] + 1)
    failures = evaluate_closures(record.closures, moved)
    assert not any(f.startswith(("closure a4:", "closure a4_train:", "closure lost:")) for f in failures)
    assert any(f.startswith("closure reasons:") for f in failures)
    assert any(f.startswith("closure unresolved_is_seal:") for f in failures)


def test_substituting_the_all_nuclear_denominator_is_refused_by_population():
    record = _load()
    claims = {c.id: c for c in record.claims}
    retention = [r for r in record.ratios if r.id == "retention"][0]
    assert evaluate_ratios([retention], claims) == []
    swapped = dataclasses.replace(retention, denominator="nuclear", display="9.285%")
    failures = evaluate_ratios([swapped], claims)
    assert failures and "denominator nuclear counts" in failures[0] and "not the declared" in failures[0]


def test_a_claim_that_disagrees_with_its_source_is_refused():
    record = _load()
    bound = [c for c in record.claims if c.id == "bound"][0]
    extra = dataclasses.replace(bound, id="bound_copy", value=bound.value + 1)
    changed = dataclasses.replace(record, claims=record.claims + (extra,))
    with pytest.raises(PreregisteredStudyError, match="the source gives 138,188, the record 138,189"):
        changed.verify_claims(changed.read_preserved(ROOT), changed.verify_inventory(changed.read_preserved(ROOT)), ROOT)
    with pytest.raises(PreregisteredStudyError, match="the phrase does not state"):
        Claim("x", "s", 5, "u", "p", "report", "docs/x.md", (), "four", "score_free")
    with pytest.raises(PreregisteredStudyError, match="preceded the score pass"):
        Claim("x", "s", 5, "u", "p", "freeze", "F1", ("/stage1/population/train",), "", "score_pass")
    with pytest.raises(PreregisteredStudyError, match="read no score"):
        Claim("x", "s", 5, "u", "p", "freeze", "F1", ("/stage1/population/train",), "", "prior_known")


def test_the_alias_control_assigns_each_fact_to_the_stage_that_could_know_it():
    """Owner ruling 2026-11-30: F0 recorded the previously known alias changes, F1 (score-free) the reachability, the score pass
    the numerical changes. Agreement of counts cannot give a score-free stage access to values it never read."""
    record = _load()
    claims = {c.id: c for c in record.claims}
    for split in ("train", "val", "test"):
        assert (claims["alias_" + split].location, claims["alias_" + split].score_basis) == ("F0", "prior_known")
        assert claims["alias_measured_" + split].score_basis == "score_pass"
        assert claims["observed_max_10_" + split].score_basis == "score_free"
    for c in record.closures:
        bases = {claims[n].score_basis for n in c.left + c.right}
        assert not ({"prior_known", "score_free"} <= bases) or "score_pass" in bases, c.id
    direct = Closure("alias_direct", "F0's counts as F1's reachability difference", ("observed_max_10_train",),
                     ("observed_max_00_train", "alias_train"))
    with pytest.raises(PreregisteredStudyError, match="no score-pass count between them"):
        dataclasses.replace(record, closures=record.closures + (direct,))


def test_the_reader_guide_displays_exactly_the_records_claims_table():
    text = GUIDE.read_text(encoding="utf-8")
    begin, end = "<!-- claims-table:begin -->\n", "<!-- claims-table:end -->"
    assert text.count(begin) == 1 and text.count(end) == 1
    assert text.split(begin)[1].split(end)[0] == claims_table_markdown(_load())


# ------------------------------------------------------------------ the owner's withholding rules, as refusals

def _obj(**over):
    base = dict(sha256="a" * 64, size=1, role="code", named_by=(), disclosure=DisclosureClass.PUBLIC_VERBATIM, route="repository",
                paths=("records/measurements/preregistered-studies/{}/artifacts/x.py".format(RECORD),), reference="", reason="",
                provenance=_load().objects[0].provenance, dated="2026-11-30")
    base.update(over)
    return StudyObject(**base)


def test_an_unpublished_object_must_be_hash_only_with_a_reason_and_a_published_one_verbatim():
    _obj()
    with pytest.raises(PreregisteredStudyError, match="HASH_ONLY_PUBLIC"):
        _obj(route="custody", paths=(), reason="r")
    with pytest.raises(PreregisteredStudyError, match="reason"):
        _obj(route="custody", paths=(), disclosure=DisclosureClass.HASH_ONLY_PUBLIC)
    with pytest.raises(PreregisteredStudyError, match="PUBLIC_VERBATIM"):
        _obj(disclosure=DisclosureClass.HASH_ONLY_PUBLIC)


def test_a_retrospective_object_must_carry_its_date_and_a_sealed_one_must_not():
    with pytest.raises(PreregisteredStudyError, match="must carry the date"):
        _obj(dated="")
    with pytest.raises(PreregisteredStudyError, match="carries no date"):
        _obj(named_by=("F1:/stage1/receipt_sha256",))


def test_a_published_archive_with_a_withheld_member_is_refused():
    record = _load()
    archive = [o for o in record.objects if o.role == "archive" and o.published][0]
    member = [o for o in record.objects if o.sha256 == archive.members[0].sha256][0]
    hidden = dataclasses.replace(member, route="custody", paths=(), disclosure=DisclosureClass.HASH_ONLY_PUBLIC, reason="r")
    objects = tuple(hidden if o is member else o for o in record.objects)
    with pytest.raises(PreregisteredStudyError, match="withholding at the level of bytes"):
        dataclasses.replace(record, objects=objects)
    assert ArchiveMember(archive.members[0].name, member.sha256, member.size) == archive.members[0]


def test_an_extra_file_beside_the_artifacts_is_refused(tmp_path):
    copy = tmp_path / "repo"
    shutil.copytree(FAMILY / RECORD, copy / family_root() / RECORD)
    (copy / family_root() / RECORD / "artifacts/freezes/extra.txt").write_bytes(b"x")
    with pytest.raises(PreregisteredStudyError, match="on disk but not indexed"):
        _load().read_preserved(copy)
