"""The COMMITTED evidence record of study GVC-AM-NSR-TRANSFER-2612 (T0, T1, E0, R0; attempt A1), and the decisive tests of the
transfer profile.

Owner ruling 2026-12-05 (09:52 Eastern) on handoff 2026-12-05cb, question 4: publish the T1 result evidence record, with the large
ledgers named by digest only. Each decisive test below is a specific way the record could make a false claim, and each must fail:

    1 a later freeze that does not commit the earlier one (T1 -> T0, E0 -> T1, R0 -> E0)
    2 the primary ratio computed over the secondary stratum's denominator (refused by population, not by plausibility)
    3 exchanging the primary and secondary no_source_row counts keeps every all-strata total and breaks the per-stratum closures
    4 a size for an object whose size was never recorded (`cited`), or a zero size for a non-empty file
    5 an inventory entry whose byte count differs from R0's, or from the family record that holds the object
    6 a receipt that does not bind the attempt to E0 and R0, or that is out of order with the tokens
    7 a reconciliation shard whose result is not the output R0 seals

Author: Monzia Moodie
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
import subprocess

import pytest
from pathlib import Path

from genomic_variant_classifier.repository_records import preregistered_census as pc
from genomic_variant_classifier.repository_records import preregistered_study as ps
from genomic_variant_classifier.repository_records import preregistered_transfer as pt
from genomic_variant_classifier.repository_records.path_budget import budget_violations
from genomic_variant_classifier.repository_records.publication_guard import (
    WITHHELD_HEADER_MARKERS, PublicObject, marker_forms, verify_public_tree, withheld_objects_present)

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT.joinpath(*ps.family_root().parts)
RECORD = "REC-ccd9ee0fc88942ccbbaecdd01977989b"
SHADOW = "REC-61d096aaf39043cda3a450d1a5ee1251"
CENSUS = "REC-2cb5d60494664529ab711816d589d1a4"
PINNED_SHA256 = "6ba7c54f8466152313099bd86f0477cecfd4f52f74dc0bc1d1cc88cc1bbeecb7"
ART = FAMILY / RECORD / "artifacts"
GUIDE = ROOT / "docs/measurements/MEASUREMENT_2026-12-05_transfer-T1-evidence-record-reader-guide.md"


def _load() -> pt.TransferStudyRecord:
    return pc.parse_study_record((FAMILY / RECORD / "manifest.json").read_bytes())


@pytest.fixture(scope="module")
def staged():
    record = _load()
    preserved = record.read_preserved(ROOT)
    docs = record.verify_inventory(preserved, ROOT)
    return record, preserved, docs


def test_the_manifest_is_exactly_the_reviewed_bytes_and_dispatches_to_the_transfer_profile():
    raw = (FAMILY / RECORD / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINNED_SHA256
    record = pc.parse_study_record(raw)
    assert type(record) is pt.TransferStudyRecord and record.render() == raw and record.study == "GVC-AM-NSR-TRANSFER-2612"
    assert json.loads(raw)["inventory_preregistered"] is False
    assert sorted(p.name for p in (FAMILY / RECORD).iterdir()) == ["artifacts", "manifest.json"]
    assert record.family == (SHADOW, CENSUS)


def test_all_five_stages_verify_from_the_repository_alone():
    assert _load().verify(ROOT) == {
        "published_files": 95, "study_freeze_files": 27, "objects": 281,
        "routes": {"custody": 139, "family": 52, "repository": 63, "study_freeze": 27},
        "gen_time": {"T0": "2026-12-02T15:05:17+00:00", "T1": "2026-12-04T06:25:39+00:00", "E0": "2026-12-05T12:05:46+00:00",
                     "R0": "2026-12-05T14:05:01+00:00"},
        "claims": 77}


def test_the_primary_result_and_its_comparison_with_the_november_census():
    claims = {c.id: c.value for c in _load().claims}
    assert (claims["abf_s"], claims["abf_g"], claims["abf_n"], claims["abf_c"]) == (104719, 104111, 29229, 29229)
    assert (claims["abf_cell_c0_n"], claims["abf_cell_elsewhere_n"], claims["abf_cell_unrep_n"]) == (28845, 195, 189)
    assert (claims["c0_no_counterpart"], claims["c0_pop"]) == (49170, 49183)
    ratios = {r.id: r.display for r in _load().ratios}
    assert ratios["primary_c_given_n"] == "100.00000%" and ratios["c0_c_given_n"] == "99.97357%"


def test_every_named_digest_has_one_disposition_and_no_size_is_invented():
    record = _load()
    named = {}
    for name in pt.FREEZES:
        named.update(ps.freeze_digest_pointers(json.loads(_freeze_bytes(record, name)), name))
    assert len(named) == 40 + 81 + 66 + 136 == sum(len(o.named_by) for o in record.objects)
    # every object the freezes name was found and measured (2026-12-05, 13:09 Eastern: the nine owner decision files are the
    # session's <prefix>-decision.txt attachments; the two executables were staged from the paths E0 records)
    assert [o for o in record.objects if o.route == "cited" or o.size is None] == []
    decisions = {o.sha256: o.size for o in record.objects if "decision.txt" in o.reason}
    assert len(decisions) == 9 and all(n > 0 for n in decisions.values())
    assert [o.size for o in record.objects if o.sha256 == pt.EMPTY_SHA256] == [0]
    assert all(o.size > 0 for o in record.objects if o.size is not None and o.sha256 != pt.EMPTY_SHA256)


def _freeze_bytes(record, name):
    return (ROOT / record.freezes[name]["manifest"]).read_bytes()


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
                    reason="not a git checkout whose HEAD holds the transfer record (it is checked before commit by the installer)")
def test_this_repositorys_head_publishes_exactly_the_transfer_record_and_no_withheld_blob():
    manifest_rel = (ps.family_root() / RECORD / "manifest.json").as_posix()
    record = _load()
    allowed = {p: PublicObject(o.sha256, o.size) for p, o in record.published_paths().items()}
    raw = (ROOT / manifest_rel).read_bytes()
    allowed[manifest_rel] = PublicObject(hashlib.sha256(raw).hexdigest(), len(raw))
    withheld = {o.git_blob_sha1 for o in record.objects if o.git_blob_sha1}
    assert len(withheld) == 2
    assert verify_public_tree(ROOT, "HEAD", (ps.family_root() / RECORD).as_posix(), allowed, withheld) == len(allowed)
    assert withheld_objects_present(ROOT, withheld) == []


def test_the_claims_table_in_the_reader_guide_is_rendered_from_the_record():
    text = GUIDE.read_text(encoding="utf-8")
    begin, end = "<!-- claims-table:begin -->\n", "<!-- claims-table:end -->"
    assert text.count(begin) == 1 and text.count(end) == 1
    assert text.split(begin)[1].split(end)[0] == pt.transfer_claims_table_markdown(_load())


# ------------------------------------------------------------------ the decisive tests

@pytest.mark.parametrize("freeze,section,key,message", [
    ("T1", "authority", "t0_tsr_sha256", "T1 commits T0's reply"),
    ("T1", "authority", "t0_sha256", "T1 commits T0's manifest"),
    ("E0", "t1", "reply_sha256", "E0 commits T1's reply"),
    ("R0", None, "e0_reply_sha256", "R0 commits E0's reply"),
    ("R0", None, "e0_gen_time", "R0 records E0's genTime"),
])
def test_decisive_1_a_freeze_that_does_not_commit_the_earlier_one_is_refused(staged, freeze, section, key, message):
    record, preserved, docs = staged
    bad = copy.deepcopy(docs)
    target = bad[freeze] if section is None else bad[freeze][section]
    target[key] = "0" * 64 if key.endswith("sha256") else "2026-12-05T12:05:45Z"
    with pytest.raises(ps.PreregisteredStudyError, match=message):
        record.verify_chronology(preserved, bad)


def test_decisive_2_the_secondary_denominator_is_refused_by_population():
    record = _load()
    claims = {c.id: c for c in record.claims}
    primary = [r for r in record.ratios if r.id == "primary_c_given_n"][0]
    swapped = dataclasses.replace(primary, denominator="bo_n", display=ps._percent(29229, claims["bo_n"].value, 5))
    failures = ps.evaluate_ratios([swapped], claims)
    assert failures and "denominator bo_n counts" in failures[0]
    with pytest.raises(ps.PreregisteredStudyError, match="denominator bo_n counts"):
        dataclasses.replace(record, ratios=tuple(swapped if r is primary else r for r in record.ratios))


def test_decisive_3_exchanging_strata_keeps_the_totals_and_breaks_the_strata():
    record = _load()
    values = {c.id: c.value for c in record.claims}
    assert ps.evaluate_closures(record.closures, values) == []
    swapped = dict(values, abf_n=values["bo_n"], bo_n=values["abf_n"])
    failures = ps.evaluate_closures(record.closures, swapped)
    assert not any(f.startswith("closure strata_partition_n:") for f in failures)      # the all-strata total survives
    assert sorted(f.split(":")[0][len("closure "):] for f in failures) == [
        "abf_nsr_explanations", "abf_r4_cells_n", "bo_r4_cells_n"]


def test_decisive_4_no_size_is_invented_and_zero_belongs_to_the_empty_file():
    record = _load()
    held = [o for o in record.objects if o.route == "custody" and "decision.txt" in o.reason][0]
    cited = dataclasses.replace(held, route="cited", size=None)     # the same object, as it would be if never measured
    with pytest.raises(ps.PreregisteredStudyError, match="size is null"):
        dataclasses.replace(cited, size=held.size)
    custody = [o for o in record.objects if o.route == "custody" and o.sha256 != pt.EMPTY_SHA256][0]
    with pytest.raises(ps.PreregisteredStudyError, match="0 belongs to the empty file alone"):
        dataclasses.replace(custody, size=0)
    empty = [o for o in record.objects if o.sha256 == pt.EMPTY_SHA256][0]
    with pytest.raises(ps.PreregisteredStudyError, match="the empty file's size is 0"):
        dataclasses.replace(empty, size=1)


def test_decisive_5_byte_counts_must_agree_with_r0_and_with_the_family(staged):
    record, preserved, _docs = staged
    ledger = [o for o in record.objects if o.route == "custody" and o.role == "row_stream" and
              any(p.startswith("R0:/outputs/") for p in o.named_by)][0]
    changed = dataclasses.replace(record, objects=tuple(
        dataclasses.replace(o, size=o.size + 1) if o is ledger else o for o in record.objects))
    with pytest.raises(ps.PreregisteredStudyError, match="R0 says"):
        changed.verify_inventory(preserved, ROOT)
    fam = [o for o in record.objects if o.route == "family"][0]
    changed = dataclasses.replace(record, objects=tuple(
        dataclasses.replace(o, size=o.size + 1) if o is fam else o for o in record.objects))
    with pytest.raises(ps.PreregisteredStudyError, match="differ from"):
        changed.verify_inventory(preserved, ROOT)


@pytest.mark.parametrize("part,key,value,message", [
    ("start_receipt", "e0_token_sha256", "0" * 64, "the start receipt names E0's reply"),
    ("start_receipt", "verified_then_started_utc", "2026-12-05T12:00:00.000000Z", "not after the E0 token"),
    ("completion_receipt", "completed_at_utc", "2026-12-05T14:10:00.000000Z", "did not complete before the R0 token"),
    ("release_receipt", "outputs_reverified", 117, "re-verified every output R0 names"),
    ("release_receipt", "released_at_utc", "2026-12-05T14:00:00.000000Z", "not after the R0 token"),
])
def test_decisive_6_receipts_bind_the_attempt_to_e0_and_r0_in_order(staged, part, key, value, message):
    record, preserved, docs = staged
    path = record.attempt[part]
    doc = json.loads(preserved[path])
    doc[key] = value
    bad = dict(preserved)
    bad[path] = json.dumps(doc).encode()
    # R0 names the start and completion receipts by digest; re-point it so that the targeted check, not the digest, fails
    docs2 = copy.deepcopy(docs)
    if part in ("start_receipt", "completion_receipt"):
        docs2["R0"]["start_sha256" if part == "start_receipt" else "completion_sha256"] = hashlib.sha256(bad[path]).hexdigest()
    if part == "start_receipt":
        cdoc = json.loads(bad[record.attempt["completion_receipt"]])
        cdoc["start_sha256"] = hashlib.sha256(bad[path]).hexdigest()
        bad[record.attempt["completion_receipt"]] = json.dumps(cdoc).encode()
        docs2["R0"]["completion_sha256"] = hashlib.sha256(bad[record.attempt["completion_receipt"]]).hexdigest()
    if part == "release_receipt":
        hdoc = json.loads(bad[record.attempt["interpretation_header"]])
        hdoc["release_receipt_sha256"] = hashlib.sha256(bad[path]).hexdigest()
        bad[record.attempt["interpretation_header"]] = json.dumps(hdoc).encode()
    with pytest.raises(ps.PreregisteredStudyError, match=message):
        record.verify_chronology(bad, docs2)


def test_decisive_6b_the_header_carries_e0s_interpretation_rule_verbatim(staged):
    record, preserved, docs = staged
    docs2 = copy.deepcopy(docs)
    docs2["E0"]["interpretation"]["text"] += " A replication threshold of 0.95 applies."
    with pytest.raises(ps.PreregisteredStudyError, match="interpretation rule verbatim"):
        record.verify_chronology(preserved, docs2)


def test_decisive_7_every_shard_result_is_an_output_r0_seals(staged):
    record, preserved, docs = staged
    docs2 = copy.deepcopy(docs)
    for e in docs2["R0"]["outputs"]:
        if e["path"] == "run/reconcile/shard_07_result.json":
            e["sha256"] = "0" * 64
    with pytest.raises(ps.PreregisteredStudyError, match="shard 7"):
        record.verify_execution(preserved, docs2)


def test_a_published_output_must_be_one_r0_names():
    record = _load()
    report = [o for o in record.objects if any(p.endswith("outputs/run/report.json") for p in o.paths)][0]
    stray = dataclasses.replace(report, named_by=tuple(p for p in report.named_by if not p.startswith("R0:/outputs/")),
                                dated="2026-12-05")
    with pytest.raises(ps.PreregisteredStudyError, match="R0 names it as no output"):
        dataclasses.replace(record, objects=tuple(stray if o is report else o for o in record.objects))


def test_a_record_cannot_change_its_profile_by_relabelling_its_schema():
    doc = json.loads((FAMILY / RECORD / "manifest.json").read_bytes())
    doc["schema"] = pc.SCHEMA
    with pytest.raises(ps.PreregisteredStudyError, match="missing|undeclared"):
        pc.parse_study_record((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("ascii"))
