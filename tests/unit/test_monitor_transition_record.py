"""The source-monitor transition records, verified OFFLINE from the checkout -- no Downloads, no cache, no GitHub (owner decision
2026-12-02 on issue #27: a compact replay record for material transitions, three explicit levels of assurance, and the reason a
finding disappeared).

Stage 1: inventory and exact bytes against the typed manifest. Stage 2: the semantic replay with the PRODUCTION code --
publication (receipt -> the acknowledged comment, under the renderer that published it), observation (each capture under each
committed policy) and attribution (what the record says caused each change is what the replay shows).

Author: Monzia Moodie
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import pytest

from genomic_variant_classifier.repository_records import monitor_transition as mt
from genomic_variant_classifier.repository_records.roles import RecordsOntologyError
from genomic_variant_classifier.source_monitor import c2_protocol as c2
from genomic_variant_classifier.source_monitor import interpretation_contract as ic
from genomic_variant_classifier.source_monitor import report_verifier as rv
from genomic_variant_classifier.source_monitor import request_verifier as rq
from tests.unit._c2_render_v1 import render_comment_v1

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "records" / "verification" / mt.SUBDIRECTORY
_FOUND = sorted(FAMILY.glob("REC-*/manifest.json"))
AY = "REC-96b130258069485cae8896d7345753ed"


@pytest.fixture(scope="module")
def ay():
    path = FAMILY / AY / "manifest.json"
    return path, mt.TransitionRecord.parse(path.read_bytes())


def _bytes(record, label):
    return ROOT.joinpath(*PurePosixPath(record.file(label).identity.instance.canonical_path).parts).read_bytes()


def _member(archive, name):
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert sorted(z.namelist()) == sorted(set(z.namelist())), "duplicate archive members"
        return z.read(name)


# ---------------------------------------------------------------- stage 1 and plumbing

def test_every_record_in_the_family_parses_and_verifies():
    assert [p.parent.name for p in _FOUND] == [AY], "the family holds exactly the records this test knows: {}".format(_FOUND)
    for path in _FOUND:
        record = mt.TransitionRecord.parse(path.read_bytes())
        assert record.root.as_posix() == path.parent.relative_to(ROOT).as_posix()
        assert record.verify(ROOT) == len(record.files) >= 1


def test_no_record_file_is_ignored_or_normalised(ay):
    path, record = ay
    paths = [f.identity.instance.canonical_path for f in record.files]
    sentinel = "probe_not_evidence.log"          # a guard on the guard: the instrument must report it (see the C2 record test)
    out = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"],
                         input=("\0".join(paths + [sentinel]) + "\0").encode("utf-8"), capture_output=True, cwd=ROOT)
    assert out.returncode in (0, 1), out.stderr.decode("utf-8", "replace")
    assert [x for x in out.stdout.decode("utf-8").split("\0") if x] == [sentinel]
    attrs = subprocess.run(["git", "check-attr", "text", "--"] + paths + [path.relative_to(ROOT).as_posix()],
                           capture_output=True, text=True, cwd=ROOT, check=True).stdout.splitlines()
    by_path = {line.split(": text: ")[0]: line.split(": text: ")[1] for line in attrs}
    assert all(by_path[p] == "unset" for p in paths), {p: v for p, v in by_path.items() if p in paths and v != "unset"}
    assert by_path[path.relative_to(ROOT).as_posix()] == "set"


# ---------------------------------------------------------------- negative controls on the typed owner

def _mutate(path, change):
    doc = json.loads(path.read_bytes())
    change(doc)
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")


@pytest.mark.parametrize("change", [
    lambda d: d["files"][0].__setitem__("size_bytes", float(d["files"][0]["size_bytes"])),
    lambda d: d["files"][0].__setitem__("size_bytes", True),
    lambda d: d["files"][0].__setitem__("extra", 1),
    lambda d: d["files"][1].__setitem__("label", d["files"][0]["label"]),
    lambda d: d["files"][0].__setitem__("canonical_path", "records/audits/x.zip"),
    lambda d: d["files"][0].__setitem__("disclosure", "restricted_verbatim"),
    lambda d: d.__setitem__("levels", d["levels"][:2]),
    lambda d: d.__setitem__("levels", list(reversed(d["levels"]))),
    lambda d: d["levels"][2].__setitem__("status", "partially"),
    lambda d: d["attributions"][0].__setitem__("mechanism", "luck"),
    lambda d: d["attributions"][0].__setitem__("evidence", ["records/verification/x"]),
    lambda d: d["transition"].__setitem__("kind", "whatever"),
    lambda d: d["decision"].__setitem__("event_kind", "clean"),
    lambda d: d["decision"].__setitem__("source_run_id", 0),
    lambda d: d["references"][0].__setitem__("content_sha256", d["files"][0]["content_sha256"]),
    lambda d: d.__setitem__("schema_version", 2),
], ids=["float-size", "bool-size", "undeclared-key", "duplicate-label", "path-outside-root", "restricted-bytes", "two-levels",
        "levels-reordered", "unknown-status", "unknown-mechanism", "foreign-evidence", "unknown-transition", "unknown-event-kind",
        "zero-run", "reference-also-preserved", "unknown-version"])
def test_the_manifest_refuses_every_malformation(ay, change):
    with pytest.raises(RecordsOntologyError):
        mt.TransitionRecord.parse(_mutate(ay[0], change))


def test_the_manifest_refuses_duplicate_keys_and_non_canonical_rendering(ay):
    raw = ay[0].read_bytes()
    with pytest.raises(RecordsOntologyError):
        mt.TransitionRecord.parse(raw.replace(b'{\n  "as_of"', b'{\n  "as_of": "2000-01-01T00:00:00Z",\n  "as_of"', 1))
    with pytest.raises(RecordsOntologyError):
        mt.TransitionRecord.parse(json.dumps(json.loads(raw), sort_keys=True).encode("ascii") + b"\n")


def test_the_same_bytes_are_never_stored_twice(ay):
    doc = json.loads(ay[0].read_bytes())
    doc["files"][1]["content_sha256"] = doc["files"][0]["content_sha256"]
    with pytest.raises(RecordsOntologyError, match="ONCE"):
        mt.TransitionRecord.parse((json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii"))


# ---------------------------------------------------------------- stage 2: publication

def test_publication_replay_the_receipt_renders_to_the_acknowledged_comment(ay):
    _, record = ay
    d = record.decision
    envelope = _member(_bytes(record, "verdict_archive"), "receipt.json")
    subject = json.loads(_bytes(record, "subject"))
    checker = {"commit": d["checker_commit"], "code_manifest_sha256": d["code_manifest_sha256"], "policy_sha256": d["policy_sha256"]}
    p = json.loads(envelope)["payload"]
    finished = datetime.strptime(p["evaluation"]["finished_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    p = c2.open_receipt(envelope, c2.Bindings(subject, checker, d["evaluation_run_id"], d["evaluation_attempt"]), finished)
    assert json.loads(envelope)["receipt_sha256"] == d["receipt_sha256"]
    assert (subject["run_id"], subject["attempt"], subject["commit"]) == (d["source_run_id"], d["source_attempt"], d["source_commit"])
    dest = c2.Destination(d["repository_id"], d["issue_id"], d["issue_number"])
    assert c2.event_kind(p) == d["event_kind"]
    assert c2.decision_id(p) == d["decision_id"] and c2.delivery_id(p, dest) == d["delivery_id"]
    comment = _bytes(record, "decision_comment").decode("utf-8")
    assert render_comment_v1(p, dest) == comment                       # the renderer that PUBLISHED it, byte for byte
    assert comment.endswith("<!-- gvc:c2:v1:{} -->\n".format(d["delivery_id"]))
    outcome = json.loads(_member(_bytes(record, "outcome_archive"), "outcome.json"))
    assert outcome == {"schema": "gvc.c2-delivery-outcome", "schema_version": 1, "delivery_id": d["delivery_id"],
                       "post_issued": True, "action": "acknowledged", "reason": "created"}
    archive = _bytes(record, "source_report_archive")
    assert p["evidence"]["archive_sha256"] == hashlib.sha256(archive).hexdigest()
    assert p["evidence"]["report_sha256"] == hashlib.sha256(_member(archive, "report.json")).hexdigest()
    verdict = json.loads(_member(_bytes(record, "verdict_archive"), "verdict.json"))
    assert (verdict["run_id"], verdict["run_attempt"], verdict["verified"], verdict["review_items"]) == (
        d["source_run_id"], d["source_attempt"], True, [])


def test_the_subject_agrees_with_the_report_github_gave_the_run(ay):
    _, record = ay
    subject = json.loads(_bytes(record, "subject"))
    run = json.loads(_member(_bytes(record, "source_report_archive"), "report.json"))["github_run"]
    assert (run["repository"], int(run["run_id"]), int(run["run_attempt"]), run["sha"]) == (
        subject["repository"], subject["run_id"], subject["attempt"], subject["commit"])
    assert run["workflow_ref"].startswith("{}/{}@".format(subject["repository"], subject["workflow_path"]))


# ---------------------------------------------------------------- stage 2: observation and attribution

def _report(record, label):
    return rv.parse_report(_member(_bytes(record, label), "report.json"), ("gnomad-public-releases",))


def _policy(record, label):
    raw = _bytes(record, label)
    return ic.parse_policy(raw), hashlib.sha256(raw).hexdigest()


def test_each_capture_replays_under_its_own_policy_and_the_other(ay):
    _, record = ay
    reports = {k: _report(record, k) for k in ("predecessor_source_report_archive", "source_report_archive")}
    policies = {k: _policy(record, k) for k in ("predecessor_policy", "successor_policy")}
    own = {"predecessor_source_report_archive": "predecessor_policy", "source_report_archive": "successor_policy"}
    for rk, report in reports.items():
        assert report["interpretation"]["contract_sha256"] == policies[own[rk]][1]      # the policy that governed the run
    expected = {"predecessor_policy": [("newer", "release/4.1.2/"), ("unsupported", "release/lr/")], "successor_policy": []}
    for rk, report in reports.items():
        for pk, (policy, _) in policies.items():
            complete, reconciled, _, observation, _, typed, _ = rv.check_observation(report, policy)
            assert complete and not observation, (rk, pk)
            assert [(t.kind, t.raw_prefix) for t in typed] == expected[pk], (rk, pk)
            assert reconciled is (own[rk] == pk), (rk, pk)      # the producer's claims hold under its OWN policy only


def test_the_two_captures_are_byte_identical_listings(ay):
    _, record = ay
    captures = [_report(record, k)["results"][0]["captures"] for k in ("predecessor_source_report_archive", "source_report_archive")]
    assert captures[0] == captures[1] and len(captures[0]) == 1
    body = base64.b64decode(captures[0][0]["response_body_b64"])
    assert hashlib.sha256(body).hexdigest() == captures[0][0]["response_sha256"] == (
        "cd47ded84f657e479e37b6ba4be953bbc6ae8cdff8529c703476e7d9a525b553")
    for a in record.attributions:
        assert "cd47ded84f657e479e37b6ba4be953bbc6ae8cdff8529c703476e7d9a525b553" in a.basis


def test_the_factorial_separates_the_two_policy_components(ay):
    """Baseline x semantics on the SAME bytes: the baseline alone governs the 4.1.2 witness, the semantics alone governs
    release/lr/ -- additive, no interaction. This is the record's attribution, recomputed."""
    _, record = ay
    for label in ("predecessor_source_report_archive", "source_report_archive"):
        r = _report(record, label)["results"][0]
        for baseline in ("4.1.1", "4.1.2"):
            for semantics in (ic.SEMANTICS_V1, ic.SEMANTICS_V2):
                o = rq.qualify(r["target"], r["captures"], approved_baseline=baseline, semantics=semantics)
                assert (tuple(o.positive_witnesses), tuple(o.unsupported_names)) == (
                    ("release/4.1.2/",) if baseline == "4.1.1" else (),
                    ("release/lr/",) if semantics == ic.SEMANTICS_V1 else ()), (label, baseline, semantics)
    found = {(a.kind, a.raw_prefix, a.change, a.mechanism) for a in record.attributions}
    assert found == {("newer", "release/4.1.2/", "disappeared", "policy_change"),
                     ("unsupported", "release/lr/", "disappeared", "policy_change")}
    p, s = (json.loads(_bytes(record, k)) for k in ("predecessor_policy", "successor_policy"))
    assert (p["request_plan"]["approved_baseline"], p["semantics"]) == ("4.1.1", ic.SEMANTICS_V1)
    assert (s["request_plan"]["approved_baseline"], s["semantics"]) == ("4.1.2", ic.SEMANTICS_V2)
    assert p["request_plan"]["endpoint"] == s["request_plan"]["endpoint"] and p["request_plan"]["query"] == s["request_plan"]["query"]


def test_the_predecessor_decision_is_the_one_the_findings_cleared_from(ay):
    _, record = ay
    body = _bytes(record, "predecessor_decision_comment").decode("utf-8")
    lines = body.split("\n")
    a, b = lines.index("<details><summary>Full decision and provenance</summary>"), lines.index("</details>")
    material = json.loads("\n".join(x[4:] for x in lines[a + 1:b] if x))
    assert material["subject"]["run_id"] == 46505055316
    assert [(r["kind"], r["raw_prefix"]) for r in material["decision"]["reviews"]] == [
        ("newer", "release/4.1.2/"), ("unsupported", "release/lr/")]


def test_the_levels_say_what_this_record_cannot_establish(ay):
    _, record = ay
    assert [(x.level, x.status) for x in record.levels] == [
        ("publication", "established"), ("observation", "established"), ("scientific_exposure", "not_established")]
    assert "#21" in record.levels[2].basis and "#22" in record.levels[2].basis
