"""scripts/publish_monitor_receipt.py -- the ONE issue writer (C2, owner ruling 2026-09-29), end to end against a fake
GitHub for the real repository. The checker receipt is produced by the REAL checker script (offline, run-8 fixtures) with
TODAY's reconstruction, so the publisher's independently recomputed bindings must match it exactly.

Author: Monzia Moodie
"""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import pytest

from genomic_variant_classifier.source_monitor import c2_github as gh
from genomic_variant_classifier.source_monitor import c2_protocol as c2
from genomic_variant_classifier.source_monitor import deployment as dep
from genomic_variant_classifier.source_monitor import report_verifier as rv
from tests.unit.test_report_verifier import FIX, NOW, RUN_ID, _cli, _serve, read_blob

ROOT = Path(__file__).resolve().parents[2]
SHA, CURRENT, WORKFLOW_ID = "a" * 40, 900, 555
DEP = dep.load(ROOT)
BASE = gh.API_ROOT + "/repos/" + DEP.repository
ISSUE = BASE + "/issues/27"


def _publisher():
    spec = importlib.util.spec_from_file_location("publish_monitor_receipt", ROOT / "scripts" / "publish_monitor_receipt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PUB = _publisher()
PIN = PUB.pinned(DEP)


@pytest.fixture(scope="module")
def receipt_b64(tmp_path_factory):
    d = tmp_path_factory.mktemp("receipt")
    _cli().main(["--run-id", str(RUN_ID), "--run-attempt", "1", "--verdict", str(d / "v.json"), "--receipt", str(d / "r.json"),
                 "--checker-commit", SHA, "--evaluation-run-id", str(CURRENT), "--evaluation-attempt", "1"],
                fetch=_serve(), read_blob=read_blob, now=NOW, current=rv.current_reconstruction(ROOT))
    return base64.b64encode((d / "r.json").read_bytes()).decode("ascii")


class Fake:
    def __init__(self, runs=(), extra=None, post="created"):
        self.post, self.comments, self.calls = post, [], []
        self.routes = {
            ("GET", BASE + "/actions/runs/{}/attempts/1".format(RUN_ID)): (FIX / "run8_attempt1.json").read_bytes(),
            ("GET", BASE): json.dumps({"id": PIN.repository_id, "full_name": PIN.repository}).encode(),
            ("GET", BASE + "/issues?labels=source-monitor-alert&state=open&per_page=100"):
                json.dumps([{"id": PIN.issue_id, "number": 27}]).encode(),
            ("GET", ISSUE): json.dumps({"id": PIN.issue_id, "number": 27, "state": "open", "repository_url": BASE,
                                        "labels": [{"name": "source-monitor-alert"}]}).encode(),
            ("GET", BASE + "/actions/runs/{}".format(CURRENT)): json.dumps({"id": CURRENT, "workflow_id": WORKFLOW_ID}).encode(),
            ("GET", BASE + "/actions/workflows/{}/runs?per_page=100".format(WORKFLOW_ID)):
                json.dumps({"total_count": len(runs), "workflow_runs": list(runs)}).encode()}
        self.routes.update(extra or {})

    def __call__(self, method, url, body=None, *, allow_redirect=False):
        self.calls.append((method, url))
        if method not in ("GET", "POST"):
            return 200, {}, b"{}"          # RECORDED and answered, so the tests' own assertions catch any other write
        if method == "POST":
            row = {"id": 5000, "user": {"id": PIN.author_id}, "body": json.loads(body)["body"], "issue_url": ISSUE}
            if self.post == "created":
                self.comments.append(row)
                return 201, {}, json.dumps(row).encode()
            return 502, {}, b"bad gateway"
        if url.startswith(ISSUE + "/comments"):
            return 200, {}, json.dumps(self.comments).encode()
        answer = self.routes[(method, url)]
        return (200, {}, answer) if isinstance(answer, bytes) else answer

    @property
    def posts(self):
        return sum(1 for m, _ in self.calls if m == "POST")


def publish(tmp_path, fake, receipt, event="workflow_run"):
    outcome = tmp_path / "outcome.json"
    code = PUB.main(["--event", event, "--source-run-id", str(RUN_ID), "--source-attempt", "1", "--current-run-id",
                     str(CURRENT), "--current-attempt", "1", "--workflow-sha", SHA, "--outcome", str(outcome)],
                    request=fake, receipt_b64=receipt, clock=lambda: NOW)
    assert outcome.is_file(), "NO outcome record was written"          # absence is a stated failure, never a crash
    return code, json.loads(outcome.read_text(encoding="ascii"))


def _payload(receipt):
    subject = gh.subject_from_attempt(json.loads((FIX / "run8_attempt1.json").read_text(encoding="utf-8")))
    return c2.open_receipt(base64.b64decode(receipt), c2.Bindings(subject, PUB.expected_checker(SHA, DEP), CURRENT, 1), NOW)


DEST = c2.Destination(1151261021, 5600463137, 27)


def test_a_checker_receipt_is_published_with_exactly_one_post(tmp_path, capsys, receipt_b64):
    fake = Fake()
    code, record = publish(tmp_path, fake, receipt_b64)
    key = c2.delivery_id(_payload(receipt_b64), DEST)
    assert (code, fake.posts) == (0, 1) and "RESULT acknowledged created" in capsys.readouterr().out
    assert record == {"schema": gh.OUTCOME_SCHEMA, "schema_version": 1, "delivery_id": key, "post_issued": True,
                      "action": "acknowledged", "reason": "created"}
    assert "<!-- gvc:c2:v1:{} -->".format(key) in fake.comments[0]["body"]


def test_without_a_checker_receipt_the_coordinator_reports_verification_unavailable(tmp_path, capsys):
    fake = Fake()
    try:
        code, record = publish(tmp_path, fake, "")
    except c2.Refusal as exc:
        pytest.fail("the coordinator's own receipt was refused: {}".format(exc.code))
    out = capsys.readouterr().out
    assert (code, fake.posts, record["post_issued"]) == (0, 1, True)
    assert "receipt: issuer coordinator event kind verification_unavailable" in out
    assert '"issuer_role": "coordinator"' in fake.comments[0]["body"]


def test_a_manual_verifier_run_is_a_preview_and_still_writes_its_record(tmp_path, capsys, receipt_b64):
    fake = Fake()
    code, record = publish(tmp_path, fake, receipt_b64, event="workflow_dispatch")
    assert (code, fake.posts, record["post_issued"], record["delivery_id"], record["action"]) == (0, 0, False, "", "preview")
    assert [u for _, u in fake.calls] == [BASE + "/actions/runs/{}/attempts/1".format(RUN_ID)]   # no destination, no history


def test_a_refused_receipt_still_writes_a_no_post_record(tmp_path, receipt_b64):
    doc = json.loads(base64.b64decode(receipt_b64))
    doc["payload"]["checker"]["commit"] = "b" * 40
    doc["receipt_sha256"] = c2.digest("gvc.receipt/v1", doc["payload"])        # a recomputed checksum cannot rebind
    tampered = base64.b64encode(c2.canonical(doc)).decode("ascii")
    with pytest.raises(c2.Refusal) as exc:
        publish(tmp_path, Fake(), tampered)
    assert exc.value.code == "binding.checker"
    assert (tmp_path / "outcome.json").is_file(), "NO outcome record was written"
    record = json.loads((tmp_path / "outcome.json").read_text(encoding="ascii"))
    assert (record["post_issued"], record["delivery_id"]) == (False, "")


TS = "2026-10-01T17:08:22.9474469Z "


def _as_log(*journal_lines):
    """A publish-job log in the MEASURED REST format ("<ISO-8601>Z <text>"), around the given journal lines."""
    return ("\n".join([TS + "receipt: issuer checker event kind review_required"] + [TS + j for j in journal_lines]) + "\n").encode("utf-8")


def _outcome(delivery_id, post_issued):
    return gh.journal_outcome_line({"schema": gh.OUTCOME_SCHEMA, "schema_version": 1, "delivery_id": delivery_id,
                                    "post_issued": post_issued, "action": "acknowledged" if post_issued else "preview",
                                    "reason": "created" if post_issued else "manual_verification"})


def _prior_run(log_bytes):
    """An earlier execution with the same run-name whose publish job's LOG carries the journal (C2 repairs 3)."""
    runs = [{"id": 800, "run_attempt": 1, "display_title": PUB.run_name(RUN_ID, 1), "workflow_id": WORKFLOW_ID}]
    extra = {("GET", BASE + "/actions/runs/800/attempts/1/jobs?per_page=100"): json.dumps({"total_count": 1, "jobs": [
                 {"id": 8001, "name": gh.PUBLISH_JOB, "status": "completed",
                  "steps": [{"name": gh.DELIVERY_STEP, "status": "completed", "conclusion": "success"}]}]}).encode(),
             ("GET", BASE + "/actions/jobs/8001/logs"): log_bytes}
    return runs, extra


def test_a_prior_dispatch_of_this_delivery_is_unknown_never_a_second_post(tmp_path, capsys, receipt_b64):
    key = c2.delivery_id(_payload(receipt_b64), DEST)
    runs, extra = _prior_run(_as_log(gh.journal_attempt_line(key), _outcome(key, True)))
    fake = Fake(runs=runs, extra=extra)
    code, record = publish(tmp_path, fake, receipt_b64)
    assert (code, fake.posts, record["post_issued"], record["reason"]) == (1, 0, False, "prior_dispatch_unresolved")


def test_a_prior_previews_record_does_not_block_a_later_delivery(tmp_path, receipt_b64):
    """REGRESSION (found designing these tests): a preview once wrote NO record, so its started delivery step read as
    UNKNOWN and would have blocked that source run's delivery forever."""
    runs, extra = _prior_run(_as_log(_outcome("", False)))
    fake = Fake(runs=runs, extra=extra)
    code, record = publish(tmp_path, fake, receipt_b64)
    assert (code, fake.posts, record["reason"]) == (0, 1, "created")


def test_a_post_lost_before_commit_is_unknown_and_recorded_as_issued(tmp_path, receipt_b64):
    fake = Fake(post="lost")
    code, record = publish(tmp_path, fake, receipt_b64)
    assert (code, fake.posts, record["post_issued"], record["reason"]) == (1, 1, True, "post_outcome_unknown")


def test_identifiers_are_validated_before_any_request(tmp_path):
    fake = Fake()
    with pytest.raises(SystemExit) as exc:
        PUB.main(["--event", "workflow_run", "--source-run-id", "0", "--source-attempt", "1", "--current-run-id", "1",
                  "--current-attempt", "1", "--workflow-sha", SHA, "--outcome", str(tmp_path / "o.json")],
                 request=fake, receipt_b64="")
    assert exc.value.code == 2 and fake.calls == []


def test_importing_the_publisher_reads_no_workflow_variable():
    source = (ROOT / "scripts" / "publish_monitor_receipt.py").read_text(encoding="utf-8")
    body, main_block = source.split('if __name__ == "__main__":')
    assert "os.environ" not in body and "GITHUB_" not in body.replace("GITHUB_*", "")
    assert main_block.count("os.environ") == 2


@pytest.mark.parametrize("receipt_kind", ["checker", "coordinator"])
def test_the_writer_never_closes_edits_or_deletes_anything(tmp_path, receipt_b64, receipt_kind):
    """The legacy alert's protection P16 (2026-09-17: an auto-close without reading the report), carried BEHAVIOURALLY:
    across a delivery, every request is a GET except AT MOST ONE POST, and that POST creates a comment on the pinned issue
    -- no PATCH (close / edit), no PUT, no DELETE, no other POST target."""
    fake = Fake()
    publish(tmp_path, fake, receipt_b64 if receipt_kind == "checker" else "")
    methods = {m for m, _ in fake.calls}
    assert methods <= {"GET", "POST"}
    assert [u for m, u in fake.calls if m == "POST"] == [ISSUE + "/comments"]



def test_checker_unavailable_receipt_reaches_writer(tmp_path, capsys):
    """REGRESSION (owner ruling 2026-10-01; defect reproduced on 78488f8): an evidence-collection failure must survive the
    writer's INDEPENDENT binding. The REAL checker's unavailable receipt goes UNCHANGED to the REAL publisher."""
    served = _serve()

    def fail_artifact_listing(url, limit):
        if "/artifacts" in url:
            raise OSError("qualification: artifact listing unavailable")
        return served(url, limit)

    receipt_path = tmp_path / "unavailable-receipt.json"
    checker_exit = _cli().main(["--run-id", str(RUN_ID), "--run-attempt", "1", "--verdict", str(tmp_path / "verdict.json"),
                                "--receipt", str(receipt_path), "--checker-commit", SHA, "--evaluation-run-id", str(CURRENT),
                                "--evaluation-attempt", "1"],
                               fetch=fail_artifact_listing, read_blob=read_blob, now=NOW, current=rv.current_reconstruction(ROOT))
    assert checker_exit == 2 and receipt_path.is_file()
    encoded = base64.b64encode(receipt_path.read_bytes()).decode("ascii")
    try:
        payload = _payload(encoded)                              # PUB.expected_checker(SHA, DEP): independent of the receipt
    except c2.Refusal as exc:
        pytest.fail("the writer refuses the checker's own unavailable receipt: {}".format(exc.code))
    assert payload["issuer_role"] == "checker"
    assert payload["decision"] == {"status": "unavailable", "verified": None, "flags": None, "reviews": [],
                                   "reasons": [{"code": "checker.unavailable", "target": ""}]}
    fake = Fake()
    publisher_exit, outcome = publish(tmp_path, fake, encoded)
    assert (publisher_exit, fake.posts) == (0, 1)
    assert (outcome["action"], outcome["reason"], outcome["post_issued"]) == ("acknowledged", "created", True)
    assert fake.comments[0]["body"] == c2.render_comment(payload, DEST)
    assert outcome["delivery_id"] == c2.delivery_id(payload, DEST)
    publisher_exit, repeated = publish(tmp_path, fake, encoded)          # acknowledgement against the persisted comment
    assert (publisher_exit, fake.posts, repeated["action"], repeated["post_issued"]) == (0, 1, "acknowledged", False)


def test_publication_disabled_validates_but_never_posts(tmp_path, capsys):
    """The commissioning state (owner ruling 2026-10-01, step 2): the reviewed code runs, validates the receipt, and
    writes its outcome record -- but no destination lookup, no history, no POST. BOTH jobs read the SAME checked-out
    configuration, so the checker produces its receipt under the same (disabled) deployment: the deployment digest is part
    of the bound policy, and a receipt from another deployment would correctly fail binding."""
    doc = json.loads((ROOT / dep.CONFIG_PATH).read_text(encoding="utf-8"))
    doc["publication_enabled"] = False
    root = tmp_path / "trusted"
    (root / "configs").mkdir(parents=True)
    (root / dep.CONFIG_PATH).write_bytes(json.dumps(doc).encode("ascii"))
    _cli().main(["--run-id", str(RUN_ID), "--run-attempt", "1", "--verdict", str(tmp_path / "v.json"), "--receipt",
                 str(tmp_path / "r.json"), "--checker-commit", SHA, "--evaluation-run-id", str(CURRENT), "--evaluation-attempt", "1"],
                fetch=_serve(), read_blob=read_blob, now=NOW, current=rv.current_reconstruction(ROOT), deployment_root=root)
    receipt_b64 = base64.b64encode((tmp_path / "r.json").read_bytes()).decode("ascii")
    fake = Fake()
    outcome = tmp_path / "outcome.json"
    code = PUB.main(["--event", "workflow_run", "--source-run-id", str(RUN_ID), "--source-attempt", "1", "--current-run-id",
                     str(CURRENT), "--current-attempt", "1", "--workflow-sha", SHA, "--outcome", str(outcome)],
                    request=fake, receipt_b64=receipt_b64, clock=lambda: NOW, deployment_root=root)
    record = json.loads(outcome.read_text(encoding="ascii"))
    assert (code, fake.posts, record["action"], record["reason"], record["post_issued"]) == (0, 0, "preview", "publication_disabled", False)
    assert [u for _, u in fake.calls] == [BASE + "/actions/runs/{}/attempts/1".format(RUN_ID)]


def test_a_deployment_refusal_still_writes_a_no_post_record_the_history_reads_as_no_dispatch(tmp_path, capsys):
    """2026-10-01 (found by qualification, live run 36846920781): the deployment was loaded OUTSIDE the try, so a refusal
    -- a DEFINITE no-attempt -- left NO outcome record, and every later attempt for that source run read UNKNOWN."""
    doc = json.loads((ROOT / dep.CONFIG_PATH).read_text(encoding="utf-8"))
    doc["trusted_author_id"] = None
    root = tmp_path / "trusted"
    (root / "configs").mkdir(parents=True)
    (root / dep.CONFIG_PATH).write_bytes(json.dumps(doc).encode("ascii"))
    outcome, fake = tmp_path / "outcome.json", Fake()
    with pytest.raises(dep.DeploymentError) as exc:
        PUB.main(["--event", "workflow_run", "--source-run-id", str(RUN_ID), "--source-attempt", "1", "--current-run-id",
                  str(CURRENT), "--current-attempt", "1", "--workflow-sha", SHA, "--outcome", str(outcome)],
                 request=fake, receipt_b64="", clock=lambda: NOW, deployment_root=root)
    assert exc.value.code == "deployment.unresolved" and fake.calls == []
    assert outcome.is_file(), "NO outcome record was written"
    record = json.loads(outcome.read_text(encoding="ascii"))
    assert (record["post_issued"], record["delivery_id"]) == (False, "")
    printed = capsys.readouterr().out                       # the job LOG is the journal (C2 repairs 3)
    log = "".join(TS + line + "\n" for line in printed.splitlines())
    assert gh.read_journal(log, "a" * 64) is False           # the REAL reader: the refusal is a definite no-POST


def test_the_journal_line_is_printed_after_the_gate_and_before_the_transport(tmp_path, receipt_b64, monkeypatch):
    """C2 repairs 3: C2-ATTEMPT is the LAST thing before the transport -- printed only once the freshness gate passed --
    and C2-OUTCOME follows in the finally. The recorded order of prints and requests must show exactly that."""
    events, fake = [], Fake()

    def recording(method, url, body=None, *, allow_redirect=False):
        events.append(("request", method))
        return fake(method, url, body, allow_redirect=allow_redirect)

    class Out:
        def write(self, text):
            for line in text.splitlines():
                if line.startswith(("C2-ATTEMPT", "C2-OUTCOME", "RESULT")):
                    events.append(("print", line.split(" ")[0]))
            return len(text)

        def flush(self):
            pass
    monkeypatch.setattr("sys.stdout", Out())
    outcome = tmp_path / "outcome.json"
    code = PUB.main(["--event", "workflow_run", "--source-run-id", str(RUN_ID), "--source-attempt", "1", "--current-run-id",
                     str(CURRENT), "--current-attempt", "1", "--workflow-sha", SHA, "--outcome", str(outcome)],
                    request=recording, receipt_b64=receipt_b64, clock=lambda: NOW)
    first = [i for i, e in enumerate(events) if e == ("print", "C2-ATTEMPT")]
    assert code == 0 and len(first) == 1
    assert events[first[0]:] == [("print", "C2-ATTEMPT"), ("request", "POST"), ("print", "C2-OUTCOME"), ("print", "RESULT")]


def test_a_gate_refusal_prints_no_attempt_line(capsys):
    """A refused gate raises BEFORE the print: a refused attempt never claims to have entered the transport."""
    entered = []

    class Inner:
        def create_once(self, body, *, before_send):
            before_send()
            entered.append("transport")

    def refuse():
        raise c2.PostNotAttempted("receipt.needs_reverification", 901.0)
    with pytest.raises(c2.PostNotAttempted):
        PUB.JournalChannel(Inner(), "a" * 64).create_once("x", before_send=refuse)
    assert entered == [] and "C2-ATTEMPT" not in capsys.readouterr().out


# ---- Owner decision 2026-12-02 (issue #27 stays open as the decision register; C2 maintenance) ------------------------------

LISTING = ("GET", BASE + "/issues?labels=source-monitor-alert&state=open&per_page=100")


def test_retitled_decision_register_accepts_automatic_publication(tmp_path, receipt_b64):
    """The title is outside the destination check: a retitled register still receives exactly one POST."""
    fake = Fake()
    issue = json.loads(fake.routes[("GET", ISSUE)])
    issue["title"] = "Source monitor — verified decisions and publication history"
    fake.routes[("GET", ISSUE)] = json.dumps(issue).encode("utf-8")
    exit_code, outcome = publish(tmp_path, fake, receipt_b64)
    assert (exit_code, fake.posts, outcome["post_issued"], outcome["action"], outcome["reason"]) == (0, 1, True, "acknowledged", "created")


@pytest.mark.parametrize("case, listing, issue_patch, code", [
    ("register closed", [], None, "destination.missing"),
    ("a second open labelled issue", [{"id": PIN.issue_id, "number": 27}, {"id": 1, "number": 99}], None, "destination.ambiguous"),
    ("another issue labelled instead", [{"id": 1, "number": 99}], None, "destination.changed"),
    ("listed but read back closed", None, {"state": "closed"}, "destination.changed"),
])
def test_an_unavailable_register_records_its_refusal_code_and_no_post(tmp_path, capsys, receipt_b64, case, listing, issue_patch, code):
    """The specific pre-POST refusal is in the machine-readable outcome (it was "delivery_did_not_return"), the step still
    fails, nothing was sent, and the journal the history reads stays a definite no-dispatch."""
    fake = Fake()
    if listing is not None:
        fake.routes[LISTING] = json.dumps(listing).encode()
    if issue_patch is not None:
        issue = json.loads(fake.routes[("GET", ISSUE)])
        issue.update(issue_patch)
        fake.routes[("GET", ISSUE)] = json.dumps(issue).encode()
    with pytest.raises(c2.Refusal) as exc:
        publish(tmp_path, fake, receipt_b64)
    assert exc.value.code == code, case
    assert fake.posts == 0
    outcome = json.loads((tmp_path / "outcome.json").read_bytes())
    assert outcome == {"schema": gh.OUTCOME_SCHEMA, "schema_version": 1, "delivery_id": "", "post_issued": False,
                       "action": "blocked", "reason": code}
    log = "".join(TS + line + "\n" for line in capsys.readouterr().out.splitlines())
    assert gh.read_journal(log, "a" * 64) is False


def test_a_deployment_refusal_records_its_code(tmp_path, capsys):
    doc = json.loads((ROOT / dep.CONFIG_PATH).read_text(encoding="utf-8"))
    doc["trusted_author_id"] = None
    root = tmp_path / "trusted"
    (root / "configs").mkdir(parents=True)
    (root / dep.CONFIG_PATH).write_bytes(json.dumps(doc).encode("ascii"))
    outcome = tmp_path / "outcome.json"
    with pytest.raises(dep.DeploymentError):
        PUB.main(["--event", "workflow_run", "--source-run-id", str(RUN_ID), "--source-attempt", "1", "--current-run-id",
                  str(CURRENT), "--current-attempt", "1", "--workflow-sha", SHA, "--outcome", str(outcome)],
                 request=Fake(), receipt_b64="", clock=lambda: NOW, deployment_root=root)
    record = json.loads(outcome.read_text(encoding="ascii"))
    assert (record["action"], record["reason"], record["post_issued"]) == ("blocked", "deployment.unresolved", False)


def test_an_exception_without_a_code_is_named_by_its_type(tmp_path, receipt_b64):
    fake = Fake()
    fake.routes[LISTING] = b"not json"
    with pytest.raises(Exception) as exc:
        publish(tmp_path, fake, receipt_b64)
    record = json.loads((tmp_path / "outcome.json").read_text(encoding="ascii"))
    expected = getattr(exc.value, "code", None) or "exception." + type(exc.value).__name__
    assert (record["action"], record["reason"], record["post_issued"], fake.posts) == ("blocked", expected, False, 0)


def test_a_bypassed_gate_keeps_unknown_and_names_the_code(tmp_path, receipt_b64, monkeypatch):
    """After the gate a POST may have been issued: the action stays "unknown" (never "blocked"), post_issued stays true."""
    fake = Fake()

    def ungated(self, body, *, before_send):
        row = {"id": 5000, "user": {"id": PIN.author_id}, "body": body, "issue_url": ISSUE}
        fake.calls.append(("POST", ISSUE + "/comments"))
        fake.comments.append(row)
        return self._comment(row)
    monkeypatch.setattr(gh.CommentChannel, "create_once", ungated)
    with pytest.raises(c2.Refusal) as exc:
        publish(tmp_path, fake, receipt_b64)
    record = json.loads((tmp_path / "outcome.json").read_text(encoding="ascii"))
    assert exc.value.code == "post.gate_bypassed"
    assert (record["action"], record["reason"], record["post_issued"]) == ("unknown", "post.gate_bypassed", True)
