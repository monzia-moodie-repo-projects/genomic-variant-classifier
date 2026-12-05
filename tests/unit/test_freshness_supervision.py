"""test_freshness_supervision.py -- Monzia Moodie

AMS-M2 (2026-12-05): the scheduled data-freshness job must be able to FAIL. MEASURED at 674a58bc:
scripts/run_data_freshness.py returned 0 unconditionally, and the detector called a first observation a change,
so the hosted runner -- which starts with no state -- reported every probeable source "changed" every week and
exited 0. Each test below is written as a refusal: the subject must fail when it should.

The verdict is the source monitor's own supervisor (source_monitor.monitor_supervisor): no new vocabulary.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from genomic_variant_classifier.agent_layer.agents import database_freshness_detector as D
from genomic_variant_classifier.monitoring import freshness_supervision as FS
from genomic_variant_classifier.monitoring import registry as R
from genomic_variant_classifier.source_monitor.monitor_supervisor import Health, SupervisorFinding
from genomic_variant_classifier.source_monitor.reason_catalog import Reason

_REPO = Path(__file__).resolve().parents[2]
REQUIRED = tuple(s.key for s in R.probeable())


def _entry(key, status, previous=None, current=None, error_type=None):
    return {"key": key, "status": status, "previous": previous, "current": current, "detail": "test",
            "error_type": error_type}


def _all(status, **kw):
    return {"action": "registry_freshness_scan", "upstream": [_entry(k, status, **kw) for k in REQUIRED]}


# -- the policy ---------------------------------------------------------------------------------------------------

def test_required_targets_are_the_registry_probeable_sources_and_manual_sources_are_named_not_monitored():
    assert FS.required_targets() == REQUIRED and len(REQUIRED) > 0
    assert set(FS.required_targets()).isdisjoint(FS.not_monitored())
    assert set(FS.required_targets()) | set(FS.not_monitored()) == {s.key for s in R.all_sources()}


def test_the_profile_recognizes_the_whole_catalog_and_permits_only_what_the_mapping_emits():
    assert FS.FRESHNESS_PROFILE.known_codes == frozenset(r.value for r in Reason)
    assert FS.FRESHNESS_PROFILE.allowed_codes == frozenset({
        "transport.unreachable", "transport.timeout", "response.json_syntax", "response.unexpected_shape",
        "config.baseline_absent", "config.invalid_baseline"})


def test_an_absent_baseline_is_its_own_reason_not_an_invalid_one():
    assert Reason.CONFIG_BASELINE_ABSENT.value == "config.baseline_absent"
    assert Reason.CONFIG_BASELINE_ABSENT is not Reason.CONFIG_INVALID_BASELINE


# -- the three-way projection -------------------------------------------------------------------------------------

def test_every_source_unchanged_exits_0():
    report = FS.supervise_agent_result(_all(D.UNCHANGED, previous="a", current="a"))
    assert report.exit_code == 0 and report.supervisor_findings == () and report.unqualified == ()


def test_one_change_exits_1_and_names_both_fingerprints():
    res = _all(D.UNCHANGED, previous="a", current="a")
    res["upstream"][0] = _entry(REQUIRED[0], D.CHANGED, previous="a", current="b")
    report = FS.supervise_agent_result(res)
    assert report.exit_code == 1
    assert report.review_findings == ((REQUIRED[0], "upstream fingerprint changed: 'a' -> 'b'"),)


def test_the_hosted_runner_case_first_observations_everywhere_exits_2_not_0():
    """THE INVERTED WITNESS. At 674a58bc this exact situation printed changes=7 and exited 0."""
    report = FS.supervise_agent_result(_all(D.FIRST_OBSERVATION, current="fp"))
    assert report.exit_code == 2
    assert all(r.health is Health.INCOMPLETE and r.reason is Reason.CONFIG_BASELINE_ABSENT for r in report.results)
    assert report.review_findings == ()        # a first observation is not a change


@pytest.mark.parametrize("error_type, reason", [
    ("TimeoutError", Reason.TRANSPORT_TIMEOUT),
    ("JSONDecodeError", Reason.RESPONSE_JSON_SYNTAX),
    ("URLError", Reason.TRANSPORT_UNREACHABLE),
    ("OSError", Reason.TRANSPORT_UNREACHABLE),
    (None, Reason.RESPONSE_UNEXPECTED_SHAPE),
])
def test_an_unreachable_source_exits_2_with_the_observed_condition(error_type, reason):
    res = _all(D.UNCHANGED, previous="a", current="a")
    res["upstream"][0] = _entry(REQUIRED[0], D.UNREACHABLE, previous="a", error_type=error_type)
    report = FS.supervise_agent_result(res)
    assert report.exit_code == 2
    failed = [r for r in report.results if r.health is Health.FAILED]
    assert [(r.target, r.reason) for r in failed] == [(REQUIRED[0], reason)]


def test_a_change_beside_an_unreachable_source_exits_2_and_keeps_the_change():
    res = _all(D.UNCHANGED, previous="a", current="a")
    res["upstream"][0] = _entry(REQUIRED[0], D.CHANGED, previous="a", current="b")
    res["upstream"][1] = _entry(REQUIRED[1], D.UNREACHABLE, error_type="OSError")
    report = FS.supervise_agent_result(res)
    assert report.exit_code == 2 and len(report.review_findings) == 1


# -- nothing is guessed from a missing or malformed result --------------------------------------------------------

@pytest.mark.parametrize("agent_result", [
    None,
    {"action": "error", "error": "boom"},
    {"action": "registry_freshness_scan", "sources": 24, "changes_detected": 0},   # counts cannot be supervised
    {"action": "registry_freshness_scan", "upstream": "not a list"},
])
def test_an_agent_that_raised_or_reported_no_per_source_result_exits_2(agent_result):
    report = FS.supervise_agent_result(agent_result)
    assert report.exit_code == 2
    kinds = [f.kind for f in report.supervisor_findings]
    assert kinds.count(SupervisorFinding.TARGET_ABSENT) == len(REQUIRED)
    assert SupervisorFinding.RESULT_MALFORMED in kinds


def test_a_required_source_the_result_omits_is_absent():
    res = _all(D.UNCHANGED, previous="a", current="a")
    del res["upstream"][0]
    report = FS.supervise_agent_result(res)
    assert report.exit_code == 2
    assert [f.detail for f in report.supervisor_findings
            if f.kind is SupervisorFinding.TARGET_ABSENT] == ["target {!r}".format(REQUIRED[0])]


def test_an_unknown_status_for_a_required_source_is_malformed_and_absent():
    res = _all(D.UNCHANGED, previous="a", current="a")
    res["upstream"][0] = _entry(REQUIRED[0], "probably_fine")
    report = FS.supervise_agent_result(res)
    kinds = {f.kind for f in report.supervisor_findings}
    assert report.exit_code == 2 and {SupervisorFinding.RESULT_MALFORMED, SupervisorFinding.TARGET_ABSENT} <= kinds


def test_manual_sources_are_skipped_but_a_probed_result_for_an_unrequired_source_is_undeclared():
    manual = FS.not_monitored()[0]
    res = _all(D.UNCHANGED, previous="a", current="a")
    res["upstream"].append(_entry(manual, D.MANUAL_SKIP))
    assert FS.supervise_agent_result(res).exit_code == 0
    res["upstream"][-1] = _entry(manual, D.UNCHANGED, previous="a", current="a")
    report = FS.supervise_agent_result(res)
    assert report.exit_code == 2
    assert [f.kind for f in report.supervisor_findings] == [SupervisorFinding.TARGET_UNDECLARED]


def test_the_report_document_names_what_was_not_monitored():
    doc = FS.report_document(FS.supervise_agent_result(_all(D.UNCHANGED, previous="a", current="a")))
    assert doc["schema"] == "gvc.monitor-run-report" and doc["exit_code"] == 0
    assert doc["not_monitored"] == list(FS.not_monitored())
    assert doc["producer"]["profile_id"] == "data-freshness"


# -- the baseline file --------------------------------------------------------------------------------------------

def _baseline(tmp_path, doc, raw=None):
    p = tmp_path / "baseline.json"
    p.write_bytes(raw if raw is not None else json.dumps(doc).encode())
    return p


def _good(fps=None):
    return {"schema": FS.BASELINE_SCHEMA, "schema_version": 1, "fingerprints": fps or {REQUIRED[0]: "fp"}}


def test_a_valid_partial_baseline_loads(tmp_path):
    assert FS.load_baseline(_baseline(tmp_path, _good())) == {REQUIRED[0]: "fp"}


@pytest.mark.parametrize("mutate, raw", [
    (lambda d: d.update(extra=1), None),
    (lambda d: d.update(schema="other"), None),
    (lambda d: d.update(schema_version=True), None),
    (lambda d: d.update(schema_version=2), None),
    (lambda d: d.update(fingerprints=[]), None),
    (lambda d: d["fingerprints"].update({REQUIRED[0]: ""}), None),
    (lambda d: d["fingerprints"].update({REQUIRED[0]: 5}), None),
    (lambda d: d["fingerprints"].update(not_a_source="x"), None),
    (None, b'{"schema": "a", "schema": "b", "schema_version": 1, "fingerprints": {}}'),
    (None, b"\xff\xfe not json"),
])
def test_a_defective_baseline_is_refused(tmp_path, mutate, raw):
    doc = _good()
    if mutate is not None:
        mutate(doc)
    with pytest.raises(FS.BaselineError):
        FS.load_baseline(_baseline(tmp_path, doc, raw))


def test_an_unreadable_baseline_is_refused(tmp_path):
    with pytest.raises(FS.BaselineError):
        FS.load_baseline(tmp_path / "missing.json")


def test_a_manual_source_in_the_baseline_is_refused(tmp_path):
    doc = _good({FS.not_monitored()[0]: "fp"})
    with pytest.raises(FS.BaselineError):
        FS.load_baseline(_baseline(tmp_path, doc))


# -- the script, end to end, hermetic -----------------------------------------------------------------------------

def _script():
    spec = importlib.util.spec_from_file_location("run_data_freshness_under_test",
                                                  _REPO / "scripts" / "run_data_freshness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def hermetic(tmp_path, monkeypatch):
    from genomic_variant_classifier.agent_layer import shared_state
    from genomic_variant_classifier.agent_layer.agents import database_freshness_monitor_agent as M
    monkeypatch.setattr(shared_state, "_DEFAULT_STATE_FILE", tmp_path / "default_state.json")
    monkeypatch.setattr(M, "DATA_FRESHNESS_REPORT_DIR", tmp_path / "reports")
    probes = []

    def install(fingerprint_of):
        def probe(source):
            probes.append(source.key)
            return fingerprint_of(source.key), "planted"
        monkeypatch.setattr(D, "_default_probe", probe)
        return probes
    return install


def test_the_script_on_a_stateless_runner_exits_2(tmp_path, hermetic, capsys):
    """THE INVERTED WITNESS of the script: no state, no baseline. At 674a58bc: exit 0."""
    hermetic(lambda key: "fp-" + key)
    out = tmp_path / "sup.json"
    assert _script().main(["--report-json", str(out)]) == 2
    doc = json.loads(out.read_text())
    assert doc["exit_code"] == 2 and {r["reason"] for r in doc["results"]} == {"config.baseline_absent"}
    assert "FRESHNESS EXIT=2" in capsys.readouterr().out


def test_the_script_with_a_matching_baseline_exits_0(tmp_path, hermetic):
    hermetic(lambda key: "fp-" + key)
    base = _baseline(tmp_path, _good({k: "fp-" + k for k in REQUIRED}))
    assert _script().main(["--baseline", str(base), "--report-json", str(tmp_path / "s.json")]) == 0


def test_the_script_with_one_changed_source_exits_1(tmp_path, hermetic):
    hermetic(lambda key: "fp-" + key)
    fps = {k: "fp-" + k for k in REQUIRED}
    fps[REQUIRED[0]] = "older"
    base = _baseline(tmp_path, _good(fps))
    assert _script().main(["--baseline", str(base), "--report-json", str(tmp_path / "s.json")]) == 1


def test_a_refused_baseline_exits_2_before_any_probe(tmp_path, hermetic):
    probes = hermetic(lambda key: "fp")
    base = _baseline(tmp_path, None, raw=b"{}")
    out = tmp_path / "s.json"
    assert _script().main(["--baseline", str(base), "--report-json", str(out)]) == 2
    assert probes == []
    doc = json.loads(out.read_text())
    assert doc["producer"]["baseline_refusal"] and {r["reason"] for r in doc["results"]} == {"config.invalid_baseline"}


def test_a_baseline_with_a_real_run_is_refused(tmp_path, hermetic):
    probes = hermetic(lambda key: "fp")
    base = _baseline(tmp_path, _good())
    assert _script().main(["--baseline", str(base), "--no-dry-run"]) == 2
    assert probes == []


def test_an_agent_that_raises_makes_the_script_exit_2(tmp_path, hermetic, monkeypatch):
    hermetic(lambda key: "fp")
    from genomic_variant_classifier.agent_layer.agents import database_freshness_monitor_agent as M

    def boom(self, dry_run=False):
        raise RuntimeError("planted")
    monkeypatch.setattr(M.DatabaseFreshnessMonitorAgent, "run", boom)
    assert _script().main(["--report-json", str(tmp_path / "s.json")]) == 2
