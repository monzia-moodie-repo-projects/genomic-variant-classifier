"""test_ams_m1_containment.py -- Monzia Moodie

AMS-M1 (Agent Management Science unit M1): the containment repairs of the agent layer, one inverted test or more
for every Critical and High finding of the AMS-M0 census (CENSUS_2026-12-05_AMS-M0_agent-layer-defects_6641882d).
Each test below FAILS on commit 6641882d (where the census witnessed the defect through the production entry
points) and passes after the repair. The witness each test inverts is named in its docstring (W01 to W26).

  F01  run telemetry recorded every status-reporting agent as "ok"           (High)
  F02  run_agents exited 0 after a failed agent and after a not-found id     (High)
  F04  a corrupt state file read as the default state and was overwritten   (Critical)
  F05  concurrent senders lost messages: no lock around read-modify-write    (High)
  F06  the human-approval switch failed open on '1', 'yes', 'on', 'TRUE '   (High)
  F10  TrainingLifecycleAgent announced a pre-existing checkpoint as trained (Critical)
  F11  dry runs consumed fingerprints, intervals, candidates and read-marks  (High)
  F12  producer and consumer payload contracts disagreed                     (High)
  F14  a failed SHAP audit was reported as a clean one                       (High)
  F15  cross-sample dispersion was flagged as importance instability         (High)
  F17  the ClinVar header check could never fire                             (High)
  F20  drift detectors reported green when nothing was measured              (High)

Hermetic: every test uses tmp_path for state, reports and working directory; no test reaches the network.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import genomic_variant_classifier
from genomic_variant_classifier.agent_layer import message_bus as MB
from genomic_variant_classifier.agent_layer.shared_state import SharedState
from genomic_variant_classifier.state.json_state_store import StateCorruptionError
from genomic_variant_classifier.repository_hygiene.child_output import report as child_report
from genomic_variant_classifier.deps.wmi_containment import verification_child_argv

_SRC = str(Path(genomic_variant_classifier.__file__).resolve().parents[1])


def _state(tmp_path, name="state.json") -> SharedState:
    return SharedState(state_file=tmp_path / name)


def _child_env() -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = _SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


# ============================================================================================ F01 telemetry outcome
def test_f01_drift_pipeline_telemetry_records_what_each_agent_reported(tmp_path, monkeypatch):
    """W01: the ten drift monitors report under 'status' ('awaiting_baseline' here: no baselines in an empty
    working directory); telemetry recorded each as 'ok'."""
    from genomic_variant_classifier.agent_layer.orchestrator import Orchestrator
    monkeypatch.chdir(tmp_path)
    st = _state(tmp_path)
    res = Orchestrator(st, dry_run=False).run_pipeline("drift")
    runs = st.get_section("agent_runs")
    assert len(res) == 10
    for agent, result in res.items():
        assert "action" not in result and "status" in result, agent
        assert runs[agent][-1]["status"] == result["status"], (agent, runs[agent][-1])
        assert runs[agent][-1]["outcome_key"] == "status", agent
    assert {r["status"] for r in res.values()} == {"awaiting_baseline"}


def test_f01_red_severity_and_degraded_status_reach_telemetry_and_agent_ops(tmp_path):
    """W01: a red schema drift and a 'degraded' version monitor were recorded 'ok', so AgentOps never saw them."""
    from genomic_variant_classifier.agent_layer.orchestrator import Orchestrator
    from genomic_variant_classifier.evaluation import agent_ops_detector as AO
    st = _state(tmp_path)
    orch = Orchestrator(st, dry_run=False)
    orch._record_run_telemetry("SchemaDriftMonitorAgent", {"status": "ok", "severity": "red"}, 1.0, None)
    orch._record_run_telemetry("VersionMonitorAgent", {"status": "degraded", "n_checks_failed": 3}, 1.0, None)
    orch._record_run_telemetry("NoVocabularyAgent", {"something": 1}, 1.0, None)
    runs = st.get_section("agent_runs")
    assert runs["SchemaDriftMonitorAgent"][-1]["severity"] == "red"
    assert runs["VersionMonitorAgent"][-1]["status"] == "degraded"
    assert runs["NoVocabularyAgent"][-1]["status"] == "unreported"      # never invented as "ok"
    flags = AO.analyze(st.load())["flags"]
    assert any(f.startswith("AGENT_SEVERITY_RED[SchemaDriftMonitorAgent]") for f in flags), flags
    assert any(f.startswith("AGENT_DEGRADED[VersionMonitorAgent]") for f in flags), flags


# ============================================================================================ F02 exit status
class _Boom:
    def __init__(self, state):
        pass

    def run(self, dry_run=False):
        raise RuntimeError("planted failure")


def _cli(monkeypatch, tmp_path, argv, registry_extra=None):
    from genomic_variant_classifier.agent_layer import orchestrator as O, run_agents as RA
    monkeypatch.setattr(RA, "SharedState", lambda: SharedState(state_file=tmp_path / "state.json"))
    if registry_extra:
        real = O.Orchestrator._register_agents

        def reg(self):
            real(self)
            self._agent_registry.update(registry_extra)
        monkeypatch.setattr(O.Orchestrator, "_register_agents", reg)
    monkeypatch.setattr(sys, "argv", ["run_agents", *argv])
    with pytest.raises(SystemExit) as exc:
        RA.main()
    return exc.value.code


def test_f02_a_pipeline_whose_agent_raised_exits_nonzero_and_says_error(tmp_path, monkeypatch, capsys):
    """W02: run_agents.main exited 0 and the summary printed '[OK] FinOpsAdvisorAgent ... action=error'."""
    from genomic_variant_classifier.agent_layer import orchestrator as O
    records = []

    class _Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())
    h = _Keep()
    O.logger.addHandler(h)
    try:
        code = _cli(monkeypatch, tmp_path, ["--pipeline", "finops"], {"FinOpsAdvisorAgent": _Boom})
    finally:
        O.logger.removeHandler(h)
    assert code == 1
    assert "FAILED" in capsys.readouterr().err
    summary = [m for m in records if "FinOpsAdvisorAgent" in m and "action=" in m]
    assert summary and summary[-1].lstrip().startswith("[ERROR]"), summary


@pytest.mark.parametrize("argv", [["--resolve", "99"], ["--approve-msg", "deadbeef"], ["--reject-msg", "deadbeef"],
                                  ["--mark-candidate", "5"]])
def test_f02_a_command_on_an_identifier_that_does_not_exist_exits_nonzero(tmp_path, monkeypatch, argv):
    """W02: approve, reject, resolve and mark exited 0 when the identifier was not found."""
    assert _cli(monkeypatch, tmp_path, argv) == 1


# ============================================================================================ F04 corruption raises
@pytest.mark.parametrize("damage", ["truncated", "not_an_object"])
def test_f04_a_damaged_state_file_raises_and_is_never_overwritten(tmp_path, damage):
    """W04: a truncated file read as the DEFAULT state, and the next ordinary write replaced it: every review
    item, message and ScienceClaw ledger row was lost, and verify_chain() then passed on the empty ledger."""
    from genomic_variant_classifier.agent_layer.science_claw import ScienceClawLedger
    st = _state(tmp_path)
    st.add_review_item("item before corruption")
    ScienceClawLedger(st).record("artifact-1", "Producer", "a" * 64, "/x")
    sf = tmp_path / "state.json"
    damaged = sf.read_bytes()[:-40] if damage == "truncated" else b"[1, 2, 3]\n"
    sf.write_bytes(damaged)
    with pytest.raises(StateCorruptionError):
        st.load()
    for write in (lambda: st.update_section("training", {"last_run": "after"}),
                  lambda: st.add_review_item("another"),
                  lambda: MB.MessageBus(st).send("A", "B", MB.FEATURE_CANDIDATE_ADDED,
                                                 {"candidate_name": "X", "literature_source": "PubMed"})):
        with pytest.raises(StateCorruptionError):
            write()
    assert sf.read_bytes() == damaged                         # the evidence is left for the operator


# ============================================================================================ F05 one locked write
_SENDER = """
import sys, logging
logging.disable(logging.CRITICAL)
from genomic_variant_classifier.agent_layer.shared_state import SharedState
from genomic_variant_classifier.agent_layer.message_bus import MessageBus
b = MessageBus(SharedState(state_file=sys.argv[1]))
for i in range(int(sys.argv[3])):
    b.send(sys.argv[2], "TrainingLifecycleAgent", "FEATURE_CANDIDATE_ADDED",
           {"candidate_name": "c%d" % i, "literature_source": sys.argv[2]})
"""


def test_f05_two_concurrent_senders_lose_no_message(tmp_path):
    """W05: two processes sending 150 messages each stored 147 of 300 (the bus read, modified and rewrote the
    whole file without a lock), and seq values were duplicated."""
    sf = tmp_path / "state.json"
    _state(tmp_path).save({"agent_messages": {}})
    per = 100
    procs = [subprocess.Popen(verification_child_argv("-c", _SENDER, str(sf), f"P{k}", str(per), interpreter_flags=("-B",))[0], env=_child_env())
             for k in range(2)]
    codes = [p.wait(timeout=600) for p in procs]
    assert codes == [0, 0]
    msgs = json.loads(sf.read_text(encoding="utf-8"))["agent_messages"]["TrainingLifecycleAgent"]
    assert len(msgs) == 2 * per
    assert sorted(m["seq"] for m in msgs) == list(range(2 * per))
    assert {m["payload"]["literature_source"] for m in msgs} == {"P0", "P1"}


def test_f05_a_nested_read_modify_write_raises_instead_of_losing_the_inner_write(tmp_path):
    st = _state(tmp_path)
    with pytest.raises(RuntimeError, match="nested read-modify-write"):
        st.mutate(lambda s: st.update_section("training", {"x": 1}))


def test_f05_a_writer_that_cannot_get_the_lock_raises_and_writes_nothing(tmp_path):
    hold = """
import sys, time
from genomic_variant_classifier.agent_layer.shared_state import SharedState
SharedState(state_file=sys.argv[1]).mutate(lambda s: (print("HELD", flush=True), time.sleep(30)))
"""
    sf = tmp_path / "state.json"
    p = subprocess.Popen(verification_child_argv("-c", hold, str(sf), interpreter_flags=("-B",))[0], env=_child_env(), stdout=subprocess.PIPE,
                         text=True)
    try:
        assert p.stdout.readline().strip() == "HELD"
        quick = SharedState(state_file=sf, lock_timeout_s=0.5)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            quick.update_section("training", {"x": 1})
        assert time.monotonic() - t0 < 10
    finally:
        p.kill()
        p.wait(timeout=60)
        p.stdout.close()
    assert not sf.exists()


# ============================================================================================ F06 approval fails closed
def _approval(value):
    code = ("from genomic_variant_classifier.agent_layer import config; "
            "print(config.REQUIRE_HUMAN_APPROVAL)")
    env = _child_env()
    env["GVC_REQUIRE_HUMAN_APPROVAL"] = value
    return subprocess.run(verification_child_argv("-c", code, interpreter_flags=("-B",))[0], env=env, capture_output=True, text=True, timeout=300)


def test_f06_the_approval_switch_fails_closed():
    """W06: GVC_REQUIRE_HUMAN_APPROVAL set to '1', 'yes', 'on' or 'TRUE ' DISABLED human approval."""
    for value in ("1", "yes", "on", "TRUE ", "true"):
        r = _approval(value)
        assert r.returncode == 0 and r.stdout.strip() == "True", child_report(r, "approval switch {!r}".format(value))
    for value in ("0", "no", "off", " False"):
        r = _approval(value)
        assert r.returncode == 0 and r.stdout.strip() == "False", child_report(r, "approval switch {!r}".format(value))
    r = _approval("ture")
    assert r.returncode != 0 and "GVC_REQUIRE_HUMAN_APPROVAL" in r.stderr


# ============================================================================================ F10 no fabricated retrain
def test_f10_an_approved_retrain_announces_no_checkpoint_it_did_not_produce(tmp_path, monkeypatch):
    """W10: with a 90-day-old .pt in CHECKPOINT_DIR, the agent returned retrained=True and announced that file as
    CHECKPOINT_READY with ewc_applied=True and trained_at=now. No training ran."""
    from genomic_variant_classifier.agent_layer.agents import training_lifecycle_agent as T
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    old = cp / "model_2026-06-01.pt"
    old.write_bytes(b"an old checkpoint")
    os.utime(old, (time.time() - 90 * 86400,) * 2)
    monkeypatch.setattr(T, "CHECKPOINT_DIR", cp)
    st = _state(tmp_path)
    agent = T.TrainingLifecycleAgent(st)
    mid = agent._bus.send("DataFreshnessAgent", "TrainingLifecycleAgent", MB.DATA_UPDATED,
                          {"source": "ClinVar", "ingest_approved": True})
    agent._bus.approve(mid)
    monkeypatch.setattr(agent, "_require_approval", lambda prompt, dry_run=False: True)
    res = agent.run(dry_run=False)
    assert res["retrain_triggered"] is True
    assert res["retrained"] is False and res["training_executed"] is False and res["checkpoint"] is None
    assert agent._bus.get_inbox("InterpretabilityAgent") == []
    training = st.get_section("training")
    assert training["last_checkpoint"] is None and training["last_run"] is None     # the defaults, untouched
    assert "retrain_requested_at" in training
    assert any("Nothing was trained" in i["message"] for i in st.unresolved_review_items())


# ============================================================================================ F11 dry runs consume nothing
def test_f11_a_training_lifecycle_dry_run_leaves_its_inbox_for_the_real_run(tmp_path):
    """W11: a dry run marked the inbox read (and wrote candidates), so the next real run processed nothing."""
    from genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent import TrainingLifecycleAgent
    st = _state(tmp_path)
    agent = TrainingLifecycleAgent(st)
    mid = agent._bus.send("LiteratureScoutAgent", "TrainingLifecycleAgent", MB.FEATURE_CANDIDATE_ADDED,
                          {"candidate_name": "X", "literature_source": "PubMed"})
    dry = agent.run(dry_run=True)
    assert dry["inbox_processed"] == 0
    assert [m for m in agent._bus.get_inbox("TrainingLifecycleAgent") if m["id"] == mid][0]["read"] is False
    assert st.get_section("training").get("pending_feature_candidates") is None
    real = agent.run(dry_run=False)
    assert real["inbox_processed"] == 1
    assert [c["name"] for c in st.get_section("training")["pending_feature_candidates"]] == ["X"]


def test_f11_a_database_monitor_dry_run_stores_no_fingerprint(tmp_path):
    """W14: a dry run stored the new upstream fingerprint, so the next real run saw 'unchanged' and never sent
    DATA_UPDATED."""
    from genomic_variant_classifier.agent_layer.agents import database_freshness_monitor_agent as M
    from genomic_variant_classifier.monitoring import registry as R
    src = [s for s in R.all_sources() if s.check is not R.Check.MANUAL and s.upstream_url][0]
    st = _state(tmp_path)
    st.update_section("database_freshness", {src.key: {"last_seen": "release-1"}})

    def probe(s):
        return ("release-2" if s.key == src.key else "steady", "planted")
    agent = M.DatabaseFreshnessMonitorAgent(st, probe=probe, root=str(tmp_path),
                                            report_dir=str(tmp_path / "reports"))
    agent.run(dry_run=True)
    assert st.get_section("database_freshness")[src.key] == {"last_seen": "release-1"}
    agent._require_approval = lambda prompt, dry_run=False: False
    real = agent.run(dry_run=False)
    assert real["changes_detected"] >= 1
    sent = [m for m in agent._bus.get_inbox("TrainingLifecycleAgent") if m["payload"]["source"] == src.key]
    assert len(sent) == 1
    assert sent[0]["payload"]["ingest_approved"] is False      # F12: stated, and true


def test_f11_a_data_freshness_dry_run_stores_no_fingerprint_and_nothing_is_called_triggered(tmp_path, monkeypatch):
    """W15: a dry run stored the new ClinVar file name (the change was consumed), and an approved ingest reported
    triggered=True although the retired ingest executes nothing (F13, fixed with it)."""
    from genomic_variant_classifier.agent_layer.agents import data_freshness_agent as F

    class FakeFTP:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def login(self):
            pass

        def nlst(self, path):
            return ["clinvar_20261201.vcf.gz"]
    monkeypatch.setattr(F.ftplib, "FTP", FakeFTP)
    for name in ("_poll_gnomad", "_poll_lovd", "_poll_alphamissense"):
        monkeypatch.setattr(F.DataFreshnessAgent, name, lambda self, prev: False)
    st = _state(tmp_path)
    st.update_section("data_freshness", {"clinvar": {"last_seen": "clinvar_20261124.vcf.gz"}})
    agent = F.DataFreshnessAgent(st)
    assert agent.run(dry_run=True)["changes_detected"] == 1
    assert st.get_section("data_freshness")["clinvar"] == {"last_seen": "clinvar_20261124.vcf.gz"}
    monkeypatch.setattr(agent, "_require_approval", lambda prompt, dry_run=False: True)
    real = agent.run(dry_run=False)
    assert real["changes_detected"] == 1
    assert real["ingest_approved"] is True and real["triggered"] is False and real["ingest_executed"] is False
    assert st.get_section("data_freshness")["clinvar"]["last_seen"] == "clinvar_20261201.vcf.gz"


def test_f11_a_literature_dry_run_queues_no_candidate_and_keeps_the_interval(tmp_path, monkeypatch):
    """Census F11 (read, lines 278 to 310): a literature dry run wrote candidates and last_run."""
    from genomic_variant_classifier.agent_layer.agents.literature_scout_agent import LiteratureScoutAgent
    st = _state(tmp_path)
    agent = LiteratureScoutAgent(st)
    paper = {"source": "PubMed", "pmid": "1", "title": "Novel SplicePAS score predicts pathogenicity",
             "abstract": "We propose a novel score called SplicePAS score for variant pathogenicity"}
    monkeypatch.setattr(agent, "_fetch_pubmed", lambda: [paper])
    for name in ("_fetch_biorxiv", "_fetch_clingen", "_fetch_zenodo"):
        monkeypatch.setattr(agent, name, lambda: [])
    monkeypatch.setattr(agent, "_render_digest", lambda c: None)
    res = agent.run(dry_run=True)
    assert res["new_candidates"] >= 1
    assert st.get_section("literature") == {"last_run": None, "feature_candidates": []}


def test_f11_an_interpretability_dry_run_leaves_the_request_unread(tmp_path, monkeypatch):
    from genomic_variant_classifier.agent_layer.agents.interpretability_agent import InterpretabilityAgent
    st = _state(tmp_path)
    agent = InterpretabilityAgent(st)
    mid = agent._bus.send("Operator", "InterpretabilityAgent", MB.CHECKPOINT_READY,
                          {"checkpoint_path": str(tmp_path / "x.pt")})
    agent._bus.approve(mid)
    res = agent.run(dry_run=True)
    assert res["action"] == "skipped" and res["reason"] == "dry_run" and res["audited"] is False
    assert [m for m in agent._bus.get_inbox("InterpretabilityAgent") if m["id"] == mid][0]["read"] is False


# ============================================================================================ F12 payload contracts
def test_f12_model_integrity_flags_are_recorded_and_put_before_a_human_not_retrained_on(tmp_path, monkeypatch):
    """W12: ModelInsightsAgent sent its serious integrity flags under 'flags'; TrainingLifecycleAgent reads
    'flagged_features', recorded NOTHING and marked the message read."""
    from genomic_variant_classifier.agent_layer.agents import model_insights_agent as MI
    from genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent import TrainingLifecycleAgent
    from genomic_variant_classifier.evaluation.model_insights_detector import ModelMetric
    run_dir = tmp_path / "outputs" / "run_x"
    flag = "LEAKAGE_SUSPICION[strong]: m AUROC 0.999"
    monkeypatch.setattr(MI.D, "discover_runs", lambda root: (run_dir, []))
    monkeypatch.setattr(MI.D, "load_completed_oof",
                        lambda d: (None, {"oof_identity": {"members": ["m"]}, "predictor": {}}))
    monkeypatch.setattr(MI.D, "analyze", lambda oof, members: {
        "metrics": [ModelMetric("m", 0.999, 0.99, 0.9, 0.01, 100, 50)], "flags": [flag],
        "ranking_by_mcc": ["m"], "gene_disjoint": True, "gene_disjoint_msg": "disjoint"})
    st = _state(tmp_path)
    insight = MI.ModelInsightsAgent(st, outputs_root=str(tmp_path / "outputs"), root=str(tmp_path))
    assert insight.run(dry_run=False)["serious_flags"] == 1
    res = TrainingLifecycleAgent(st).run(dry_run=False)
    assert res["inbox_processed"] == 1 and res["retrain_triggered"] is False
    flags = st.get_section("training")["instability_flags"]
    assert [f["feature"] for f in flags] == [flag] and flags[0]["integrity"] is True
    assert any("do not promote" in i["message"] for i in st.unresolved_review_items())


def test_f12_deferred_sources_accumulate(tmp_path):
    """W13: successive deferred DATA_UPDATED sources overwrote one another in 'pending_data_source'."""
    from genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent import TrainingLifecycleAgent
    st = _state(tmp_path)
    agent = TrainingLifecycleAgent(st)
    for src in ("clinvar", "gnomad_v4"):
        mid = agent._bus.send("DatabaseFreshnessMonitorAgent", "TrainingLifecycleAgent", MB.DATA_UPDATED,
                              {"source": src, "ingest_approved": False, "previous": "a", "current": "b"})
        agent._bus.approve(mid)
    res = agent.run(dry_run=False)
    assert res["retrain_triggered"] is False
    assert [p["source"] for p in st.get_section("training")["pending_data_sources"]] == ["clinvar", "gnomad_v4"]


@pytest.mark.parametrize("subject,payload,missing", [
    (MB.FEATURE_INSTABILITY, {"run_dir": "r", "flags": ["LEAKAGE_SUSPICION"]}, "flagged_features"),
    (MB.DATA_UPDATED, {"source": "clinvar", "previous": "a", "current": "b"}, "ingest_approved"),
    (MB.FEATURE_INSTABILITY, {"flagged_features": ["f"], "severity": "severe", "reason": "r"}, "severity"),
    (MB.CHECKPOINT_READY, {}, "checkpoint_path"),
])
def test_f12_a_message_its_consumer_cannot_read_is_never_sent(tmp_path, subject, payload, missing):
    """W12 and W13: exactly these payloads (the producers' own) were stored and then consumed as nothing."""
    bus = MB.MessageBus(_state(tmp_path))
    # ValueError (PayloadContractError's base), so that on the unrepaired code this fails as "DID NOT RAISE" -- the
    # behaviour -- rather than on the missing class name.
    with pytest.raises(ValueError, match=missing):
        bus.send("Producer", "TrainingLifecycleAgent", subject, payload, requires_approval=False)
    assert bus.get_inbox("TrainingLifecycleAgent") == []


def test_f12_a_stored_message_that_breaks_its_contract_is_set_aside_with_a_review_item(tmp_path):
    """A message written before the contract existed (here: the exact pre-repair ModelInsightsAgent payload) is
    rejected and shown to a human, never consumed as nothing."""
    from genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent import TrainingLifecycleAgent
    st = _state(tmp_path)
    legacy = {"id": "11111111-2222-3333-4444-555555555555", "from_agent": "ModelInsightsAgent",
              "to_agent": "TrainingLifecycleAgent", "subject": MB.FEATURE_INSTABILITY,
              "payload": {"run_dir": "r", "flags": ["LEAKAGE_SUSPICION[strong]: x"]}, "timestamp": "t",
              "priority": "high", "read": False, "requires_approval": False, "approved": None, "seq": 0}
    planted = st.load()
    planted["agent_messages"].setdefault("TrainingLifecycleAgent", []).append(legacy)
    st.save(planted)
    res = TrainingLifecycleAgent(st).run(dry_run=False)
    assert res["inbox_processed"] == 0
    stored = st.load()["agent_messages"]["TrainingLifecycleAgent"][0]
    assert stored["approved"] is False and stored["read"] is False
    assert any("breaks its payload contract" in i["message"] for i in st.unresolved_review_items())


# ============================================================================================ F14 failed audit
def test_f14_a_failed_shap_audit_is_reported_as_failed_and_keeps_its_request(tmp_path):
    """W16: an audit that failed returned action 'shap_audit', 0 flags, severity 'low', report None, and marked the
    CHECKPOINT_READY read."""
    from genomic_variant_classifier.agent_layer.agents.interpretability_agent import InterpretabilityAgent
    st = _state(tmp_path)
    agent = InterpretabilityAgent(st)
    cp = tmp_path / "ckpt.pt"
    cp.write_bytes(b"not a model")
    mid = agent._bus.send("Operator", "InterpretabilityAgent", MB.CHECKPOINT_READY, {"checkpoint_path": str(cp)})
    agent._bus.approve(mid)
    res = agent.run(dry_run=False)
    assert res["action"] == "audit_failed" and res["error"]
    assert res["severity"] is None and res["flagged_count"] is None
    assert [m for m in agent._bus.get_inbox("InterpretabilityAgent") if m["id"] == mid][0]["read"] is False
    assert any("FAILED" in i["message"] for i in st.unresolved_review_items())
    assert "last_run" not in st.get_section("interpretability") or \
        st.get_section("interpretability")["last_run"] is None


# ============================================================================================ F15 dispersion is not instability
def test_f15_cross_sample_dispersion_of_one_stable_model_flags_nothing(tmp_path):
    """W17: on one model with perfectly stable importances, all five features were flagged 'unstable' at severity
    'high' (cross-sample coefficient of variation above a constant documented as a run-to-run change)."""
    from genomic_variant_classifier.agent_layer.agents import interpretability_agent as I
    rng = np.random.default_rng(0)
    names = ["alphamissense_score", "cadd_phred", "revel_score", "sift_score", "n_pathogenic_in_gene"]
    sv = rng.normal(0.0, [0.5, 0.4, 0.3, 0.2, 0.1], size=(2000, 5))
    agent = object.__new__(I.InterpretabilityAgent)
    flagged, severity = I.InterpretabilityAgent._analyse_shap(agent, sv, names)
    assert flagged == [] and severity == "low"
    assert set(agent._last_dispersion_cv) == set(names)
    assert all(v > 0.5 for v in agent._last_dispersion_cv.values())   # the old rule would have flagged each


#: The 42 names of config.EXPECTED_HIGH_IMPORTANCE_FEATURES that are not model features (measured 2026-12-05
#: against the 91 TABULAR_FEATURES). Pinned so the list cannot drift further from the model unseen; changing
#: the list or the model's features is the owner's scientific decision and must update this pin.
_EXPECTED_NOT_MODEL_FEATURES = [
    "n_benign_in_gene", "pathogenic_rate_in_gene", "alphamissense_class", "gnomad_af", "gnomad_af_popmax",
    "gnomad_af_nfe", "gnomad_af_afr", "gnomad_af_sas", "gnomad_af_eas", "gnomad_nhomalt", "spliceai_ds_ag",
    "spliceai_ds_al", "spliceai_ds_dg", "spliceai_ds_dl", "spliceai_max_ds", "phylop100way_vertebrate",
    "phylop17way_primate", "phastcons100way_vertebrate", "phastcons17way_primate", "gerp_rs", "cadd_raw",
    "polyphen2_hdiv_score", "polyphen2_hvar_score", "mutationtaster_score", "fathmm_score", "provean_score",
    "clinvar_review_status_score", "clinvar_gold_stars", "clinvar_conflicted", "kgp_af", "kgp_af_afr",
    "kgp_af_amr", "kgp_af_eas", "kgp_af_eur", "is_lof", "is_splice_region", "esm2_embedding_norm",
    "esm2_pathogenicity_score", "gene_constraint_lof_oe", "gene_constraint_mis_oe", "gtex_tissue_expression_max",
    "gtex_tissue_expression_mean",
]


def test_f15_expected_features_that_are_not_model_features_are_reported_and_pinned():
    """W17: 42 of the 51 'expected high-importance features' (documented as verified against model output) are not
    among the model's features; the audit now reports them."""
    from genomic_variant_classifier.agent_layer import config
    from genomic_variant_classifier.agent_layer.agents import interpretability_agent as I
    from genomic_variant_classifier.models.variant_ensemble import TABULAR_FEATURES
    absent = [f for f in config.EXPECTED_HIGH_IMPORTANCE_FEATURES if f not in TABULAR_FEATURES]
    assert absent == _EXPECTED_NOT_MODEL_FEATURES
    agent = object.__new__(I.InterpretabilityAgent)
    I.InterpretabilityAgent._analyse_shap(agent, np.ones((3, len(TABULAR_FEATURES))), list(TABULAR_FEATURES))
    assert agent._last_expected_not_model_features == _EXPECTED_NOT_MODEL_FEATURES


# ============================================================================================ F17 ClinVar header
def _summary(header_cols, rows=20000):
    head = "\t".join(header_cols) + "\n"
    body = "".join(f"{i}\tsingle nucleotide variant\tNM_{i}.1(G):c.1A>G\t" + "\t".join("x" * 40) + "\n"
                   for i in range(rows))
    return gzip.compress((head + body).encode(), mtime=0)


def test_f17_the_clinvar_header_is_read_from_the_first_bytes_and_a_change_alerts(tmp_path, monkeypatch):
    """W19: gzip.decompress() of the first 8,192 bytes always raised on the truncated member, the exception became
    an empty string, and every run stored MD5('') -- a header change could never be detected."""
    from genomic_variant_classifier.agent_layer.agents import version_monitor_agent as V
    from genomic_variant_classifier.state.json_state_store import JsonStateStore
    V.set_state_store(JsonStateStore(path=tmp_path / "lit.json", schema=V.LITERATURE_SCOUT_SCHEMA))
    cols = ["#AlleleID", "Type", "Name"] + [f"col{i}" for i in range(40)]
    served = {}

    class _Resp:
        def __init__(self, data):
            self._d = data

        def read(self):
            return self._d

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(V.urllib.request, "urlopen", lambda req, timeout=30: _Resp(served["blob"][:8192]))
    try:
        served["blob"] = _summary(cols)
        first = V._check_clinvar_schema()
        want = hashlib.md5("\t".join(cols).encode()).hexdigest()
        assert first["literature_scout.clinvar_header_hash"] == want != hashlib.md5(b"").hexdigest()
        assert first["literature_scout.clinvar_header_columns"] == 43
        assert first["literature_scout.clinvar_schema_alert"] == ""
        V._set_many(first)
        served["blob"] = _summary([c if c != "col7" else "renamed_column" for c in cols])
        second = V._check_clinvar_schema()
        assert second["literature_scout.clinvar_header_hash"] != want
        assert "header changed" in second["literature_scout.clinvar_schema_alert"]
        served["blob"] = _summary(cols)[:15]           # not even one complete line
        broken = V._check_clinvar_schema()
        assert broken["literature_scout.clinvar_schema_alert"].startswith("check_failed")
        assert "literature_scout.clinvar_header_hash" not in broken
    finally:
        V.set_state_store(None)


# ============================================================================================ F20 unmeasured is not green
def test_f20_calibration_and_label_shift_on_an_empty_window_are_unmeasured(tmp_path):
    """W22: both detectors reported 'green' on an empty window."""
    from genomic_variant_classifier.agent_layer.agents.calibration_drift_agent import CalibrationDriftAgent
    from genomic_variant_classifier.agent_layer.agents.label_shift_agent import LabelShiftAgent
    cls = ("B", "P")
    c = CalibrationDriftAgent(classes=cls, baseline_ece=0.01, output_dir=tmp_path).detect(
        pd.DataFrame({"true_class": [], "predicted_class": [], "p_B": [], "p_P": []}))
    assert c.severity == "unmeasured" and c.n_samples == 0 and np.isnan(c.ece_top_label)
    ls = LabelShiftAgent(reference_confusion=np.eye(2), classes=cls, p_train=np.array([0.5, 0.5]), output_dir=tmp_path)
    r = ls.detect(pd.DataFrame({"predicted_class": pd.Series([], dtype=object)}))
    assert r.severity == "unmeasured" and r.n_predictions == 0
    assert ls.emit_hypothesis(r, tmp_path / "hyp") == Path() and not (tmp_path / "hyp").exists()


def test_f20_a_class_predicted_at_probability_zero_is_not_perfectly_calibrated(tmp_path):
    """W23: the first bin was (0, 1/15], so every p=0 prediction was dropped and class P read ECE 0.0."""
    from genomic_variant_classifier.agent_layer.agents.calibration_drift_agent import CalibrationDriftAgent
    n = 1000
    df = pd.DataFrame({"true_class": ["P"] * 100 + ["B"] * (n - 100), "predicted_class": ["B"] * n,
                       "p_B": [1.0] * n, "p_P": [0.0] * n})
    r = CalibrationDriftAgent(classes=("B", "P"), baseline_ece=0.0, output_dir=tmp_path).detect(df)
    assert r.per_class_ece["P"] == pytest.approx(0.1)
    assert r.severity == "red"


def test_f20_golden_variants_the_replay_did_not_produce_are_divergence(tmp_path):
    """W24: an inner join dropped missing golden rows, so a replay that produced nothing read divergence 0, green."""
    from genomic_variant_classifier.agent_layer.agents.infrastructure_drift_agent import InfrastructureDriftAgent
    gold = pd.DataFrame({"variant_id": ["v1", "v2", "v3"], "feat": [0.1, 0.2, 0.3]})
    agent = InfrastructureDriftAgent(pinned_packages={}, expected_dag_hash=InfrastructureDriftAgent._hash_dag("dag"),
                                     golden_set=gold, output_dir=tmp_path, monitored_packages=frozenset())
    empty = pd.DataFrame({"variant_id": pd.Series([], dtype=object), "feat": pd.Series([], dtype=float)})
    r = agent.detect({}, "dag", empty)
    assert r.golden_set_divergence == 3 and r.severity == "red"
    partial = pd.DataFrame({"variant_id": ["v1", "v3"], "feat": [0.1, 0.3]})
    assert agent.detect({}, "dag", partial).golden_set_divergence == 1
    assert agent.detect({}, "dag", gold.copy()).severity == "green"


def test_f20_a_submitter_of_new_variants_is_not_an_outlier(tmp_path):
    """W25: rule R2 counted every variant absent from the aggregate as an outlier, and the detector claimed 'all 7
    rules' while implementing five."""
    from genomic_variant_classifier.agent_layer.agents.adversarial_submission_agent import AdversarialSubmissionAgent
    weekly = pd.DataFrame({"submitter_id": ["S1"] * 4, "variant_id": ["new1", "new2", "new3", "known"],
                           "classification": ["Benign"] * 4})
    agg = pd.DataFrame({"variant_id": ["known"], "classification": ["Benign"]})
    r = AdversarialSubmissionAgent(output_dir=tmp_path).detect(
        weekly, pd.DataFrame({"submitter_id": ["S1"], "median_24h": [10.0]}), agg,
        pd.DataFrame({"submitter_id": ["S1"], "age_days": [5000]}))
    assert [f for f in r.findings if f.rule_id == "R2"] == [] and r.severity == "green"
    disagree = pd.DataFrame({"variant_id": ["known"], "classification": ["Pathogenic"]})
    r2 = AdversarialSubmissionAgent(output_dir=tmp_path).detect(
        weekly, pd.DataFrame({"submitter_id": ["S1"], "median_24h": [10.0]}), disagree,
        pd.DataFrame({"submitter_id": ["S1"], "age_days": [5000]}))
    assert [f.detail for f in r2.findings if f.rule_id == "R2"] == ["outlier_rate=1.000"]
    assert "FIVE implemented rules (R1, R2, R4, R5, R6)" in AdversarialSubmissionAgent.detect.__doc__


def test_f20_fairness_without_labels_is_unmeasured_and_a_dead_parameter_is_refused(tmp_path):
    """W26: without labels the result was 'green' (ECE NaN, equalized odds unmeasured), and auroc_below_overall_sigma
    changed nothing (2.0, 0.0001 and 1000.0 gave identical results)."""
    from genomic_variant_classifier.agent_layer.agents.fairness_subgroup_agent import FairnessSubgroupAgent
    rng = np.random.default_rng(1)
    p = rng.uniform(0.6, 1.0, 400)                # every stratum's proxy is the same distribution: no proxy flag
    preds = pd.DataFrame({"p_B": 1 - p, "p_P": p, "predicted_class": "P", "pop": rng.choice(["nfe", "fin"], 400)})
    r = FairnessSubgroupAgent(classes=("B", "P"), p_train_per_stratum={}, output_dir=tmp_path).detect(
        preds, {"ancestry": "pop"})
    assert r.severity == "unmeasured"
    with pytest.raises(ValueError, match="no effect"):
        FairnessSubgroupAgent(classes=("B", "P"), p_train_per_stratum={}, output_dir=tmp_path,
                              auroc_below_overall_sigma=0.0001)
