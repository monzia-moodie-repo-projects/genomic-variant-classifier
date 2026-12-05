"""test_database_freshness_monitor_agent.py -- Monzia Moodie

Hermetic tests for the BaseAgent monitor adapter: dry-run scans + writes a report + records SharedState with
NO network (mocked probe); a detected change emits DATA_UPDATED and is HITL-gated. root is a tmp dir so no
real data/ or reports/ are touched.
"""
from genomic_variant_classifier.agent_layer.agents.database_freshness_monitor_agent import (
    DatabaseFreshnessMonitorAgent, _SECTION,
)
from genomic_variant_classifier.agent_layer.shared_state import SharedState
from genomic_variant_classifier.monitoring import registry as R


def _agent(tmp_path, probe):
    ss = SharedState(state_file=tmp_path / "state.json")
    return DatabaseFreshnessMonitorAgent(ss, probe=probe, root=str(tmp_path)), ss


def test_dry_run_scans_writes_report_records_no_state(tmp_path):
    agent, ss = _agent(tmp_path, probe=lambda s: ("fp-1", "mock"))
    res = agent.run(dry_run=True)
    assert res["action"] == "registry_freshness_scan"
    assert res["sources"] == len(R.all_sources())
    # report written under tmp (no real reports/ touched)
    reports = list((tmp_path / "reports" / "data_freshness").glob("FRESHNESS_*.md"))
    assert len(reports) == 1 and "Upstream" in reports[0].read_text()
    # AMS-M1 (finding F11): a dry run records NO state. This test used to require that it recorded the new
    # fingerprint for every source -- the very write that consumed the change, so the next real run saw
    # 'unchanged' and never notified TrainingLifecycleAgent (AMS-M0 witness W14).
    assert ss.get_section(_SECTION) == {}
    assert not (tmp_path / "state.json").exists()


def test_change_emits_data_updated_and_is_hitl_gated(tmp_path, monkeypatch):
    agent, ss = _agent(tmp_path, probe=lambda s: ("new-fp", "mock"))
    # a prior fingerprint for every probeable source, so each observation is a CHANGE (AMS-M2: without one it
    # is a first observation, which is not a change; this test used to rely on first observations)
    ss.update_section(_SECTION, {s.key: {"last_seen": "old-fp"} for s in R.probeable()})
    sent = []
    approvals = []
    monkeypatch.setattr(agent, "send_message",
                        lambda **kw: sent.append(kw))
    monkeypatch.setattr(agent, "_require_approval",
                        lambda prompt, dry_run=False: approvals.append(prompt) or True)
    res = agent.run(dry_run=False)
    # exactly the probeable sources are 'changed' against the prior fingerprint
    assert res["changes_detected"] == len(R.probeable())
    assert res["first_observations"] == 0
    # each change -> a DATA_UPDATED to TrainingLifecycleAgent, and a HITL approval prompt
    assert len(sent) == len(R.probeable())
    assert all(m["subject"] == "DATA_UPDATED" and m["to"] == "TrainingLifecycleAgent" for m in sent)
    assert len(approvals) == len(R.probeable())
    # the approval prompt names the registry `acquire` path, NOT gcloud/dataproc
    assert all("gcloud" not in p and "dataproc" not in p for p in approvals)


def test_second_run_no_change_after_persist(tmp_path):
    # run once (records last_seen), then run again with the SAME fingerprint -> no changes
    agent, ss = _agent(tmp_path, probe=lambda s: ("stable", "mock"))
    first = agent.run(dry_run=False)              # records last_seen="stable" for probeable sources
    assert first["changes_detected"] == 0         # AMS-M2: a first observation is not a change
    assert first["first_observations"] == len(R.probeable())
    res = agent.run(dry_run=False)               # same fingerprint -> nothing changed
    assert res["changes_detected"] == 0 and res["first_observations"] == 0
    assert {u["key"] for u in res["upstream"] if u["status"] == "unchanged"} == {s.key for s in R.probeable()}


def test_a_first_observation_sends_no_data_updated(tmp_path, monkeypatch):
    """AMS-M2: a real run with no prior state used to send DATA_UPDATED for every probeable source, so
    TrainingLifecycleAgent recorded every source as pending on a state that had merely never looked."""
    agent, ss = _agent(tmp_path, probe=lambda s: ("fp-1", "mock"))
    sent = []
    monkeypatch.setattr(agent, "send_message", lambda **kw: sent.append(kw))
    monkeypatch.setattr(agent, "_require_approval", lambda prompt, dry_run=False: True)
    res = agent.run(dry_run=False)
    assert sent == [] and res["changes_detected"] == 0
    assert {k: v["last_seen"] for k, v in ss.get_section(_SECTION).items() if "last_seen" in v} == {
        s.key: "fp-1" for s in R.probeable()}
