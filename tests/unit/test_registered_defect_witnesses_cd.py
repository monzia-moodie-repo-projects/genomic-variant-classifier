"""Executable witnesses of the defects registered for set cd (owner rulings 8c4fbb16 and b90a0592, 2026-12-06), in
docs/census/REGISTERED_DEFECTS_cd.json.

Convention of tests/unit/test_registered_defect_witnesses.py: each witness PASSES while its defect exists, through the entry
point the register names, so the registration is evidence, not prose. A repair sees its witness FAIL and removes the
witness and the registration together, in the same change, adding the inverted test. The integrity tests keep the register
and this file in step. No witness reaches the network: the freshness probe is given a fake response, and the crash
witness runs the real script in a child process with the orchestrator replaced. Author: Monzia Moodie."""
from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from genomic_variant_classifier.repository_hygiene.child_output import report as child_report
from genomic_variant_classifier.deps.wmi_containment import verification_child_argv

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs/census/REGISTERED_DEFECTS_cd.json"
MODULE_SCOPE = "<module>"


def _register() -> dict:
    return json.loads(REGISTER.read_text(encoding="utf-8"))


def _registered(defect_id: str) -> None:
    ids = {d["id"] for d in _register()["registered_defects"]}
    assert defect_id in ids, f"{defect_id} is witnessed here but not registered"


def _qualnames(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = {MODULE_SCOPE}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(node.name)
        elif isinstance(node, ast.ClassDef):
            out.add(node.name)
            out.update(f"{node.name}.{m.name}" for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)))
    return out


def test_the_register_is_well_formed_and_every_entry_point_exists():
    reg = _register()
    assert reg["schema"] == "gvc.registered-defects/1" and reg["author"] == "Monzia Moodie"
    defects = reg["registered_defects"]
    ids = [d["id"] for d in defects]
    assert len(ids) == len(set(ids)) == 12
    for d in defects:
        assert set(d) == {"id", "statement", "affects"} and d["statement"].strip()
        assert d["affects"] and len(set(d["affects"])) == len(d["affects"])
        for ref in d["affects"]:
            path, qual = ref.split("::")
            assert path.endswith(".py") and qual in _qualnames(REPO / path), f"{d['id']}: {ref} does not exist"


def test_every_registered_defect_has_exactly_one_witness_and_no_witness_is_orphaned():
    here = {n.name for n in ast.parse(Path(__file__).read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}
    witnesses = {n[len("test_witness_"):] for n in here if n.startswith("test_witness_")}
    expected = {d["id"].lower().replace("-", "_") for d in _register()["registered_defects"]}
    assert witnesses == expected


def test_no_registered_id_collides_with_another_register():
    ours = {d["id"] for d in _register()["registered_defects"]}
    ledger = json.loads((REPO / "docs/census/FEATURE_CENSUS_1D1a.json").read_text(encoding="utf-8"))
    theirs = {d["id"] for d in ledger.get("registered_defects", [])}
    ax = json.loads((REPO / "docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json").read_text(encoding="utf-8"))
    theirs |= {d["id"] for d in ax["registered_defects"]}
    assert not ours & theirs


# ======================================================================================================== agent layer
def test_witness_agent_heartbeat_newest_timestamp_1():
    _registered("AGENT-HEARTBEAT-NEWEST-TIMESTAMP-1")
    from genomic_variant_classifier.evaluation import agent_ops_detector as A
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    state = {
        "version_monitor": {"last_run": (now - timedelta(days=100)).isoformat(),          # the operation is old
                            "cache": {"written_at": (now - timedelta(hours=1)).isoformat()}},  # an unrelated recent date
        "label_shift": {"last_run": (now + timedelta(days=30)).isoformat()},                 # a future date
        "concept_drift": {"last_run": None},                                                 # no timestamp at all
    }
    beats = {b.section: b for b in A.scan_heartbeats(state, now)}
    assert not beats["version_monitor"].stale and beats["version_monitor"].age_hours == 1.0
    assert beats["label_shift"].age_hours < 0 and not beats["label_shift"].stale
    assert not beats["concept_drift"].stale and beats["concept_drift"].newest_iso is None
    assert "data_readiness" not in beats                                                     # a required operation absent
    assert A.analyze(state, now)["ops_status"] == "OK"


def _agent_log_formatters():
    import importlib
    from genomic_variant_classifier.agent_layer.agents.base_agent import BaseAgent
    from genomic_variant_classifier.agent_layer.shared_state import SharedState
    names = {"genomic_variant_classifier.agent_layer.shared_state": "genomic_variant_classifier.agent_layer.shared_state",
             "genomic_variant_classifier.agent_layer.orchestrator": "Orchestrator",
             "genomic_variant_classifier.agent_layer.message_bus": "genomic_variant_classifier.agent_layer.message_bus",
             "genomic_variant_classifier.agent_layer.agents.data_freshness_agent":
                 "genomic_variant_classifier.agent_layer.agents.data_freshness_agent",
             "genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent":
                 "genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent",
             "genomic_variant_classifier.agent_layer.agents.interpretability_agent":
                 "genomic_variant_classifier.agent_layer.agents.interpretability_agent"}
    out = {}
    for module, logger_name in names.items():
        importlib.import_module(module)
        out[module] = [h.formatter for h in logging.getLogger(logger_name).handlers if h.formatter is not None]

    class _Witness(BaseAgent):
        def run(self, dry_run: bool = False) -> dict:
            return {}

    with tempfile.TemporaryDirectory() as tmp:
        agent = _Witness(SharedState(state_file=Path(tmp) / "state.json"))
        out["BaseAgent.__init__"] = [h.formatter for h in agent.logger.handlers if h.formatter is not None]
    return out


def test_witness_agent_log_localtime_as_utc_1():
    _registered("AGENT-LOG-LOCALTIME-AS-UTC-1")
    for site, formatters in _agent_log_formatters().items():
        labelled = [f for f in formatters if (f.datefmt or "").endswith("Z")]
        assert labelled, f"{site}: no handler labels its time Z"
        # the literal Z is appended to time.localtime, logging's default converter
        assert all(f.converter is time.localtime for f in labelled), site
        record = logging.LogRecord("w", logging.INFO, __file__, 1, "m", None, None)
        record.created = 0.0
        rendered = labelled[0].formatTime(record, labelled[0].datefmt)
        assert rendered == time.strftime(labelled[0].datefmt, time.localtime(0.0))
        if time.localtime(0.0)[:6] != time.gmtime(0.0)[:6]:   # a machine not on Coordinated Universal Time
            assert rendered != time.strftime(labelled[0].datefmt, time.gmtime(0.0))


# ========================================================================================================== freshness
def test_witness_freshness_http_status_as_fingerprint_1(monkeypatch):
    _registered("FRESHNESS-HTTP-STATUS-AS-FINGERPRINT-1")
    from genomic_variant_classifier.agent_layer.agents import database_freshness_detector as D
    from genomic_variant_classifier.monitoring import registry as R
    etag_sources = [s for s in R.probeable() if s.check is R.Check.HTTP_ETAG]
    assert sorted(s.key for s in etag_sources) == ["alphamissense", "gnomad"]

    class _Response:
        def __init__(self, headers):
            self.headers, self.status = headers, 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    for headers, expected in (({}, "200"), ({"ETag": "", "Last-Modified": "Mon, 30 Nov 2026 00:00:00 GMT"},
                                            "Mon, 30 Nov 2026 00:00:00 GMT")):
        monkeypatch.setattr(D.urllib.request, "urlopen", lambda req, timeout=20, h=headers: _Response(h))
        assert D._default_probe(etag_sources[0]) == (expected, "etag/last-modified")
    # a server that sends no validator: '200' compared with '200' is an unchanged release, for both required targets
    monkeypatch.setattr(D.urllib.request, "urlopen", lambda req, timeout=20: _Response({}))
    for s in etag_sources:
        assert D.check_upstream(s, "200", probe=D._default_probe).status == D.UNCHANGED


def test_witness_freshness_result_observation_binding_1():
    _registered("FRESHNESS-RESULT-OBSERVATION-BINDING-1")
    from genomic_variant_classifier.monitoring import freshness_supervision as FS
    required = FS.required_targets()
    bare = FS.supervise_agent_result({"upstream": [{"key": k, "status": "unchanged"} for k in required]})
    contradictory = FS.supervise_agent_result({"upstream": [
        {"key": k, "status": "unchanged", "previous": "release-1", "current": "release-2"} for k in required]})
    assert bare.exit_code == 0 and contradictory.exit_code == 0
    assert not contradictory.review_findings and not contradictory.supervisor_findings


def test_witness_freshness_observation_acknowledgment_order_1(tmp_path, monkeypatch):
    _registered("FRESHNESS-OBSERVATION-ACKNOWLEDGMENT-ORDER-1")
    from genomic_variant_classifier.agent_layer.agents.database_freshness_monitor_agent import (
        _SECTION, DatabaseFreshnessMonitorAgent)
    from genomic_variant_classifier.agent_layer.shared_state import SharedState
    from genomic_variant_classifier.monitoring import registry as R
    state = SharedState(state_file=tmp_path / "state.json")
    state.update_section(_SECTION, {s.key: {"last_seen": "old-fp"} for s in R.probeable()})
    agent = DatabaseFreshnessMonitorAgent(state, probe=lambda s: ("new-fp", "mock"), root=str(tmp_path))
    sent = []
    monkeypatch.setattr(agent, "send_message", lambda **kw: sent.append(kw))

    def _fail(report):
        raise OSError("report destination unavailable")

    monkeypatch.setattr(agent, "_write_report", _fail)
    with pytest.raises(OSError):
        agent.run(dry_run=False)
    recorded = state.get_section(_SECTION)
    assert all(recorded[s.key]["last_seen"] == "new-fp" for s in R.probeable())   # acknowledged
    assert sent == []                                                               # never delivered
    rerun = DatabaseFreshnessMonitorAgent(state, probe=lambda s: ("new-fp", "mock"), root=str(tmp_path))
    monkeypatch.setattr(rerun, "send_message", lambda **kw: sent.append(kw))
    assert rerun.run(dry_run=False)["changes_detected"] == 0 and sent == []          # the change is lost


_CRASH_CHILD = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
from genomic_variant_classifier.agent_layer import orchestrator as O
O.Orchestrator.run_pipeline = lambda self, name: {"DatabaseFreshnessMonitorAgent": {
    "upstream": [{"key": ["unhashable"], "status": "unchanged"}], "report": ""}}
script, baseline, out = sys.argv[2:5]
sys.argv = [script, "--baseline", baseline, "--report-json", out]
runpy.run_path(script, run_name="__main__")
"""


def test_witness_freshness_crash_exit_collision_1(tmp_path):
    _registered("FRESHNESS-CRASH-EXIT-COLLISION-1")
    out = tmp_path / "report.json"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        verification_child_argv("-c", _CRASH_CHILD, str(REPO / "src"), str(REPO / "scripts/run_data_freshness.py"),
                                str(REPO / "configs/data_freshness_baseline.json"), str(out))[0],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 1, child_report(proc, "test_witness_freshness_crash_exit_collision_1")          # the projection's "review required" code
    assert "TypeError" in proc.stderr and not out.exists()    # an execution failure, and no report


# ========================================================================================================== conformal
# ======================================================================================================= population
def test_witness_fit_authorization_identity_graph_binding_1():
    _registered("FIT-AUTHORIZATION-IDENTITY-GRAPH-BINDING-1")
    from genomic_variant_classifier.information_sources import population as P

    def row(i, v, g, part):
        return P.PopulationRow(i, v, P.VariantIdentity.VRS_VERIFIED, frozenset([g]), (), part)

    a = [row("t1", "v1", "HGNC:1", P.Partition.TRAIN), row("t2", "v2", "HGNC:2", P.Partition.TRAIN),
         row("val", "v3", "HGNC:3", P.Partition.VALIDATION), row("test", "v4", "HGNC:4", P.Partition.TEST)]
    b = [replace(x, gene_ids=frozenset({"HGNC:1"})) if x.row_id == "t2" else x for x in a]
    fa, fb = P.authorize_fit(a, P.FitAuthority.STRICT), P.authorize_fit(b, P.FitAuthority.STRICT)
    assert P.audit_split(a)["components"] == 4 and P.audit_split(b)["components"] == 3
    assert fa.digest == fb.digest and fa.digest.startswith("9ae76388")


# ===================================================================================================== risk control
def test_witness_risk_bernoulli_homogeneity_scope_1():
    _registered("RISK-BERNOULLI-HOMOGENEITY-SCOPE-1")
    from genomic_variant_classifier.conformal import risk_control as R
    p1, p2, alpha, delta = 1.0, 0.9495, 0.9747, 0.05
    mean_risk = (p1 + p2) / 2                                  # 0.97475 > alpha: certifying it is an error
    assert mean_risk > alpha
    error = 0.0
    for events, probability in ((1, p1 * (1 - p2)), (2, p1 * p2)):  # Y1 = 1 always, so 0 events is impossible
        out = R.control_risk([0.5], [R.BinaryEvents(events, 2)], alpha, delta, unit="variant", bound="clopper_pearson")
        if out["index_hat"] is not None:
            error += probability
    assert abs(R.clopper_pearson_upper_bound(1, 2, delta) - 0.95 ** 0.5) < 1e-12
    assert error == pytest.approx(0.0505) and error > delta


# ================================================================================================== decision policy
def test_witness_decision_policy_postvalidation_mutation_1(tmp_path):
    _registered("DECISION-POLICY-POSTVALIDATION-MUTATION-1")
    from genomic_variant_classifier.evaluation import decision_policy as D
    from genomic_variant_classifier.prediction_contract import canonical_digest
    points = {name: {"score_space": space, "operator": ">=", "threshold": t, "threshold_binary64_hex": t.hex()}
              for name, space, t in (("positive_high", D.POSITIVE_SCORE_SPACE, 0.9),
                                     ("positive_moderate", D.POSITIVE_SCORE_SPACE, 0.8),
                                     ("negative_high", D.NEGATIVE_SCORE_SPACE, 0.9),
                                     ("negative_moderate", D.NEGATIVE_SCORE_SPACE, 0.8))}
    body = {"schema": D.DECISION_POLICY_SCHEMA, "predictor": {"combiner_sha256": "a" * 64}, "operating_points": points}
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({**body, "record_sha256": canonical_digest(D.DECISION_POLICY_SCHEMA, body)}),
                    encoding="utf-8")
    policy = D.load_decision_policy(path)
    verified = policy.record_sha256
    assert policy.classify(np.array([0.1])).tolist() == ["negative_high_npv"]
    policy.point("positive_high")["threshold"] = 0.0
    assert policy.classify(np.array([0.1])).tolist() == ["positive_high_ppv"] and policy.record_sha256 == verified


# ======================================================================================================== benchmark
class _FailsOnLastFit:
    """A classifier whose fifth fit (the last of five folds) raises; every copy shares the count."""

    fits = [0]

    def fit(self, X, y):
        self.fits[0] += 1
        if self.fits[0] == 5:
            raise RuntimeError("last fold failure")
        return self

    def predict_proba(self, X):
        p = np.clip(X[:, 0], 0.01, 0.99)
        return np.column_stack([1 - p, p])


class _FailsOnSecondFit:
    """A classifier whose second fit (the second fold) raises; every copy shares the count."""

    fits = [0]

    def fit(self, X, y):
        self.fits[0] += 1
        if self.fits[0] == 2:
            raise RuntimeError("fold failure")
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.clip(X[:, 0], 0.01, 0.99)
        return np.column_stack([1 - p, p])


def test_witness_benchmark_legacy_containment_1():
    _registered("BENCHMARK-LEGACY-CONTAINMENT-1")
    import inspect
    from genomic_variant_classifier.evaluation import benchmark as B
    assert "groups" not in inspect.signature(B.BenchmarkRunner.run).parameters   # rows, never genes or components
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 50)
    X = np.column_stack([np.clip(0.3 + 0.4 * y + rng.normal(0, 0.1, 100), 0, 1), rng.normal(size=100)])
    import tracemalloc
    _FailsOnSecondFit.fits[0] = 0
    results = B.BenchmarkRunner(n_folds=5, random_state=0, models=[("flaky", _FailsOnSecondFit())]).run(X, y)
    assert not tracemalloc.is_tracing()
    try:                                                   # a failure in the LAST fold leaves tracing on for good
        _FailsOnLastFit.fits[0] = 0
        B.BenchmarkRunner(n_folds=5, random_state=0, models=[("last", _FailsOnLastFit())]).run(X, y)
        assert tracemalloc.is_tracing()                    # started in _evaluate_fold, never stopped (no finally)
    finally:
        tracemalloc.stop()
    assert len(results) == 1 and len(results[0].fold_aurocs) == 4                  # one fold silently dropped
    assert results[0].auroc == pytest.approx(float(np.mean(results[0].fold_aurocs)))
    assert not any("fail" in f for f in vars(results[0]))                          # the result records no failure


# ====================================================================================== partitions and prediction artifacts
def test_witness_calibration_partition_role_binding_1():
    _registered("CALIBRATION-PARTITION-ROLE-BINDING-1")
    from genomic_variant_classifier.data.split_protocol_v2 import FIVE_WAY, PartitionRole
    from genomic_variant_classifier.evaluation.split_identity import SPLIT_ROLES
    names = [p.name for p in FIVE_WAY.partitions if p.role is PartitionRole.CALIBRATE_CONFORMAL]
    assert names == ["conformal"] and not set(names) & SPLIT_ROLES
    assert SPLIT_ROLES == frozenset({"train", "val", "test", "holdout"})


def test_witness_prediction_metadata_positional_binding_1(tmp_path, monkeypatch):
    _registered("PREDICTION-METADATA-POSITIONAL-BINDING-1")
    import pandas as pd
    from genomic_variant_classifier.evaluation import prediction_artifacts as PA
    import tests.unit._run_artifact_support as SUPPORT
    seen = {}
    original = PA.RunArtifactWriter.save_split_predictions

    def spy(self, scored, labels, meta, *, role):
        seen[role] = (scored, labels, meta)
        return original(self, scored, labels, meta, role=role)

    monkeypatch.setattr(PA.RunArtifactWriter, "save_split_predictions", spy)
    SUPPORT.completed_run(tmp_path / "run" / "full", seed=3)
    monkeypatch.undo()
    scored, labels, meta = seen["test"]
    reversed_meta = meta.iloc[::-1].reset_index(drop=True)
    straight = pd.read_parquet(PA.RunArtifactWriter(run_id="a", ablation="full", output_dir=tmp_path / "a")
                               .save_split_predictions(scored, labels, meta, role="test"))
    permuted = pd.read_parquet(PA.RunArtifactWriter(run_id="b", ablation="full", output_dir=tmp_path / "b")
                               .save_split_predictions(scored, labels, reversed_meta, role="test"))
    assert straight.source_observation_id.tolist() == permuted.source_observation_id.tolist()
    assert straight.gene_symbol.tolist() != permuted.gene_symbol.tolist()     # same observations, other genes
    assert permuted.variant_id.iloc[0] == meta.variant_id.iloc[-1]             # attached by position, not identity
