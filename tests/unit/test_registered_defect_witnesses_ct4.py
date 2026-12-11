"""Executable witnesses of the Confidence-Based Performance Estimation (CBPE) boundary defects registered by set ct revision 4
(owner ruling cdbde108 of 2026-12-11, CR-60 to CR-62), in docs/census/REGISTERED_DEFECTS_ct4.json.

Convention of tests/unit/test_registered_defect_witnesses.py: each witness PASSES while its defect exists, through the entry point
the register names, so the registration is evidence, not prose. A repair sees its witness FAIL and removes the witness and the
registration together, in the same change, adding the inverted test. These run in the training-and-test environment: nannyml is
replaced by a stand-in CBPE whose result frame the witness writes (the shape nannyml 0.13.1's to_df() returns: (column, field)
pairs), so what is witnessed is THIS repository's handling of CBPE's input and output, never nannyml's statistics. The defects are
registered now and repaired in a separate monitoring-qualification unit after set ct (the ruling); nothing here changes them.
Author: Monzia Moodie
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import inspect
import json
import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from genomic_variant_classifier.monitoring import performance_estimator as pe

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs/census/REGISTERED_DEFECTS_ct4.json"
OTHER_REGISTERS = ("docs/census/FEATURE_CENSUS_1D1a.json", "docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json",
                   "docs/census/REGISTERED_DEFECTS_cd.json", "docs/census/REGISTERED_DEFECTS_cr.json",
                   "docs/census/REGISTERED_DEFECTS_ct.json")


def _register() -> dict:
    return json.loads(REGISTER.read_text(encoding="utf-8"))


def _registered(defect_id: str) -> None:
    assert defect_id in {d["id"] for d in _register()["registered_defects"]}, f"{defect_id} is witnessed here but not registered"


def _qualnames(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(node.name)
        elif isinstance(node, ast.ClassDef):
            out.add(node.name)
            out.update(f"{node.name}.{m.name}" for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)))
    return out


def _stand_in(monkeypatch, frame: pd.DataFrame) -> list:
    """nannyml replaced by a CBPE whose estimate returns `frame`; returns the list of frames it was fitted on and estimated."""
    seen = []

    class CBPE:
        def __init__(self, **kwargs):
            seen.append(("init", kwargs))

        def fit(self, reference):
            seen.append(("fit", reference))

        def estimate(self, analysis):
            seen.append(("estimate", analysis))
            return SimpleNamespace(to_df=lambda: frame)

    monkeypatch.setattr(pe, "import_nannyml", lambda: SimpleNamespace(CBPE=CBPE))
    return seen


def _result(**drop) -> pd.DataFrame:
    """One reference chunk and one analysis chunk of accuracy, as (column, field) pairs."""
    rows = {("chunk", "key"): ["r", "a"], ("chunk", "period"): ["reference", "analysis"],
            ("accuracy", "value"): [0.9, 0.6], ("accuracy", "lower_confidence_boundary"): [0.8, 0.5],
            ("accuracy", "upper_confidence_boundary"): [1.0, 0.7], ("accuracy", "alert"): [False, False]}
    frame = pd.DataFrame(rows)
    return frame.drop(columns=[c for c in drop.get("columns", ())])


def _frames():
    reference = pe.build_reference_frame([1, 0], [0.8, 0.2])
    analysis = pe.build_analysis_frame([0.7, 0.3])
    return reference, analysis


# ---------------------------------------------------------------------------------------------------------------- the register
def test_the_register_is_well_formed_and_every_entry_point_exists():
    reg = _register()
    assert reg["schema"] == "gvc.registered-defects/1" and reg["author"] == "Monzia Moodie"
    ids = [d["id"] for d in reg["registered_defects"]]
    assert len(ids) == len(set(ids)) == 4
    for d in reg["registered_defects"]:
        assert set(d) == {"id", "statement", "affects"} and d["statement"].strip()
        assert d["affects"] and len(set(d["affects"])) == len(d["affects"])
        for ref in d["affects"]:
            path, qual = ref.split("::")
            assert path.endswith(".py") and qual in _qualnames(REPO / path), f"{d['id']}: {ref} does not exist"


def test_every_registered_defect_has_exactly_one_witness_and_no_witness_is_orphaned():
    here = {n.name for n in ast.parse(Path(__file__).read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}
    witnesses = {n[len("test_witness_"):] for n in here if n.startswith("test_witness_")}
    assert witnesses == {d["id"].lower().replace("-", "_") for d in _register()["registered_defects"]}


def test_no_registered_id_collides_with_another_register():
    ours = {d["id"] for d in _register()["registered_defects"]}
    theirs = set()
    for rel in OTHER_REGISTERS:
        theirs |= {d["id"] for d in json.loads((REPO / rel).read_text(encoding="utf-8")).get("registered_defects", [])}
    assert not ours & theirs


# --------------------------------------------------------------------------------------------------------------- the witnesses
def test_witness_cbpe_raw_analysis_label_erasure_1(tmp_path, monkeypatch):
    """Through scripts/run_drift_monitor.py run_performance_estimation: the analysis table CARRIES y_true, yet the estimate runs on
    a frame without it and the command exits 0 ('no alert'); estimate_performance itself refuses such a frame -- unreachably."""
    _registered("CBPE-RAW-ANALYSIS-LABEL-ERASURE-1")
    spec = importlib.util.spec_from_file_location("_gvc_run_drift_monitor", REPO / "scripts" / "run_drift_monitor.py")
    monitor = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = monitor
    try:
        spec.loader.exec_module(monitor)
    finally:
        del sys.modules[spec.name]
    pd.DataFrame({"y_true": [1, 0, 1, 0], "y_pred_proba": [0.9, 0.1, 0.8, 0.2], "f": [1.0, 2.0, 3.0, 4.0]}).to_parquet(
        tmp_path / "reference.parquet")
    pd.DataFrame({"y_true": [1, 1, 0, 0], "y_pred_proba": [0.7, 0.6, 0.4, 0.3], "f": [1.5, 2.5, 3.5, 4.5]}).to_parquet(
        tmp_path / "analysis.parquet")                                   # labels where none may exist
    given = []

    def estimate(reference, analysis, metrics=pe.DEFAULT_METRICS, chunk_size=None):
        given.append(analysis)
        return pe.PerformanceEstimate(metrics=list(metrics), chunk_size=1, n_reference=len(reference), n_analysis=len(analysis),
                                      estimates=pd.DataFrame(), analysis_summary={}, alerts={})

    monkeypatch.setattr(pe, "estimate_performance", estimate)
    args = argparse.Namespace(reference_predictions=tmp_path / "reference.parquet",
                              analysis_predictions=tmp_path / "analysis.parquet", cbpe_chunk_size=None,
                              output_dir=tmp_path / "out", release_name="witness")
    assert monitor.run_performance_estimation(args) == 0                 # "no alert"
    assert len(given) == 1 and "y_true" not in given[0].columns          # the labels were erased before the estimator saw them
    monkeypatch.undo()
    labelled = given[0].assign(y_true=[1, 1, 0, 0])
    _stand_in(monkeypatch, _result())
    with pytest.raises(ValueError, match="CONTAINS y_true"):            # the refusal that the command can never reach
        pe.estimate_performance(pe.build_reference_frame([1, 0], [0.8, 0.2]), labelled)


def test_witness_cbpe_prediction_identity_1():
    """The decision is reconstructed, not taken from the record; features join by position; labels are cast, not checked."""
    _registered("CBPE-PREDICTION-IDENTITY-1")
    for builder in (pe.build_reference_frame, pe.build_analysis_frame):
        assert "y_pred" not in inspect.signature(builder).parameters       # no way to pass the decision actually recorded
    analysis = pe.build_analysis_frame([0.49, 0.51])
    assert analysis["y_pred"].tolist() == [0, 1]                           # threshold 0.5, whatever the deployed decision was
    longer = pe.build_analysis_frame([0.2], features=pd.DataFrame({"f": [1.0, 2.0]}, index=["u2", "u1"]))
    assert len(longer) == 2 and math.isnan(longer["y_pred_proba"].iloc[1])   # a row with no score, accepted; unit ids dropped
    assert list(longer.index) == [0, 1]
    reference = pe.build_reference_frame([0.9, 1.9], [0.2, 0.8])
    assert reference["y_true"].tolist() == [0, 1]                          # 0.9 -> 0 and 1.9 -> 1: not labels, accepted


def test_witness_cbpe_result_completeness_1(monkeypatch):
    """A missing metric, a missing alert column and a result without an analysis chunk all come back as 'no alert'."""
    _registered("CBPE-RESULT-COMPLETENESS-1")
    reference, analysis = _frames()
    _stand_in(monkeypatch, _result(columns=[("accuracy", "value")]))
    missing_metric = pe.estimate_performance(reference, analysis, metrics=("accuracy",), chunk_size=1)
    assert missing_metric.analysis_summary == {} and missing_metric.any_alert is False
    _stand_in(monkeypatch, _result(columns=[("accuracy", "alert")]))
    missing_alert = pe.estimate_performance(reference, analysis, metrics=("accuracy",), chunk_size=1)
    assert missing_alert.alerts == {"accuracy": False} and missing_alert.any_alert is False
    _stand_in(monkeypatch, _result().iloc[:1])                            # the reference chunk only
    no_analysis = pe.estimate_performance(reference, analysis, metrics=("accuracy",), chunk_size=1)
    assert math.isnan(no_analysis.analysis_summary["accuracy"]) and no_analysis.any_alert is False


def test_witness_cbpe_chunk_aggregation_scope_1(monkeypatch):
    """The summary is the plain mean of chunk estimates (chunks of 1 and 9 units: 0.7, where the size-weighted value is 0.54); and
    without a period column the reference chunk is averaged in as analysis."""
    _registered("CBPE-CHUNK-AGGREGATION-SCOPE-1")
    reference, analysis = _frames()
    sized = pd.DataFrame({("chunk", "key"): ["a1", "a2"], ("chunk", "period"): ["analysis", "analysis"],
                          ("chunk", "start_index"): [0, 1], ("chunk", "end_index"): [0, 9],
                          ("accuracy", "value"): [0.9, 0.5], ("accuracy", "alert"): [False, False]})
    _stand_in(monkeypatch, sized)
    est = pe.estimate_performance(reference, analysis, metrics=("accuracy",), chunk_size=1)
    assert est.analysis_summary["accuracy"] == pytest.approx(0.7)
    assert (0.9 * 1 + 0.5 * 9) / 10 == pytest.approx(0.54)
    _stand_in(monkeypatch, _result(columns=[("chunk", "period")]))
    no_period = pe.estimate_performance(reference, analysis, metrics=("accuracy",), chunk_size=1)
    assert no_period.analysis_summary["accuracy"] == pytest.approx(0.75) and len(no_period.estimates) == 2
