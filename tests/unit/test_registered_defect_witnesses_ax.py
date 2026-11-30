"""Executable witnesses of the evaluation-interface defects registered for set ax (owner rulings 410b9765 and 3bebb5f6,
2026-11-30), in docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json.

Convention of tests/unit/test_registered_defect_witnesses.py: each witness PASSES while its defect exists, through the entry
point the register names (four are module-private helpers: _upper_bound, _verify_frame, _calibrate_frame, _validate), so the
registration is evidence, not prose. The ax repair will see each witness FAIL: it must remove the witness and the registration
together, in the same change, and add the inverted test. Author: Monzia Moodie."""
from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json"
H = "a" * 64


def _register() -> dict:
    return json.loads(REGISTER.read_text(encoding="utf-8"))


def _registered(defect_id: str) -> None:
    ids = {d["id"] for d in _register()["registered_defects"]}
    assert defect_id in ids, f"{defect_id} is witnessed here but not registered"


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


def test_the_register_is_well_formed_and_every_entry_point_exists():
    reg = _register()
    assert reg["schema"] == "gvc.evaluation-interface-defects/1"
    defects = reg["registered_defects"]
    ids = [d["id"] for d in defects]
    assert len(ids) == len(set(ids)) == 3      # 19 registered; 8 risk-control, 4 contract and 4 estimator defects repaired
    for d in defects:
        assert set(d) == {"id", "statement", "affects"} and d["statement"].strip()
        assert d["affects"] and len(set(d["affects"])) == len(d["affects"])
        for ref in d["affects"]:
            path, qual = ref.split("::")
            assert qual in _qualnames(REPO / path), f"{d['id']}: {ref} does not exist"


def test_every_registered_defect_has_exactly_one_witness_and_no_witness_is_orphaned():
    here = {n.name for n in ast.parse(Path(__file__).read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}
    witnesses = {n[len("test_witness_"):] for n in here if n.startswith("test_witness_")}
    expected = {d["id"].lower().replace("-", "_") for d in _register()["registered_defects"]}
    assert witnesses == expected


# --- calibration ----------------------------------------------------------------------------------------------------
def _frame_run(scores, labels):
    from genomic_variant_classifier.conformal import calibrate as cal
    genes = np.array([f"G{i % 40}" for i in range(len(scores))], dtype=object)
    cfg = cal.CalibrationConfig(score_col="s", label_col="y", group_col="g", stratum_col="none")
    df = pd.DataFrame({"s": scores, "y": labels, "g": genes})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cal._calibrate_frame(cal._verify_frame(df, cfg), cfg, {"witness": "ax"})


def _aligned(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    return np.clip(y * 0.7 + rng.normal(0.15, 0.1, n), 0.001, 0.999), y, rng


def test_witness_calibration_alignment_auroc_gate_1():
    _registered("CALIBRATION-ALIGNMENT-AUROC-GATE-1")
    p, y, rng = _aligned()
    moved = p.copy()
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        moved[idx] = p[rng.permutation(idx)]
    assert (moved != p).sum() > 350 and _frame_run(moved, y).auroc == pytest.approx(1.0)   # misjoined, accepted
    with pytest.raises(Exception, match="join is broken"):
        _frame_run(np.full(len(y), 0.5), y)                                                 # aligned, refused


def test_witness_calibration_score_domain_coercion_1():
    _registered("CALIBRATION-SCORE-DOMAIN-COERCION-1")
    p, y, _ = _aligned()
    assert _frame_run(p * 6 - 2, y).q_hat_lac == pytest.approx(0.0)


def test_witness_calibration_split_purpose_undeclared_1():
    _registered("CALIBRATION-SPLIT-PURPOSE-UNDECLARED-1")
    import inspect
    from genomic_variant_classifier.conformal import calibrate as cal
    assert inspect.signature(cal.calibrate_completed_run).parameters["role"].default == "test"
    cli = (REPO / "scripts/run_conformal_calibration.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--role", default="test"' in cli and "AUROC (gate)" in cli
