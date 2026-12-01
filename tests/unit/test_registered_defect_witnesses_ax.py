"""Executable witnesses of the evaluation-interface defects registered for set ax (owner rulings 410b9765 and 3bebb5f6,
2026-11-30), in docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json.

Convention of tests/unit/test_registered_defect_witnesses.py: each witness PASSES while its defect exists, through the entry
point the register names, so the registration is evidence, not prose. A repair sees its witness FAIL and removes the
witness and the registration together, in the same change, adding the inverted test. All 19 registered defects are
repaired by set ax (risk control, the analysis contract, the conformal estimators and calibration); the register is empty
and these integrity tests keep it and this file in step for any later registration. Author: Monzia Moodie."""
from __future__ import annotations

import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json"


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
    assert len(ids) == len(set(ids)) == 0      # 19 registered; all repaired: 8 risk control, 4 contract, 4 estimator, 3 calibration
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
