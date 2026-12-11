"""Executable witness of the defect registered for set cr (owner ruling 8be995f2, CQ-10, 2026-12-09), in
docs/census/REGISTERED_DEFECTS_cr.json.

Convention of tests/unit/test_registered_defect_witnesses.py: the witness PASSES while its defect exists, through the entry
point the register names, so the registration is evidence, not prose. The repair (before the first asthma benchmark result is
released) sees the witness FAIL and removes the witness and the registration together, in the same change, adding the
inverted test. The integrity tests keep the register and this file in step. The witness reuses the evaluation-boundary
fixtures of tests/unit/test_inference_evaluation_boundary.py unchanged. Author: Monzia Moodie."""
from __future__ import annotations

import ast
import json
import logging
from pathlib import Path

from genomic_variant_classifier.inference import run_intent as ri
from tests.unit import test_inference_evaluation_boundary as boundary

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs/census/REGISTERED_DEFECTS_cr.json"
OTHER_REGISTERS = ("docs/census/FEATURE_CENSUS_1D1a.json", "docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json",
                   "docs/census/REGISTERED_DEFECTS_cd.json", "docs/census/REGISTERED_DEFECTS_ct.json",
                   "docs/census/REGISTERED_DEFECTS_ct4.json")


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


def test_the_register_is_well_formed_and_every_entry_point_exists():
    reg = _register()
    assert reg["schema"] == "gvc.registered-defects/1" and reg["author"] == "Monzia Moodie"
    ids = [d["id"] for d in reg["registered_defects"]]
    assert len(ids) == len(set(ids)) == 1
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


def test_witness_evaluation_endpoint_contract_binding_1(tmp_path):
    """Through eb.evaluate, with the repository's own fixtures: (a) an endpoint computed at k = 50, (b) an impossible recovery
    count and (c) a run intent sealing placeholder contract, environment and tree identities are all released as "evaluated"."""
    _registered("EVALUATION-ENDPOINT-CONTRACT-BINDING-1")
    confirmatory = dict(run_stage=ri.Stage.CONFIRMATORY, eval_stage=ri.Stage.CONFIRMATORY)
    at50 = boundary.evaluate(tmp_path / "a", endpoint=boundary.Endpoint(result={"delta_h50": 7, "k": 50}), **confirmatory)
    assert at50["status"] == "evaluated" and at50["endpoint"] == {"delta_h50": 7, "k": 50}
    impossible = boundary.evaluate(tmp_path / "b", endpoint=boundary.Endpoint(result={"delta_h20": 999}), **confirmatory)
    assert impossible["status"] == "evaluated" and impossible["endpoint"]["delta_h20"] == 999
    raw, digest = boundary.run_bytes(tmp_path / "c")
    intent = ri.admit_run_intent(raw, digest)
    assert (intent.contract_sha256, intent.environment_sha256, intent.implementation_tree) == ("c" * 64, "e" * 64, "a" * 40)
