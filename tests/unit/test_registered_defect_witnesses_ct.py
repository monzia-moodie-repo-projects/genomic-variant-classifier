"""Executable witnesses of the defects registered for set ct (owner ruling 007f6893 of 2026-12-10, CR-21 and CR-22; evaluation cs,
refinements R2 and R3), in docs/census/REGISTERED_DEFECTS_ct.json.

Convention of tests/unit/test_registered_defect_witnesses.py: each witness PASSES while its defect exists, through the entry point
the register names, so the registration is evidence, not prose. A repair sees its witness FAIL and removes the witness and the
registration together, in the same change, adding the inverted test. The integrity tests keep the register and this file in step.
The trace witness reuses the evaluation-boundary fixtures of tests/unit/test_inference_evaluation_boundary.py unchanged; the
code-identity witnesses run the repository's own code_identity.py (Git blob 18197be9, verified below). Author: Monzia Moodie."""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import shutil
from pathlib import Path

from genomic_variant_classifier import code_identity
from genomic_variant_classifier.inference import evaluation_boundary as eb
from genomic_variant_classifier.inference import run_intent as ri
from genomic_variant_classifier.inference.exposure_outcomes import exposure_trace_sha256
from tests.unit import test_inference_evaluation_boundary as boundary

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs/census/REGISTERED_DEFECTS_ct.json"
OTHER_REGISTERS = ("docs/census/FEATURE_CENSUS_1D1a.json", "docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json",
                   "docs/census/REGISTERED_DEFECTS_cd.json", "docs/census/REGISTERED_DEFECTS_cr.json",
                   "docs/census/REGISTERED_DEFECTS_ct4.json")
CODE_IDENTITY_BLOB = "18197be95805531c2e17fe1d71a101b6c2590ef4"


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


def _git_blob(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def _same_digest_different_results(symbol: str, first: str, second: str, invoke) -> str:
    digests = [code_identity.closure_digest_of_text("case.py::" + symbol, text) for text in (first, second)]
    results = []
    for text in (first, second):
        namespace: dict = {}
        exec(compile(text, "case.py", "exec"), namespace)          # noqa: S102 -- the witness's own two literal programs
        results.append(invoke(namespace))
    assert digests[0] == digests[1] and results[0] != results[1], (digests, results)
    return digests[0]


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


def test_the_code_identity_witnesses_run_the_audited_blob():
    """The owner's witnesses were run against Git blob 18197be9 (main 6ab993bb); a change of code_identity.py must face them."""
    assert _git_blob((REPO / "src/genomic_variant_classifier/code_identity.py").read_bytes()) == CODE_IDENTITY_BLOB


def test_witness_exposure_trace_consumption_binding_1(tmp_path, monkeypatch):
    """Through eb.assess_execution: the module's own read_exposure_trace parses trace A; the directory's files are then replaced by
    trace B before the digest is computed. The verdict is trace A's; the published identity is trace B's."""
    _registered("EXPOSURE-TRACE-CONSUMPTION-BINDING-1")
    trace_a, score_a = boundary.write_run(tmp_path / "a", x2="mixture")
    trace_b, _ = boundary.write_run(tmp_path / "b", x2="scored")
    digest_a, digest_b = exposure_trace_sha256(trace_a), exposure_trace_sha256(trace_b)
    assert digest_a != digest_b
    raw, digest = boundary.run_bytes(tmp_path / "intent", ri.Stage.CONFIRMATORY)
    intent = ri.admit_run_intent(raw, digest)
    real = eb.read_exposure_trace

    def parse_then_the_files_change(directory):
        events = real(directory)
        for p in list(directory.iterdir()):
            p.unlink()
        for p in trace_b.iterdir():
            shutil.copyfile(p, directory / p.name)
        return events

    monkeypatch.setattr(eb, "read_exposure_trace", parse_then_the_files_change)
    assessment = eb.assess_execution(intent, digest, boundary.PLAN, trace_a, score_a)
    assert assessment.primary_status == "withheld" and dict(assessment.outcomes)["X2"] == "mixture_estimate_invalid"   # trace A
    assert assessment.exposure_trace_sha256 == digest_b != digest_a                                                     # trace B


def test_witness_code_identity_literal_normalization_1():
    _registered("CODE-IDENTITY-LITERAL-NORMALIZATION-1")
    _same_digest_different_results("f", 'def f():\n    return """first\n\nlast"""\n', 'def f():\n    return """first\nlast"""\n',
                                   lambda ns: ns["f"]())


def test_witness_code_identity_late_binding_1():
    _registered("CODE-IDENTITY-LATE-BINDING-1")
    _same_digest_different_results("f", "SCALE = 1\nSCALE = 2\ndef f():\n    return SCALE\n",
                                   "SCALE = 1\nSCALE = 3\ndef f():\n    return SCALE\n", lambda ns: ns["f"]())


def test_witness_code_identity_class_context_1():
    """(a) The owner's witness: a class attribute read through self. (b) The consumer the ruling's condition asks for (evaluation
    cs, R3): the census binds DataPrepPipeline._load_and_label, and its digest stays the census's value when the null-key guard it
    calls through self is reduced to `return None`."""
    _registered("CODE-IDENTITY-CLASS-CONTEXT-1")
    _same_digest_different_results("C.f", "class C:\n    value = 1\n    def f(self):\n        return self.value\n",
                                   "class C:\n    value = 2\n    def f(self):\n        return self.value\n", lambda ns: ns["C"]().f())
    rel = "src/genomic_variant_classifier/data/real_data_prep.py"
    symbol = rel + "::DataPrepPipeline._load_and_label"
    text = (REPO / rel).read_bytes().decode("utf-8")
    census = (REPO / "docs/census/FEATURE_CENSUS_1D1a.json").read_text(encoding="utf-8")
    bound = code_identity.closure_digest_of_text(symbol, text)
    assert bound in census                                           # the consumer binds exactly this method-only digest
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataPrepPipeline")
    guard = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_assert_clean_cohort")
    assert any(isinstance(c, ast.Attribute) and c.attr == "_assert_clean_cohort" for c in ast.walk(
        next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_load_and_label")))
    first = guard.body[0]
    start = (guard.body[1].lineno - 1 if len(guard.body) > 1 else first.end_lineno) if (
        isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)) else first.lineno - 1
    lines = text.splitlines(keepends=True)
    gutted = "".join(lines[:start]) + " " * guard.body[-1].col_offset + "return None\n" + "".join(lines[guard.end_lineno:])
    ast.parse(gutted)
    assert code_identity.closure_digest_of_text(symbol, gutted) == bound
