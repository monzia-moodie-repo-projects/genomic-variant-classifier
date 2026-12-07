"""The set-ax repair of conformal calibration and its command (owner rulings 410b9765 and 3bebb5f6, 2026-11-30), tested
through the normal callers -- calibrate_completed_run, inspect_unbound_substrate, the two writers, the scientific reader
and scripts/run_conformal_calibration.py -- on REAL completed runs written by the production writer
(tests/unit/_run_artifact_support.py). Each group inverts a registered defect's witness, removed with its registration
by this repair; the ruling's acceptance cases and its writer-to-reader comparison oracle are included.

Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import sys
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from struct import pack

import numpy as np
import pandas as pd
import pytest

from genomic_variant_classifier.conformal import calibrate as CAL
from genomic_variant_classifier.conformal.split import conformal_rank
from genomic_variant_classifier.evaluation.prediction_artifacts import (
    COMPLETION_MANIFEST,
    load_completed_split_predictions,
)
from genomic_variant_classifier.prediction_contract import canonical_digest
import tests.unit._run_artifact_support as SUPPORT

REPO = Path(__file__).resolve().parents[2]
#: set cd (CONFORMAL-CALIBRATION-UNIT-MISMATCH-1, rulings 0f7f6db1 and 9e4b64f3): the row-ranked procedure these set-ax
#: tests exercise is now a historical replay only; a new calibration declares a group contract (test_group_calibration_cd)
REPLAY = {"purpose": "historical_replay", "replay_of": "set ax row-ranked calibration (row-historical-replay-v1)"}


# ---------------------------------------------------------------------------------------------------------------------
# Fixtures: real completed runs; the writer's capture is kept as the INDEPENDENT origin of the expected rows
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    from genomic_variant_classifier.evaluation import prediction_artifacts as PA

    seen: dict = {}
    original = PA.RunArtifactWriter.save_split_predictions

    def spy(self, scored, labels, meta, *, role):
        seen[role] = (scored, np.asarray(labels).copy())
        return original(self, scored, labels, meta, role=role)

    mp = pytest.MonkeyPatch()
    mp.setattr(PA.RunArtifactWriter, "save_split_predictions", spy)
    try:
        run = SUPPORT.completed_run(tmp_path_factory.mktemp("ax_cal") / "run" / "full", seed=5, n_val=400)
    finally:
        mp.undo()
    return run, seen


@pytest.fixture(scope="module")
def constant_run(tmp_path_factory):
    """A correctly bound CONSTANT predictor: both members predict the class prior, through the production writer."""
    from sklearn.dummy import DummyClassifier

    mp = pytest.MonkeyPatch()
    mp.setattr(SUPPORT, "fast_roster", lambda: {"logistic_regression": DummyClassifier(strategy="prior"),
                                                "xgboost": DummyClassifier(strategy="prior")})
    try:
        return SUPPORT.completed_run(tmp_path_factory.mktemp("ax_const") / "run" / "full", seed=5, n_val=400)
    finally:
        mp.undo()


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _rewrite_listed(run_dir: Path, name: str, data: bytes) -> None:
    """Replace a listed artefact AND its manifest entry consistently, so the completion check passes and only what
    reads the values can tell."""
    (run_dir / name).write_bytes(data)
    manifest = json.loads((run_dir / COMPLETION_MANIFEST).read_text(encoding="utf-8"))
    manifest["artefacts"][name].update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    (run_dir / COMPLETION_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    import io
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------------------------------
# The ruling's exact comparison oracle (ruling 3bebb5f6, section 3; sample test code, not a production format)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationRow:
    observation_id: str
    prediction_unit_id: str
    variant_identity: str
    label: int
    selected_score: float


def index_rows(rows):
    indexed = {}
    for row in rows:
        ids = (row.observation_id, row.prediction_unit_id, row.variant_identity)
        if any(not isinstance(x, str) or not x.strip() for x in ids):
            raise ValueError("missing row identity")
        if row.observation_id in indexed:
            raise ValueError("duplicate source observation in this split")
        if type(row.label) is not int or row.label not in (0, 1):
            raise ValueError("invalid binary label")
        p = row.selected_score
        if type(p) is not float or not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("invalid binary64 selected score")
        indexed[row.observation_id] = (row.prediction_unit_id, row.variant_identity, row.label, pack(">d", p))
    return indexed


def assert_same_bound_observations(expected, actual):
    left = index_rows(expected)
    right = index_rows(actual)
    if not left or left.keys() != right.keys():
        raise ValueError("different or empty observation universes")
    if any(left[k] != right[k] for k in left):
        raise ValueError("bound identity, label, or selected score changed")


def _expected_rows(capture):
    scored, labels = capture
    return [CalibrationRow(r.source_observation_id, r.prediction_unit_id, r.variant_identity, int(lab), float(p))
            for r, lab, p in zip(scored.result.rows.rows, labels, scored.result.positive_probability())]


def _actual_rows(run, role):
    f = load_completed_split_predictions(run, role).frame
    return [CalibrationRow(o, u, v, int(lab), float(p)) for o, u, v, lab, p in
            zip(f.source_observation_id, f.prediction_unit_id, f.variant_identity, f.label, f.selected_score)]


def _expected_digest(rows):
    return canonical_digest("gvc.calibration-observations.v1", [
        [r.observation_id, r.prediction_unit_id, r.variant_identity, r.label, r.selected_score.hex()] for r in rows])


# CALIBRATION-ALIGNMENT-AUROC-GATE-1 ---------------------------------------------------------------------------------
def test_a_correctly_bound_constant_predictor_is_calibrated_and_its_auroc_is_one_half(constant_run):
    res = CAL.calibrate_completed_run(constant_run, role="val", **REPLAY)
    assert res.auroc == 0.5 and np.unique(load_completed_split_predictions(constant_run, "val").scores).size == 1
    assert res.coverage["abstention"]["full_rate"] == 1.0                   # honest: no decisive classification
    assert not hasattr(CAL, "AlignmentError") and not hasattr(CAL, "load_and_verify")
    assert "evaluation.alignment" not in inspect.getsource(CAL)


def test_the_writer_to_reader_reconciliation_holds_on_the_honest_run(captured):
    run, seen = captured
    for role in ("val", "test"):
        expected = _expected_rows(seen[role])
        assert_same_bound_observations(expected, _actual_rows(run, role))
        purpose = "historical_replay"
        res = CAL.calibrate_completed_run(run, role=role, purpose=purpose, replay_of="the 1c conformal fixture")
        assert res.rows["observations_sha256"] == _expected_digest(expected)


def test_a_within_class_permutation_keeps_auroc_and_counts_but_fails_reconciliation(captured, tmp_path):
    run, seen = captured
    honest = CAL.calibrate_completed_run(run, role="val", **REPLAY)
    bad = _copy(run, tmp_path / "r")
    frame = pd.read_parquet(bad / "val_predictions.parquet")
    rng = np.random.default_rng(0)
    scores = frame["selected_score"].to_numpy().copy()
    for c in (0, 1):
        idx = np.flatnonzero(frame["label"].to_numpy() == c)
        scores[idx] = scores[rng.permutation(idx)]
    frame["selected_score"] = scores
    _rewrite_listed(bad, "val_predictions.parquet", _parquet_bytes(frame))
    moved = CAL.calibrate_completed_run(bad, role="val", **REPLAY)
    assert (scores != load_completed_split_predictions(run, "val").scores).sum() > 300
    assert moved.auroc == honest.auroc and moved.n_total == honest.n_total          # AUROC cannot see it
    expected = _expected_rows(seen["val"])
    assert moved.rows["observations_sha256"] != _expected_digest(expected)
    with pytest.raises(ValueError, match="bound identity, label, or selected score changed"):
        assert_same_bound_observations(expected, _actual_rows(bad, "val"))


def test_a_wrong_group_binding_is_refused_or_visible_in_its_recorded_digest(captured):
    run, _ = captured
    frame = load_completed_split_predictions(run, "val").frame
    genes = dict(zip(frame.source_observation_id, frame.gene_symbol))
    joined = CAL.calibrate_completed_run(run, role="val", **REPLAY, groups=genes)
    src = joined.rows["group_source"]
    assert src["kind"] == "joined_by_source_observation_id" and src["n"] == 400
    assert src["sha256"] == canonical_digest("gvc.calibration-join.v1", sorted([k, v] for k, v in genes.items()))
    keys = list(genes)
    swapped = dict(genes, **{keys[0]: genes[keys[1]], keys[1]: genes[keys[0]]})
    assert genes[keys[0]] != genes[keys[1]]
    other = CAL.calibrate_completed_run(run, role="val", **REPLAY, groups=swapped)
    assert other.rows["group_source"]["sha256"] != src["sha256"]
    for bad, code in (({k: v for k, v in list(genes.items())[1:]}, "join_universe_mismatch"),
                      (dict(genes, extra="G"), "join_universe_mismatch"),
                      (dict(genes, **{keys[0]: " "}), "join_value_missing"),
                      ([("a", "b")], "invalid_join")):
        with pytest.raises(CAL.CalibrationRefused) as exc:
            CAL.calibrate_completed_run(run, role="val", **REPLAY, groups=bad)
        assert exc.value.code == code
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate_completed_run(run, role="val", **REPLAY,
                                    strata={k: "missense" for k in keys[:-1]})
    assert exc.value.code == "join_universe_mismatch"


def test_a_changed_class_axis_is_refused(captured, tmp_path):
    run, _ = captured
    bad = _copy(run, tmp_path / "r")
    blocks = json.loads((bad / "val_prediction_blocks.json").read_text(encoding="utf-8"))
    blocks["result_block"]["class_order"] = [["int", "1"], ["int", "0"]]
    _rewrite_listed(bad, "val_prediction_blocks.json", json.dumps(blocks).encode("utf-8"))
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate_completed_run(bad, role="val", purpose="method_development")
    assert exc.value.code == "class_axis_mismatch"


# CALIBRATION-SCORE-DOMAIN-COERCION-1 --------------------------------------------------------------------------------
def _legacy(n_genes=80, per_gene=10, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n_genes * per_gene) < 0.3).astype(np.int64)
    p = np.clip(rng.normal(np.where(y == 1, 0.75, 0.25), 0.12), 0.0, 1.0)   # the FIXTURE is in range by construction
    return pd.DataFrame({"gene_symbol": [f"G{i // per_gene}" for i in range(len(y))], "label": y,
                         "ensemble_prob": p, "consequence": rng.choice(["missense", "stop_gained"], len(y))})


COLUMNS = CAL.ForensicColumns(score="ensemble_prob", label="label", group="gene_symbol", stratum="consequence")


def _inspect(df, tmp_path, **kw):
    path = tmp_path / "legacy.parquet"
    df.to_parquet(path, index=False)
    return CAL.inspect_unbound_substrate(path, columns=kw.pop("columns", COLUMNS), scope=kw.pop("scope", "probe"), **kw)


def test_an_out_of_domain_score_is_refused_never_clipped(tmp_path):
    df = _legacy()
    df["ensemble_prob"] = df["ensemble_prob"] * 6 - 2                        # the witness's probe
    with pytest.raises(CAL.CalibrationRefused) as exc:
        _inspect(df, tmp_path)
    assert exc.value.code == "score_out_of_domain"
    for bad in (np.inf, -0.01, 1.0000001):
        df = _legacy()
        df.loc[3, "ensemble_prob"] = bad
        with pytest.raises(CAL.CalibrationRefused):
            _inspect(df, tmp_path)
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL._binary_prob_matrix(np.array([0.2, 1.5]))
    assert exc.value.code == "score_out_of_domain"


def test_malformed_numeric_text_and_impossible_labels_are_refused(tmp_path):
    df = _legacy()
    df["ensemble_prob"] = df["ensemble_prob"].map(repr)
    with pytest.raises(CAL.CalibrationRefused, match="not coerced"):
        _inspect(df, tmp_path)
    for label in (np.array(["1"] * 800, dtype=object), np.full(800, True), np.full(800, 2), np.full(800, 0.5)):
        df = _legacy()
        df["label"] = label
        with pytest.raises(CAL.CalibrationRefused) as exc:
            _inspect(df, tmp_path)
        assert exc.value.code == "invalid_label"


def test_genuinely_missing_values_are_excluded_and_counted(tmp_path):
    df = _legacy()
    df["label"] = df["label"].astype(float)
    df.loc[60:69, "label"] = np.nan
    df.loc[70:74, "ensemble_prob"] = np.nan
    df.loc[65, "ensemble_prob"] = np.nan                                      # both missing: counted once, as label
    res = _inspect(df, tmp_path)
    assert res.rows == {"input": 800, "excluded_missing_label": 10, "excluded_missing_score_only": 5, "used": 785,
                        "n_cal": res.rows["n_cal"], "n_eval": 785 - res.rows["n_cal"]}
    df.loc[100, "gene_symbol"] = None
    with pytest.raises(CAL.CalibrationRefused, match="no gene identity"):
        _inspect(df, tmp_path)


# CALIBRATION-SPLIT-PURPOSE-UNDECLARED-1 -----------------------------------------------------------------------------
def test_the_split_role_and_purpose_have_no_default():
    params = inspect.signature(CAL.calibrate_completed_run).parameters
    for name in ("role", "purpose"):
        assert params[name].default is inspect.Parameter.empty and params[name].kind is inspect.Parameter.KEYWORD_ONLY
    cli = (REPO / "scripts/run_conformal_calibration.py").read_text(encoding="utf-8")
    assert 'default="test"' not in cli and "AUROC (gate)" not in cli and "AUROC (descriptive)" in cli


def _exposure(run, role="test", prior=()):
    blocks = load_completed_split_predictions(run, role).blocks
    return CAL.SplitExposureRecord(role, blocks["split_sha256"], blocks["rows_sha256"], "frozen test population P1",
                                   prior)


def test_unauthorized_split_use_is_refused_independently_of_the_binding(captured):
    run, _ = captured
    cases = [
        (dict(role="test", purpose="method_development"), "unauthorized_split_use"),
        (dict(role="train", purpose="final_heldout_claim", exposure=None), "unauthorized_split_use"),
        (dict(role="test", purpose="final_heldout_claim"), "exposure_record_required"),
        (dict(role="test", purpose="final_heldout_claim", exposure=_exposure(run, prior=("conformal demo 2026-05",))),
         "split_previously_exposed"),
        (dict(role="test", purpose="historical_replay"), "replay_of_required"),
        (dict(role="val", purpose="method_development", replay_of="x"), "argument_not_applicable"),
        (dict(role="val", purpose="method_development", exposure=_exposure(run)), "argument_not_applicable"),
        (dict(role="validation", purpose="method_development"), "split_role_undeclared"),
        (dict(role="val", purpose="tuning"), "purpose_undeclared"),
    ]
    for kwargs, code in cases:
        with pytest.raises(CAL.CalibrationRefused) as exc:
            CAL.calibrate_completed_run(run, **kwargs)
        assert exc.value.code == code, kwargs
    val_blocks = load_completed_split_predictions(run, "val").blocks
    other = CAL.SplitExposureRecord("test", val_blocks["split_sha256"], val_blocks["rows_sha256"], "P1")
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate_completed_run(run, role="test", purpose="final_heldout_claim", exposure=other)
    assert exc.value.code == "exposure_record_mismatch"


def test_a_final_claim_on_a_preserved_unexposed_split_records_its_exposure(captured):
    run, _ = captured
    record = _exposure(run)
    frame = load_completed_split_predictions(run, "test").frame
    contract = CAL.CalibrationContract("gene_symbol", "source_observation", "new_group_uniform_member",
                                       "group-hcp-member-v1", None, None, None, None)
    res = CAL.calibrate_completed_run(run, role="test", purpose="final_heldout_claim", exposure=record,
                                      contract=contract, groups=dict(zip(frame.source_observation_id, frame.gene_symbol)))
    assert res.use == {"role": "test", "purpose": "final_heldout_claim", "replay_of": None,
                       "exposure": record.record(), "scientific_status": CAL.SCIENTIFIC_STATUS["final_heldout_claim"]}
    for bad in (dict(role="validation"), dict(split_sha256="x"), dict(preserved_population=" "),
                dict(prior_exposures=["a list"]), dict(prior_exposures=("a", "a"))):
        with pytest.raises(CAL.CalibrationRefused):
            CAL.SplitExposureRecord(**{**record.record(), "prior_exposures": (), **bad})


# THRESHOLD PROVENANCE (ruling 410b9765, section 2) -------------------------------------------------------------------
def test_every_class_reports_the_threshold_it_received_through_the_normal_caller(captured):
    run, _ = captured
    pooled = CAL.calibrate_completed_run(run, role="val", **REPLAY,
                                         method=CAL.CalibrationMethod(min_group=100))
    c0, c1 = pooled.mondrian["per_class"]
    n_cal = pooled.n_cal
    assert (c0["threshold_kind"], c0["rank_of"], c0["establishes_class_conditional_coverage"]) == (
        "finite_classwise", "group", True)
    assert c1["eligible_calibration_units"] < 100 and (c1["threshold_kind"], c1["threshold_source"], c1["rank"],
                                                       c1["rank_of"]) == (
        "pooled_descriptive_fallback", "pooled_fallback", conformal_rank(n_cal, 0.1), "pooled")
    assert c1["establishes_class_conditional_coverage"] is False and c1["threshold"] == pytest.approx(
        CAL.calibrate_completed_run(run, role="val", **REPLAY).q_hat_lac)
    classwise = CAL.calibrate_completed_run(run, role="val", **REPLAY,
                                            method=CAL.CalibrationMethod(min_group=100, small_group_rule="classwise"))
    w1 = classwise.mondrian["per_class"][1]
    assert (w1["threshold_kind"], w1["rank"], w1["rank_of"]) == (
        "finite_classwise", conformal_rank(w1["eligible_calibration_units"], 0.1), "group")
    for r in (c0, c1):
        assert sum(r["set_size_distribution"].values()) == r["evaluation_support"]
        assert set(r) >= {"eligible_calibration_units", "unit", "threshold_source", "rank", "threshold_state",
                          "evaluation_support", "observed_coverage", "set_size_distribution", "gene_weighted_coverage"}


def test_an_absent_class_is_enumerated_and_tagged(tmp_path):
    df = _legacy()
    df["label"] = 0
    for rule, state in (("pooled_fallback", "finite"), ("classwise", "always_include")):
        res = _inspect(df, tmp_path, method=CAL.CalibrationMethod(small_group_rule=rule))
        c1 = res.mondrian["per_class"][1]
        assert (c1["threshold_kind"], c1["eligible_calibration_units"], c1["evaluation_support"]) == ("class_absent", 0, 0)
        assert c1["threshold_state"] == state and c1["observed_coverage"] is None
        assert res.mondrian["class_universe"] == [0, 1] and res.auroc is None
    json.dumps(res.to_dict(), allow_nan=False)                                # no Infinity token, no NaN


# THE UNBOUND PATH AND THE WRITERS ------------------------------------------------------------------------------------
def test_an_unbound_file_is_refused_at_the_scientific_entry_and_remains_inspectable(tmp_path):
    path = tmp_path / "legacy.parquet"
    _legacy().to_parquet(path, index=False)
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate(path)
    assert exc.value.code == "unbound_scientific_input"
    res = CAL.inspect_unbound_substrate(path, columns=COLUMNS, scope="reproduce a historical threshold")
    assert type(res) is CAL.ForensicCalibration and not isinstance(res, CAL.CalibrationResult)
    assert res.input["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert res.input["columns_present"] == ["gene_symbol", "label", "ensemble_prob", "consequence"]
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.write_calibration_result(res, tmp_path / "out")
    assert exc.value.code == "not_a_scientific_result" and not (tmp_path / "out").exists()
    with pytest.raises(CAL.CalibrationRefused):
        CAL.inspect_unbound_substrate(path, columns=COLUMNS, scope="  ")
    j, m = CAL.write_forensic_inspection(res, tmp_path / "f")
    assert sorted(p.name for p in (tmp_path / "f").iterdir()) == [CAL.FORENSIC_JSON, CAL.FORENSIC_MD]
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.read_calibration_summary(j)
    assert exc.value.code == "forensic_document"


def test_the_scientific_reader_accepts_only_a_current_bound_summary(captured, tmp_path):
    run, _ = captured
    j, _ = CAL.write_calibration_result(CAL.calibrate_completed_run(run, role="val", **REPLAY),
                                        tmp_path / "s")
    doc = CAL.read_calibration_summary(j)
    assert doc["schema"] == CAL.SCIENTIFIC_SCHEMA and doc["use"]["purpose"] == "historical_replay"
    for change in ({"schema": "gvc.conformal-calibration/1"}, {"substrate": {"bound": False}}, {"use": {}}):
        p = tmp_path / "x.json"
        p.write_text(json.dumps({**doc, **change}), encoding="utf-8")
        with pytest.raises(CAL.CalibrationRefused):
            CAL.read_calibration_summary(p)
    p.write_text(json.dumps(doc).replace('"auroc": ', '"auroc": NaN, "x": ', 1), encoding="utf-8")
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.read_calibration_summary(p)
    assert exc.value.code == "unreadable_summary"


# THE COMMAND: CLI, JSON and Markdown agree (ruling 3bebb5f6, delivery order 3) ---------------------------------------
def _cli(monkeypatch, argv):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    sys.modules.pop("run_conformal_calibration", None)
    import run_conformal_calibration as R
    return R.main(argv)


def _expected_lines(doc):
    split = doc["split_conformal"]
    lines = [f"AUROC (descriptive): {CAL._f(doc['auroc'])} -- {doc['auroc_use']}",
             f"Split conformal (row-historical-replay-v1): threshold {CAL._f(split['threshold'])} ({split['state']}); marginal coverage "
             f"{CAL._f(split['coverage']['marginal_coverage'])} (target {CAL._f(split['coverage']['target'])})"]
    for r in doc["mondrian"]["per_class"]:
        lines.append(f"Mondrian class {r['target_class']}: {r['threshold_kind']} (source {r['threshold_source']}, "
                     f"{r['eligible_calibration_units']} calibration units); coverage "
                     f"{CAL._f(r['observed_coverage'])} on {r['evaluation_support']}")
        lines.append(f"| {r['target_class']} | {r['eligible_calibration_units']} | {r['calibration_genes']} | "
                     f"{r['threshold_kind']} | {r['threshold_source']} | {r['rank']} ({r['rank_of']}) | "
                     f"{CAL._f(r['threshold'])} | {r['evaluation_support']} | {CAL._f(r['observed_coverage'])} | ")
    return lines


def test_the_command_json_and_markdown_agree(captured, monkeypatch, capsys, tmp_path):
    run, _ = captured
    out = tmp_path / "out"
    assert _cli(monkeypatch, ["--run-dir", str(run), "--role", "val", "--purpose", "historical_replay", "--replay-of", REPLAY["replay_of"],
                              "--min-group", "100", "--outdir", str(out)]) == 0
    console = capsys.readouterr().out
    doc = json.loads((out / CAL.SUMMARY_JSON).read_text(encoding="utf-8"))
    md = (out / CAL.REPORT_MD).read_text(encoding="utf-8")
    assert doc == CAL.calibrate_completed_run(run, role="val", **REPLAY,
                                              method=CAL.CalibrationMethod(min_group=100)).to_dict()
    assert md == CAL.render_calibration_markdown(doc)
    for line in _expected_lines(doc):
        assert line in (md if line.startswith("|") else console), line
    assert f"AUROC (area under the receiver operating characteristic curve, descriptive): {CAL._f(doc['auroc'])}" in md
    assert "Class 1 (pooled_descriptive_fallback): no class-conditional coverage is established" in md
    assert doc["substrate"]["combiner_sha256"] == load_completed_split_predictions(run, "val").predictor[
        "combiner_sha256"] and "AUROC (gate)" not in console + md


def test_the_command_refuses_undeclared_use_and_unbound_input_and_writes_nothing(captured, monkeypatch, capsys,
                                                                                  tmp_path):
    run, _ = captured
    legacy = tmp_path / "legacy.parquet"
    _legacy().to_parquet(legacy, index=False)
    refusals = [
        ["--run-dir", str(run)],
        ["--run-dir", str(run), "--role", "test", "--purpose", "method_development"],
        ["--run-dir", str(run), "--role", "val", "--purpose", "method_development", "--score-col", "xgboost_prob"],
        ["--substrate", str(legacy)],
        ["--inspect-unbound", str(legacy), "--score-col", "ensemble_prob", "--label-col", "label",
         "--group-col", "gene_symbol"],
        ["--inspect-unbound", str(legacy), "--score-col", "ensemble_prob", "--label-col", "label",
         "--group-col", "gene_symbol", "--scope", "s", "--role", "test"],
        ["--run-dir", str(tmp_path / "missing"), "--role", "val", "--purpose", "method_development"],
    ]
    for i, argv in enumerate(refusals):
        out = tmp_path / f"o{i}"
        assert _cli(monkeypatch, argv + ["--outdir", str(out)]) == 2, argv
        assert not out.exists(), argv
        assert ("REFUSED" in capsys.readouterr().out) or i == len(refusals) - 1


def test_the_forensic_command_writes_only_forensic_files(monkeypatch, capsys, tmp_path):
    legacy = tmp_path / "legacy.parquet"
    _legacy().to_parquet(legacy, index=False)
    out = tmp_path / "f"
    assert _cli(monkeypatch, ["--inspect-unbound", str(legacy), "--score-col", "ensemble_prob", "--label-col", "label",
                              "--group-col", "gene_symbol", "--stratum-col", "consequence", "--scope",
                              "reproduce a historical threshold", "--outdir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [CAL.FORENSIC_JSON, CAL.FORENSIC_MD]
    doc = json.loads((out / CAL.FORENSIC_JSON).read_text(encoding="utf-8"))
    md = (out / CAL.FORENSIC_MD).read_text(encoding="utf-8")
    assert doc["schema"] == CAL.FORENSIC_SCHEMA and md == CAL.render_forensic_markdown(doc)
    assert "not calibrated evidence" in md and doc["scope"] == "reproduce a historical threshold"
    console = capsys.readouterr().out
    assert all(line in console for line in _expected_lines(doc) if not line.startswith("|"))
