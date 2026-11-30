"""Tests for the conformal calibration procedure on a legacy substrate, through the forensic inspection (set ax,
2026-11-30: an unbound file is refused at the scientific entry point; the AUROC gate is retired, so a permuted join is
no longer "aborted" by AUROC -- binding and reconciliation are tested in tests/unit/test_conformal_calibration_ax.py)."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from genomic_variant_classifier.conformal import calibrate as CAL

COLUMNS = CAL.ForensicColumns(score="selected_score", label="label", group="gene_symbol", stratum="consequence")


def _substrate(n_genes, per_gene, seed, aligned=True):
    rng = np.random.default_rng(seed)
    rows = []
    for gi in range(n_genes):
        g = f"GENE{gi}"
        for j in range(per_gene):
            y = int(rng.random() < 0.15)
            p = float(np.clip(rng.normal(0.8 if y else 0.2, 0.12), 0, 1))   # the fixture is in range by construction
            cons = rng.choice(["missense_variant", "nonsense", "splice_donor_variant"])
            rows.append({"variant_id": f"v{gi}_{j}", "gene_symbol": g, "consequence": cons,
                         "label": y, "selected_score": p})
    df = pd.DataFrame(rows)
    if not aligned:
        df["selected_score"] = rng.permutation(df["selected_score"].values)
    return df


def _inspect(path, columns=COLUMNS):
    return CAL.inspect_unbound_substrate(path, columns=columns, scope="procedure test")


def test_aligned_calibration_hits_target(tmp_path):
    p = tmp_path / "aligned.parquet"
    _substrate(400, 50, 1).to_parquet(p)
    res = _inspect(p)
    assert res.input["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert res.input["note"] == "an unbound file: nothing ties these scores to a predictor, run or row set"
    cov = res.split_conformal["coverage"]
    assert cov["marginal_ok"]
    assert res.rows["n_cal"] > 0 and res.rows["n_eval"] > 0
    assert abs(cov["marginal_coverage"] - 0.90) < 0.03


def test_a_permuted_join_is_not_detected_by_auroc_and_is_not_gated(tmp_path):
    """Set ax: AUROC is descriptive. A fully permuted file reports AUROC near 0.5 and is inspected, not aborted."""
    p = tmp_path / "broken.parquet"
    _substrate(400, 50, 2, aligned=False).to_parquet(p)
    res = _inspect(p)
    assert abs(res.auroc - 0.5) < 0.05 and res.auroc_use.startswith("descriptive only")


def test_gene_disjoint_split_has_no_overlap(tmp_path):
    df = _substrate(200, 40, 3)
    genes = df["gene_symbol"].astype(str).values
    method = CAL.CalibrationMethod()
    mask = CAL._gene_disjoint_mask(genes, method.cal_frac, method.seed)
    assert not (set(genes[mask]) & set(genes[~mask]))


def test_missing_column_fails_loud(tmp_path):
    p = tmp_path / "nogene.parquet"
    _substrate(50, 20, 4).drop(columns=["gene_symbol"]).to_parquet(p)
    with pytest.raises(CAL.CalibrationRefused, match="column_missing"):
        _inspect(p)


def test_per_stratum_present_when_stratum_col_exists(tmp_path):
    p = tmp_path / "strat.parquet"
    _substrate(300, 40, 5).to_parquet(p)
    cov = _inspect(p).split_conformal["coverage"]
    assert "per_stratum_coverage" in cov
    assert "group_coverage_any" in cov


def test_a_pre_1b_substrate_must_name_its_score_column(tmp_path):
    """A historical file names its actual score column; the inspection records the names it used."""
    p = tmp_path / "legacy.parquet"
    _substrate(400, 50, 6).rename(columns={"selected_score": "ensemble_prob"}).to_parquet(p)
    with pytest.raises(CAL.CalibrationRefused, match="column_missing"):
        _inspect(p)
    res = _inspect(p, CAL.ForensicColumns(score="ensemble_prob", label="label", group="gene_symbol"))
    assert res.input["columns_used"]["score"] == "ensemble_prob" and res.schema == CAL.FORENSIC_SCHEMA
