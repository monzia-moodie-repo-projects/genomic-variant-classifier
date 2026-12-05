"""T1 census implementations A and B on the synthetic world, reconciled by the pinned C0-D1 reconcile.py; independent
manifest-to-output reconciliation catches an allele omitted by BOTH implementations. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import t1_census_a as CA  # noqa: E402
import t1_census_b as CB  # noqa: E402
import t1_selected as T  # noqa: E402
import t1_reconcile_inputs as RI  # noqa: E402
from test_t1_selected import STAGE2, pytestmark, world  # noqa: E402,F401

PKG = Path("/tmp/claude-0/s1x/bm/repo/records/measurements/preregistered-studies/REC-2cb5d60494664529ab711816d589d1a4/artifacts")
CENSUS_STREAM = PKG / "package" / "census_stream.py"
CENSUS_SQL = PKG / "package" / "census_sql.py"
RECONCILE_D1 = PKG / "deviation-c0-d1" / "reconcile.py"
MULTISET = PKG / "package" / "record_multiset.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def census_cfg(sel_cfg, decisions):
    P, Q = sel_cfg["paths"], sel_cfg["pins"]
    keys = ("crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations", "canonical_segments", "canonical_witness_json",
            "canonical_witness_rows", "alphamissense", "aj_package_dir", "adjudication")
    return {"paths": {**{k: P[k] for k in keys}, "stage2_py": STAGE2, "decisions": str(decisions),
                      "census_stream_py": str(CENSUS_STREAM), "census_sql_py": str(CENSUS_SQL)},
            "pins": {**{k: Q[k] for k in keys if k not in ("aj_package_dir",)}, "aj_modules": Q["aj_modules"],
                     "am_data_rows": Q["am_data_rows"], "fasta": Q["fasta"], "stage2_py": sha(STAGE2),
                     "decisions": sha(decisions), "census_stream_py": sha(CENSUS_STREAM), "census_sql_py": sha(CENSUS_SQL)}}


@pytest.fixture
def census(tmp_path):
    sel_cfg, w, keys = world(tmp_path)
    T.run(sel_cfg, str(tmp_path / "sel"))
    cfg = census_cfg(sel_cfg, tmp_path / "sel" / "decisions.jsonl.gz")
    (tmp_path / "census.json").write_text(json.dumps(cfg))
    CA.run(cfg, str(tmp_path / "A"))
    assert CB.main(str(tmp_path / "census.json"), str(tmp_path / "B")) == 0
    rdir = tmp_path / "rec"
    rdir.mkdir()
    shutil.copy(RECONCILE_D1, rdir / "reconcile.py")
    shutil.copy(MULTISET, rdir / "record_multiset.py")
    return tmp_path, rdir


def reconcile(rdir, a, b, out):
    r = subprocess.run([sys.executable, "-I", "-B", str(rdir / "reconcile.py"), str(a), str(b), str(out)],
                       capture_output=True, text=True)
    return r.returncode, json.loads(Path(out).read_text())


def test_a_and_b_agree_exactly_and_the_census_closes(census):
    tmp, rdir = census
    a, b = tmp / "A" / "records_A.jsonl", tmp / "B" / "records_B.jsonl"
    assert a.read_bytes() == b.read_bytes()                                    # byte-identical, as C0's were
    code, res = reconcile(rdir, a, b, tmp / "result.json")
    assert code == 0 and res["status"] == "closed" and res["controls_pass"]
    recs = {json.loads(l)["observation_id"]: json.loads(l) for l in a.read_text().splitlines()}
    pop = [r for r in recs.values() if r["population"] == "POP"]
    assert len(pop) == 1 and pop[0]["disposition"] == "site_absent_on_transcript"
    assert pop[0]["allele_row_genes"] == ["ENSG00000000007"]                  # the one exact-allele row lies on P7's gene
    assert sorted(r["population"] for r in recs.values()) == ["NC", "PC", "PC", "POP"]


def test_input_manifest_reconciliation_catches_a_shared_omission(census):
    tmp, _ = census
    dec = tmp / "sel" / "decisions.jsonl.gz"
    expected = RI.expected_units(dec)
    a = tmp / "A" / "records_A.jsonl"
    assert RI.compare(expected, a)["passes"]
    lines = a.read_text().splitlines(keepends=True)
    dropped = [l for l in lines if '"population":"NC"' not in l]
    (tmp / "A_drop.jsonl").write_text("".join(dropped))
    (tmp / "B_drop.jsonl").write_text("".join(dropped))                        # both implementations omit the same allele
    rdir = census[1]
    code, res = reconcile(rdir, tmp / "A_drop.jsonl", tmp / "B_drop.jsonl", tmp / "result2.json")
    assert res["reconciliation"]["primary_reconciled"]                         # A == B cannot see the omission...
    rep = RI.compare(expected, tmp / "A_drop.jsonl")
    assert not rep["passes"] and rep["missing"] == ["GRCh38:1:107:C:T"]        # ...the independent entry manifest does


def forge(dec, out, key, **change):
    lines = []
    for l in gzip.open(dec, "rt").read().splitlines():
        d = json.loads(l)
        if d["key"] == key:
            d.update(change)
        lines.append(json.dumps(d, sort_keys=True, separators=(",", ":")) + "\n")
    out.write_text("".join(lines))
    return out


def test_a_supported_no_source_row_outside_N_is_refused_not_dropped(census):
    tmp, _ = census
    dec = tmp / "sel" / "decisions.jsonl.gz"
    nc = [json.loads(l) for l in gzip.open(dec, "rt").read().splitlines() if json.loads(l)["state"] == "no_source_row"
          and not json.loads(l)["in_N"]][0]
    # flow-consistent (S without G because the reference mismatches) yet impossible under the pinned precedence
    bad = forge(dec, tmp / "forged.jsonl", nc["key"], rows_at_allele=1, support=True, reference="mismatch")
    with pytest.raises(CA.Refused, match="supported no_source_row allele outside N"):
        CA.units_from_decisions(str(bad), sha(bad))
    with pytest.raises(SystemExit, match="supported no_source_row allele outside N"):
        RI.expected_units(bad)


@pytest.mark.parametrize("change", [{"in_N": False}, {"in_G": False}, {"support": False}, {"reference": "mismatch"}])
def test_the_entry_manifest_recomputes_the_flow_flags(census, change):
    tmp, _ = census
    dec = tmp / "sel" / "decisions.jsonl.gz"
    pop = [json.loads(l) for l in gzip.open(dec, "rt").read().splitlines() if json.loads(l)["in_N"]][0]
    bad = forge(dec, tmp / "forged.jsonl", pop["key"], **change)
    with pytest.raises(SystemExit, match="flow flags disagree"):
        RI.expected_units(bad)


def test_a_refused_census_publishes_nothing(census):
    tmp, _ = census
    cfg = json.loads((tmp / "census.json").read_text())
    cfg["pins"]["decisions"] = "0" * 64
    with pytest.raises(CA.Refused, match="decisions.jsonl.gz is not the pinned"):
        CA.run(cfg, str(tmp / "A2"))
    assert not (tmp / "A2").exists() and not (tmp / "A2.partial").exists()
    (tmp / "census2.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="REFUSED: input decisions"):
        CB.main(str(tmp / "census2.json"), str(tmp / "B2"))
    assert not (tmp / "B2").exists() and not (tmp / "B2.partial").exists()


def test_b_refuses_a_path_its_pipeline_cannot_quote(census):
    tmp, _ = census
    with pytest.raises(SystemExit, match="a path contains a single quote"):
        CB.main(str(tmp / "census.json"), str(tmp / "B'quoted"))
    assert not (tmp / "B'quoted").exists() and not (tmp / "B'quoted.partial").exists()


def test_sharded_reconciliation_equals_the_pinned_program_on_the_whole_record_sets(census):
    import t1_reconcile_sharded as RS
    tmp, rdir = census
    a, b = tmp / "A" / "records_A.jsonl", tmp / "B" / "records_B.jsonl"
    code, whole = reconcile(rdir, a, b, tmp / "whole.json")
    assert RS.main(str(RECONCILE_D1), str(MULTISET), str(a), str(b), str(tmp / "sharded"), 4) == 0
    sh = json.loads((tmp / "sharded" / "reconcile_result.json").read_text())
    W = whole["reconciliation"]
    for k in ("records_A", "records_B", "records_reconciled", "records_differing", "sql_anti_joins", "set_differences",
              "screen_A", "screen_B", "screen_equal", "primary_reconciled"):
        assert sh["reconciliation"][k] == W[k], k
    assert sh["controls"] == whole["controls"] and sh["controls_pass"] == whole["controls_pass"]
    assert sh["population"]["by_disposition"] == whole["population"]["by_disposition"]
    assert sh["status"] == whole["status"] == "closed" and sh["inputs"] == whole["inputs"]
    assert len(sh["runs"]) == RS.SHARDS and not list((tmp / "sharded").glob("shard_*_A.jsonl"))


def test_sharded_reconciliation_detects_a_single_differing_record(census):
    import t1_reconcile_sharded as RS
    tmp, _ = census
    a, b = tmp / "A" / "records_A.jsonl", tmp / "B" / "records_B.jsonl"
    lines = b.read_text().splitlines(keepends=True)
    i = next(n for n, l in enumerate(lines) if '"population":"PC"' in l)
    r = json.loads(lines[i]); r["rows_at_allele"] = r["rows_at_allele"] + 1
    lines[i] = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    (tmp / "B_bad.jsonl").write_text("".join(lines))
    assert RS.main(str(RECONCILE_D1), str(MULTISET), str(a), str(tmp / "B_bad.jsonl"), str(tmp / "sh2"), 16) == 1
    sh = json.loads((tmp / "sh2" / "reconcile_result.json").read_text())
    assert sh["status"] == "not_closed" and sh["reconciliation"]["records_differing"] == 1
    assert sh["reconciliation"]["sql_anti_joins"]["full_A_not_B"] == 1 and not sh["controls_pass"]


def test_both_implementations_order_records_by_key_text_not_by_allele_ordinal(census):
    tmp, _ = census
    dec = tmp / "sel" / "decisions.jsonl.gz"
    lines = gzip.open(dec, "rt").read().splitlines(keepends=True)
    extra = {"key": "GRCh38:1:9:A:C", "ordinal": 1000, "planner_state": "chosen_target",
             "target": ["ENSG00000000001.1", "ENST00000000001.1", "+"], "selection": {}, "choice_digest": "0" * 64,
             "genome_base": "A", "reference": "match", "rows_at_allele": 0, "allele_rows": [], "support": False, "in_G": False,
             "in_N": False, "state": "no_source_row", "physical_row": None, "reason": "no_source_row", "detail": {}}
    forged = tmp / "forged_decisions.jsonl.gz"
    with gzip.open(forged, "wt") as fh:
        fh.write("".join(lines) + json.dumps(extra, sort_keys=True, separators=(",", ":")) + "\n")
    cfg = json.loads((tmp / "census.json").read_text())
    cfg["paths"]["decisions"], cfg["pins"]["decisions"] = str(forged), sha(forged)
    (tmp / "census_forged.json").write_text(json.dumps(cfg))
    CA.run(cfg, str(tmp / "A3"))
    assert CB.main(str(tmp / "census_forged.json"), str(tmp / "B3")) == 0
    a, b = (tmp / "A3" / "records_A.jsonl").read_bytes(), (tmp / "B3" / "records_B.jsonl").read_bytes()
    assert a == b
    oids = [json.loads(l)["observation_id"] for l in a.decode().splitlines()]
    assert oids == sorted(oids) and "GRCh38:1:9:A:C" in oids and oids[-1] != "GRCh38:1:9:A:C"
