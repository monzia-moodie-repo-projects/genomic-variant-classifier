"""The T1 execution driver end to end on the synthetic world: the adapter on a synthetic archive -> prepare (membership,
positions) -> the device genome driver -> execute (planner and pinned Stage-2 decisions, census A and B in their own
processes, the pinned C0-D1 reconciliation, the entry-manifest check on both record files, the report). Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import t1_adapter as A  # noqa: E402
import t1_run as RUN  # noqa: E402
from test_t1_adapter import row, write_archive  # noqa: E402
from test_t1_census import CENSUS_SQL, CENSUS_STREAM, MULTISET, RECONCILE_D1  # noqa: E402
from test_t1_selected import DRIVER, GENOME, STAGE2, pytestmark, world  # noqa: E402,F401


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gz(src, dst):
    data = Path(src).read_bytes()
    with gzip.GzipFile(dst, "wb", mtime=0) as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def table(path, cols, rows):
    pq.write_table(pa.table({c: [r[i] for r in rows] for i, c in enumerate(cols)}), path)


def build(tmp_path):
    sel_cfg, w, keys = world(tmp_path)
    # the synthetic December archive names exactly the world's alleles (GRCh38 and GRCh37 rows; VCF triple = legacy)
    rows = []
    for i, (c, p, r, a) in enumerate(keys):
        rows.append(row(str(2 * i), str(100 + i), chrom=c, start=str(p), ref=r, alt=a))
        rows.append(row(str(2 * i + 1), str(100 + i), asm="GRCh37", chrom=c, start=str(p), ref=r, alt=a))
    arc = tmp_path / "variant_summary_synthetic.txt.gz"
    s, n = write_archive(arc, rows)
    A.run(str(arc), s, n, str(tmp_path / "adapter"))
    # historical universes: Run 15's observed alleles of the world form S and B (so they replay); one baseline-only allele
    man = [json.loads(l) for l in (w / "observation_manifest.jsonl").read_text().splitlines()]
    s_rows = [(m["observation_id"], m["chrom"], m["pos"], m["ref"], m["alt"]) for m in man]
    table(tmp_path / "b.parquet", ["chrom", "pos", "ref", "alt"], [x[1:] for x in s_rows] + [("1", 254, "T", "C")])
    split_rows = {"train": s_rows, "val": [], "test": []}
    for k, v in split_rows.items():
        table(tmp_path / f"meta_{k}.parquet", ["variant_id", "chrom", "pos", "ref", "alt"],
              v or [("none", "MT", 1, "A", "C")])
    table(tmp_path / "q.parquet", ["chrom", "pos", "ref", "source_id"], [("1", 105, None, 101)])
    # Run 15 history: the published Stage-2 run over the same world
    import importlib.util
    spec = importlib.util.spec_from_file_location("s2_hist_run", STAGE2)
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    out, _, _ = s2.run(json.loads((w / "config.json").read_text()), str(tmp_path / "s2"))
    (tmp_path / "evidence.jsonl").write_bytes(gzip.open(Path(out) / "evidence.jsonl.gz").read())
    c0 = [{"population": "POP", "target_transcript": "ENST00000000001.1", "disposition": "site_absent_on_transcript"}]
    (tmp_path / "c0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in c0))
    P, Q = sel_cfg["paths"], sel_cfg["pins"]
    keys2 = ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations", "canonical_segments",
             "canonical_witness_json", "canonical_witness_rows", "aj_package_dir", "adjudication")
    cfg = {"paths": {**{k: P[k] for k in keys2}, "revision4_zip": P["revision4_zip"], "gencode_v50_gtf": P["gencode_v50_gtf"],
                     "stage2_py": STAGE2, "census_stream_py": str(CENSUS_STREAM), "census_sql_py": str(CENSUS_SQL),
                     "reconcile_py": str(RECONCILE_D1), "record_multiset_py": str(MULTISET),
                     "baseline": str(tmp_path / "b.parquet"), "structural": str(tmp_path / "q.parquet"),
                     **{f"meta_{k}": str(tmp_path / f"meta_{k}.parquet") for k in split_rows},
                     "c0_records": str(tmp_path / "c0.jsonl"), "stage2_evidence": str(tmp_path / "evidence.jsonl"),
                     "stage1_plan": str(w / "choice_plan.jsonl"), "stage1_ledger": str(w / "choice_ledger.jsonl"),
                     "stage1_manifest": str(w / "observation_manifest.jsonl")},
           "pins": {**{k: Q[k] for k in keys2 if k != "aj_package_dir"}, "aj_modules": Q["aj_modules"],
                    "am_data_rows": Q["am_data_rows"], "revision4_zip": Q["revision4_zip"], "planner": Q["planner"],
                    "gencode_v50_gtf": Q["gencode_v50_gtf"], "stage2_py": sha(STAGE2), "genome_bases_script": sha(GENOME),
                    "fasta": Q["fasta"], "fai": Q["fai"], "census_stream_py": sha(CENSUS_STREAM),
                    "census_sql_py": sha(CENSUS_SQL), "reconcile_py": sha(RECONCILE_D1), "record_multiset_py": sha(MULTISET),
                    "baseline": sha(tmp_path / "b.parquet"), "structural": sha(tmp_path / "q.parquet"),
                    **{f"meta_{k}": sha(tmp_path / f"meta_{k}.parquet") for k in split_rows},
                    "split_rows": {k: max(len(v), 1) for k, v in split_rows.items()},
                    "c0_records": sha(tmp_path / "c0.jsonl"), "stage2_evidence": sha(tmp_path / "evidence.jsonl"),
                    "stage1_plan": sha(w / "choice_plan.jsonl"), "stage1_ledger": sha(w / "choice_ledger.jsonl"),
                    "stage1_manifest": sha(w / "observation_manifest.jsonl"), "stage1_observations": len(man),
                    "stage1_plan_lines": len((w / "choice_plan.jsonl").read_text().splitlines()),
                    "archive": s, "archive_bytes": n}}
    return cfg, w, tmp_path


def test_preflight_prepare_genome_execute(tmp_path):
    cfg, w, tmp = build(tmp_path)
    assert RUN.preflight(cfg)["checked"] >= 30
    prep = RUN.prepare(cfg, str(tmp / "adapter"), str(tmp / "run"))
    assert sum(prep["strata"].values()) == len((tmp / "adapter" / "alleles.tsv").read_text().splitlines()) - 1
    assert prep["steps"]["membership"]["exit"] == 0 and prep["steps"]["membership"]["peak_rss_mb"] > 0
    fa = w / "genome.fa"
    gdir = tmp / "genome"
    subprocess.run([sys.executable, "-I", "-B", DRIVER, GENOME, sha(GENOME), str(fa), str(fa) + ".fai",
                    str(tmp / "run" / "positions_t1.tsv"), str(gdir), *prep["contigs"]], check=True, capture_output=True)
    rec = RUN.execute(cfg, str(tmp / "run"), str(gdir))
    assert rec["reconciliation_status"] == "closed" and rec["findings_issued"] and rec["selected_wrapper"] is None
    assert set(rec["steps"]) == {"selected", "census_A", "census_B", "reconcile", "report"}
    assert all(s["exit"] == 0 for s in rec["steps"].values())
    entry = json.loads((tmp / "run" / "entry_manifest_check.json").read_text())
    assert entry["A"]["passes"] and entry["B"]["passes"]
    rep = json.loads((tmp / "run" / "report.json").read_text())
    assert rep["replay"]["stage1"]["observations"] == cfg["pins"]["stage1_observations"]
    assert rep["flow"]["all"]["parent_comparable"]["N"] == rec["flow_all"]["N"] >= 1
    b = json.loads((tmp / "run" / "census_B" / "receipt_B.json").read_text())
    assert b["working_database"]["removed"] and not (tmp / "run" / "census_B" / "census_B.sqlite").exists()


def test_execute_refuses_an_adapter_output_that_changed(tmp_path):
    cfg, w, tmp = build(tmp_path)
    with open(tmp / "adapter" / "discrepancies.tsv", "a") as fh:
        fh.write("x\n")
    with pytest.raises(RUN.Refused, match="discrepancies.tsv is not the receipted bytes"):
        RUN.prepare(cfg, str(tmp / "adapter"), str(tmp / "run"))
    assert not (tmp / "run").exists()


def test_a_failing_step_stops_the_run_with_its_message(tmp_path):
    cfg, w, tmp = build(tmp_path)
    cfg["pins"]["structural"] = "0" * 64
    with pytest.raises(RUN.Refused, match="step membership exited 1: REFUSED: q.parquet is not the pinned bytes"):
        RUN.prepare(cfg, str(tmp / "adapter"), str(tmp / "run"))
