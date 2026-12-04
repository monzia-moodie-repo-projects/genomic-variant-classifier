"""Synthetic qualification of t1_selected on the published Stage-2 synthetic world (stage2 tests/fixture.py, unmodified),
with a test-only planner archive whose annotation pin is the synthetic GTF's digest. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t1_selected as T  # noqa: E402

REC = "/tmp/claude-0/s1x/bm/repo/records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/artifacts"
FIXTURE_DIR = os.path.join(REC, "stage2", "tests")
STAGE2 = os.path.join(REC, "stage2", "stage2.py")
GENOME = os.path.join(REC, "genome", "gvc_as_genome_bases.py")
DRIVER = str(Path(__file__).resolve().parents[1] / "t1_genome_driver.py")
REV4_PLANNER = "/tmp/claude-0/s1x/aq/rev4/GVC_shadow_comparison_v4/locus_plan.py"
pytestmark = pytest.mark.skipif(not all(os.path.exists(p) for p in (FIXTURE_DIR, STAGE2, GENOME, REV4_PLANNER)),
                                reason="published Stage-2 fixture or revision-4 planner not available here")

P1, P2, P5 = "ENST00000000001.1", "ENST00000000002.1", "ENST00000000005.1"
T2, T3, P9, T6 = "ENST00000000002.3", "ENST00000000003.2", "ENST00000000009.1", "ENST00000000006.4"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def world(tmp):
    sys.path.insert(0, FIXTURE_DIR)
    import fixture  # the published Stage-2 synthetic world
    cfg, obs, rows = fixture.build(str(tmp / "w"))
    w = tmp / "w"
    # synthetic GENCODE v50 MANE Select CDS records for the planner (gene = 'ENSG' + transcript[4:], as the fixture names it)
    gtf = ["##synthetic v50\n"]
    for chrom, lo, hi, strand, tx in (("chr1", 101, 109, "+", P1), ("chr2", 201, 209, "-", T2), ("chr1", 150, 158, "+", T3),
                                      ("chr1", 251, 259, "+", P5), ("chr1", 360, 368, "+", T6), ("chr1", 327, 335, "+", P9),
                                      ("chr1", 45, 55, "+", "ENST00000000004.1"),           # covers the genome N at 50
                                      ("chr1", 295, 305, "+", "ENST00000000010.1")):        # a supported REF mismatch
        a = f'gene_id "ENSG{tx[4:]}"; transcript_id "{tx}"; tag "MANE_Select";'
        gtf.append(f"{chrom}\tT\tCDS\t{lo}\t{hi}\t.\t{strand}\t0\t{a}\n")
    with gzip.open(w / "v50.gtf.gz", "wt", newline="\n") as fh:
        fh.write("".join(gtf))
    v50 = sha(w / "v50.gtf.gz")
    # one extra product row whose REF differs from the genome (chr1:300 is T): supported, chosen, reference_mismatch
    g1_text = "".join(l.strip() for l in (w / "genome.fa").read_text().split(">2 ")[0].splitlines()[1:])
    assert g1_text[299] == "T"
    assert json.loads((w / "config.json").read_text()) == cfg              # the fixture wrote exactly the config it returned
    am = w / "AlphaMissense_hg38.tsv.gz"
    body = gzip.open(am).read() + b"chr1\t300\tC\tT\thg38\tP12345\tENST00000000007.1\tA9V\t0.5\tambiguous\n"
    with gzip.GzipFile(am, "wb", mtime=0) as fh:
        fh.write(body)
    cfg["pins"]["alphamissense"] = sha(am)
    cfg["pins"]["am_data_rows"] = cfg["pins"]["am_data_rows"] + 1
    with open(w / "config.json", "w") as fh:                       # the historical Stage-2 run reads the same product
        json.dump(cfg, fh, indent=1, sort_keys=True)
    planner = Path(REV4_PLANNER).read_text().replace(
        '"83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453"', f'"{v50}"')
    with zipfile.ZipFile(w / "rev4_test.zip", "w") as z:
        z.writestr(T.PLANNER_MEMBER, planner)
    genome = {"1": None}
    fa = w / "genome.fa"
    g1 = "".join(l.strip() for l in fa.read_text().split(">2 ")[0].splitlines()[1:])
    # December alleles: bound; reference mismatch; reference missing; supported no_source_row; unsupported no_source_row;
    # ambiguous rows; residue offset; not missense; initiation codon; minus-strand bound; seal refusal; row refusal;
    # outside any MANE CDS (no_mane_cds); crosswalk DIFFERS (binding_refused); unresolved crosswalk
    keys = [("1", 104, "A", "C"), ("1", 105, "C", "G"), ("1", 50, "A", "G"), ("1", 108, "C", "G"), ("1", 107, "C", "T"),
            ("1", 106, "A", "T"), ("1", 104, "A", "G"), ("1", 109, "C", "A"), ("1", 101, "A", "G"), ("2", 205, "T", "C"),
            ("1", 254, "T", "C"), ("1", 105, "A", "C"), ("1", 20, g1[19], "A" if g1[19] != "A" else "C"),
            ("1", 300, "C", "T")]
    for name, pos, tx in (("o7", 154, T3), ("o17", 363, T6)):
        o = [x for x in obs if x[1].endswith(":" + name)][0]
        keys.append(("1", pos, o[4], o[5]))
    alleles = w / "alleles.tsv"
    with open(alleles, "w", newline="\n") as fh:
        fh.write("assembly\tcontig\tpos\tref\talt\tsource_rows\tsource_ordinals\tflags\n")
        # the adapter publishes keys in contig, position, REF, ALT order (t1_selected refuses any other order)
        for i, k in enumerate(sorted(keys, key=lambda x: (T.NUCLEAR.index(x[0]), x[1], x[2], x[3]))):
            fh.write("GRCh38\t" + "\t".join(map(str, k)) + f"\t1\t{i}\t-\n")
    positions = w / "positions_t1.tsv"
    T.write_positions(T.read_alleles(str(alleles)), str(positions))
    gd = w / "gb_t1"
    fai = str(fa) + ".fai"
    subprocess.run([sys.executable, "-I", "-B", DRIVER, GENOME, sha(GENOME), str(fa), fai, str(positions), str(gd), "1", "2"],
                   check=True, capture_output=True)
    P, Q = cfg["paths"], cfg["pins"]
    t1 = {"paths": {"alleles": str(alleles), "positions": str(positions), "revision4_zip": str(w / "rev4_test.zip"),
                    "gencode_v50_gtf": str(w / "v50.gtf.gz"), "genome_bases_dir": str(gd),
                    "genome_instants": str(gd / "instants.json"), "stage2_py": STAGE2,
                    **{k: P[k] for k in ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations",
                                         "canonical_segments", "canonical_witness_json", "canonical_witness_rows",
                                         "aj_package_dir", "adjudication")}},
          "pins": {"alleles": sha(alleles), "positions": sha(positions), "revision4_zip": sha(w / "rev4_test.zip"),
                   "planner": hashlib.sha256(planner.encode()).hexdigest(), "gencode_v50_gtf": v50,
                   "stage2_py": sha(STAGE2), "genome_bases_script": sha(GENOME), "fasta": sha(fa), "fai": sha(fai),
                   **{k: Q[k] for k in ("alphamissense", "am_data_rows", "crosswalk", "v32_gtf", "v32_pc_transcripts",
                                        "v32_translations", "canonical_segments", "canonical_witness_json",
                                        "canonical_witness_rows", "aj_modules", "adjudication")}}}
    return t1, w, keys


def test_decisions_follow_the_frozen_precedence(tmp_path):
    cfg, w, keys = world(tmp_path)
    rec = T.run(cfg, str(tmp_path / "sel"))
    dec = {d["key"]: d for d in map(json.loads, gzip.open(tmp_path / "sel" / "decisions.jsonl.gz", "rt").read().splitlines())}
    k = lambda c, p, r, a: f"GRCh38:{c}:{p}:{r}:{a}"
    assert dec[k("1", 104, "A", "C")]["state"] == "bound"
    assert dec[k("1", 105, "C", "G")]["state"] == "reference_mismatch" and dec[k("1", 105, "C", "G")]["support"] is False
    assert dec[k("1", 50, "A", "G")]["state"] == "reference_missing"
    s = dec[k("1", 108, "C", "G")]
    assert (s["state"], s["support"], s["in_G"], s["in_N"]) == ("no_source_row", True, True, True)
    u = dec[k("1", 107, "C", "T")]
    assert (u["state"], u["support"], u["in_N"]) == ("no_source_row", False, False)       # unsupported: outside S
    assert dec[k("1", 106, "A", "T")]["state"] == "ambiguous_source_rows"
    assert dec[k("1", 104, "A", "G")]["reason"] == "bind:RESIDUE_OFFSET"
    assert dec[k("1", 109, "C", "A")]["reason"] == "bind:NOT_MISSENSE"
    assert dec[k("1", 101, "A", "G")]["reason"] == "bind:INITIATION_CODON"
    assert dec[k("2", 205, "T", "C")]["state"] == "bound"
    assert dec[k("1", 254, "T", "C")]["reason"].startswith("seal:")
    assert dec[k("1", 105, "A", "C")]["reason"].startswith("row:")
    assert [d for key, d in dec.items() if ":20:" in key][0]["state"] == "no_mane_cds"
    m = dec[k("1", 300, "C", "T")]
    assert (m["state"], m["support"], m["in_G"], m["reference"]) == ("reference_mismatch", True, False, "mismatch")
    assert [d for key, d in dec.items() if ":154:" in key][0]["reason"] == "crosswalk:AM_VERSION_DIFFERS_NOT_EQUIVALENT"
    assert [d for key, d in dec.items() if ":363:" in key][0]["reason"] == "crosswalk:AM_PROVENANCE_UNRESOLVED"
    f = rec["flow"]
    assert f["all"] == len(keys) and f["all"] >= f["S"] >= f["G"] >= f["N"] and f["N"] == 1
    assert rec["score_bearing_reads"] == {"am_columns_9_10_decoded": False}


@pytest.mark.parametrize("break_it", ["same_hash_twice", "overlapping_window", "fasta_metadata", "late_first_hash"])
def test_strengthened_genome_audit_refuses(tmp_path, break_it):
    cfg, w, _ = world(tmp_path)
    inst = json.loads((w / "gb_t1" / "instants.json").read_text())
    if break_it == "same_hash_twice":
        inst["hash_after"]["receipt"] = inst["hash_before"]["receipt"]
        inst["hash_after"]["start"], inst["hash_after"]["end"] = "2999-01-01T00:00:00Z", "2999-01-01T00:00:01Z"
    elif break_it == "overlapping_window":
        inst["hash_after"]["start"] = inst["extractions"][0]["start"]
    elif break_it == "late_first_hash":
        inst["hash_before"]["end"] = inst["extractions"][0]["end"]
    else:
        r = json.loads((w / "gb_t1" / "receipt_1.json").read_text())
        r["fasta_stat_start"]["mtime_ns"] += 1
        r["fasta_stat_end"]["mtime_ns"] += 1
        (w / "gb_t1" / "receipt_1.json").write_text(json.dumps(r))
    (w / "gb_t1" / "instants.json").write_text(json.dumps(inst))
    with pytest.raises(T.Refused):
        T.run(cfg, str(tmp_path / "sel"))
    assert not (tmp_path / "sel").exists() and not (tmp_path / "sel.partial").exists()


def test_genome_driver_records_one_window_per_run_in_order(tmp_path):
    cfg, w, _ = world(tmp_path)
    inst = json.loads((w / "gb_t1" / "instants.json").read_text())
    seq = [inst["hash_before"]] + inst["extractions"] + [inst["hash_after"]]
    assert [x["receipt"] for x in seq] == ["hash_before.json", "receipt_1.json", "receipt_2.json", "hash_after.json"]
    assert all(a["end"] <= b["start"] for a, b in zip(seq, seq[1:])) and all(x["start"] <= x["end"] for x in seq)
    assert inst["reader_sha256"] == sha(GENOME) and inst["driver_sha256"] == sha(DRIVER)


@pytest.mark.parametrize("groups", [["1"], ["1", "1,2"], ["1", "2", "3"]])
def test_genome_driver_refuses_groups_that_do_not_cover_the_positions_exactly_once(tmp_path, groups):
    cfg, w, _ = world(tmp_path)
    fa = w / "genome.fa"
    r = subprocess.run([sys.executable, "-I", "-B", DRIVER, GENOME, sha(GENOME), str(fa), str(fa) + ".fai",
                        cfg["paths"]["positions"], str(tmp_path / "g2"), *groups], capture_output=True, text=True)
    assert r.returncode != 0 and "exactly once" in r.stderr and not (tmp_path / "g2").exists()


def test_iter_alleles_refuses_an_unordered_or_repeated_table(tmp_path):
    head = "assembly\tcontig\tpos\tref\talt\tsource_rows\tsource_ordinals\tflags\n"
    for body in ("GRCh38\t2\t5\tA\tC\t1\t0\t-\nGRCh38\t1\t9\tA\tC\t1\t1\t-\n",
                 "GRCh38\t1\t5\tA\tC\t1\t0\t-\nGRCh38\t1\t5\tA\tC\t1\t1\t-\n",
                 "GRCh38\tX\t5\tA\tC\t1\t0\t-\nGRCh38\t10\t5\tA\tC\t1\t1\t-\n"):
        p = tmp_path / "a.tsv"
        p.write_text(head + body)
        with pytest.raises(T.Refused, match="not strictly increasing"):
            list(T.iter_alleles(str(p)))
    p.write_text(head + "GRCh38\t1\t5\tA\tC\t1\t0\t-\nGRCh38\t1\t5\tA\tG\t1\t1\t-\nGRCh38\t9\t1\tA\tC\t1\t2\t-\n")
    assert len(list(T.iter_alleles(str(p)))) == 3
    plan = tmp_path / "plan.jsonl"
    plan.write_text('{"raw":1}\n{"raw":2}\n')
    with pytest.raises(ValueError):
        list(T.plan_stream(str(p), str(plan)))


def test_the_compressed_outputs_are_deterministic_and_record_their_decompressed_digests(tmp_path):
    cfg, w, _ = world(tmp_path)
    r1 = T.run(cfg, str(tmp_path / "s1"))
    r2 = T.run(cfg, str(tmp_path / "s2"))
    assert r1["outputs"] == r2["outputs"]                                   # byte-identical gzip (mtime 0, fixed level)
    for name in ("decisions.jsonl", "choice_plan.jsonl"):
        assert hashlib.sha256(gzip.open(tmp_path / "s1" / f"{name}.gz").read()).hexdigest() == r1["decompressed"][name]
    assert r1["decompressed"]["choice_plan.jsonl"] == r1["planner"]["plan_sha256"]
    assert not (tmp_path / "s1" / "choice_plan.jsonl").exists()
