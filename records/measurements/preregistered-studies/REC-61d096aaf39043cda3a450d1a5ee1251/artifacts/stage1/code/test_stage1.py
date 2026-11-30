"""Test of stage1.py on synthetic split files (same five columns plus a score column it must never read), the real GENCODE v50
annotation and the real revision-4 archive. F0's fixed counts are replaced only inside this test. Author: Monzia Moodie."""
import hashlib, json, sys, tempfile, importlib.util, pathlib, copy
import pyarrow as pa, pyarrow.parquet as pq
HERE = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("stage1", HERE / "stage1.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
GTF = "/mnt/user-data/uploads/external/gencode/gencode.v50.annotation.gtf.gz"; ZIP = "/tmp/claude-0/s1x/an/deliver/GVC_shadow_comparison_v4.zip"
F0 = json.loads(pathlib.Path("/tmp/claude-0/s1x/an/f0/F0_GVC-SHADOW-RUN15-0606.json").read_bytes())
rows = {
 "train": [("t0", "1", 84565861, "A", "C"),        # ambiguous (two Select CDS)
           ("t1", "chr1", 84565861, "a", "c"),     # same locus, other spelling and case: another planner row, same normalized allele
           ("t2", "MT", 8527, "A", "G"),           # literal MT -> no_mane_cds_on_contig
           ("t3", "1", 1, "A", "C"),               # no Select CDS at 1:1
           ("t4", "1", 84565861, "AT", "A"),       # indel -> outside_snv
           ("t5", None, 5, "A", "C"),              # null chrom -> exclusion
           ("t6", "1", 7, "A\t", "C")],            # TAB inside ref -> exclusion
 "val":   [("v0", "1", 84565861, "A", "C"),        # same five fields as t0 -> joins the same planner row (multiplicity 2)
           ("v1", "chrUn_KI270302v1", 10, "A", "C"),  # unresolved contig
           ("v2", "MT", 100, "C", "T")],
 "test":  [("x0", "chrM", 100, "C", "T"),          # chrM spelling: not literal MT, resolves to MT
           ("x1", "Y", 2786855, "G", "A")],
}
def build(d, rows, f0, splits_override=None):
    d = pathlib.Path(d); f0 = copy.deepcopy(f0)
    for s, rs in rows.items():
        t = pa.table({"variant_id": [r[0] for r in rs], "chrom": [r[1] for r in rs], "pos": pa.array([r[2] for r in rs], pa.int64()),
                      "ref": [r[3] for r in rs], "alt": [r[4] for r in rs], "alphamissense_score": [0.99] * len(rs)})
        pq.write_table(t, d / f"meta_{s}.parquet")
        b = (d / f"meta_{s}.parquet").read_bytes()
        f0["inputs"]["run15_june6_metadata"][f"meta_{s}.parquet"] = {"rows": len(rs), "sha256": hashlib.sha256(b).hexdigest()}
    fb = json.dumps(f0).encode(); (d / "F0.json").write_bytes(fb)
    st.F0_SHA256 = hashlib.sha256(fb).hexdigest()
    st.EXPECTED_ROWS = {s: len(rs) for s, rs in rows.items()}
    st.EXPECTED_LITERAL_MT = {s: sum(1 for r in rs if r[1] == "MT") for s, rs in rows.items()}
    return d
ok = 0; bad = 0
def check(cond, name):
    global ok, bad
    print(("PASS " if cond else "FAIL ") + name); ok += bool(cond); bad += (not cond)
real_len_check = st.main
with tempfile.TemporaryDirectory() as td:
    d = build(td, rows, F0)
    import builtins
    src = (HERE / "stage1.py").read_text()
    # F0 length is fixed at 8,753 bytes in stage1.py; the synthetic F0 has another length, so the length test is lifted here only.
    st_main_src = src.replace("or len(f0_bytes) != 8753", "")
    assert st_main_src != src
    ns = {"__name__": "stage1_test", "__file__": str(HERE / "stage1.py")}; exec(compile(st_main_src, "stage1.py", "exec"), ns)
    ns["F0_SHA256"] = st.F0_SHA256; ns["EXPECTED_ROWS"] = st.EXPECTED_ROWS; ns["EXPECTED_LITERAL_MT"] = st.EXPECTED_LITERAL_MT
    out = d / "out"
    ns["main"](str(d / "F0.json"), str(d), GTF, ZIP, str(out))
    led = [json.loads(l) for l in (out / "choice_ledger.jsonl").read_text().splitlines()]
    plan = [json.loads(l) for l in (out / "choice_plan.jsonl").read_text().splitlines()]
    cen = json.loads((out / "censuses.json").read_text()); exc = json.loads((out / "exclusions.json").read_text())
    rec = json.loads((out / "stage1_receipt.json").read_text())
    by = {r["observation_id"]: r for r in led}
    check(len(led) == 12, "one ledger line per observation (12)")
    check(by["t0"]["state"] == "ambiguous_mane_cds" and by["t1"]["state"] == "ambiguous_mane_cds", "ambiguous locus in both spellings")
    check(by["t0"]["plan_line"] == by["v0"]["plan_line"] and by["t1"]["plan_line"] != by["t0"]["plan_line"], "identical five fields share one planner row; another spelling is its own row")
    check(by["t2"]["state"] == "no_mane_cds_on_contig" and by["x0"]["state"] == "no_mane_cds_on_contig", "MT and chrM -> no_mane_cds_on_contig")
    check(by["t3"]["state"] == "no_mane_cds", "no Select CDS at 1:1")
    check(by["t4"]["state"] == "outside_snv", "indel -> outside_snv")
    check(by["v1"]["state"] == "contig_out_of_scope", "unresolved contig -> contig_out_of_scope")
    check(by["t5"]["state"] == "excluded" and by["t6"]["state"] == "excluded" and exc["count"] == 2, "null and TAB rows excluded")
    check(sorted(e["reasons"][0] for e in exc["exclusions"]) == ["control_character_in_ref", "null_chrom"], "exclusion reasons")
    check(len(plan) == 9 and rec["counts"]["planner_rows"] == 9, "nine distinct planner rows")
    check(cen["observations_per_planner_row"] == {"1": 8, "2": 1}, "join multiplicity census")
    check(cen["literal_MT_by_split"] == {"train": 1, "val": 1, "test": 0}, "literal MT counted by spelling only")
    check(cen["other_spellings_by_split"]["val"] == {"chrUn_KI270302v1": 1} and cen["other_spellings_by_split"]["test"] == {"chrM": 1}, "other spellings listed")
    check(cen["nuclear_denominator"]["holds"] is False, "nuclear denominator does not hold when another spelling exists")
    check(cen["atlas"]["distinct_candidate_sets"] == 1 and cen["atlas"]["sets"][0]["observations_total"] == 3 and cen["atlas"]["sets"][0]["distinct_alleles"] == 1, "atlas: one set, three observations, one normalized allele")
    check(rec["reads"]["columns"] == ["variant_id", "chrom", "pos", "ref", "alt"], "only the five columns are read")
    check(rec["result"] == "PASSED", "receipt PASSED")
    # Refusals
    for label, mutate, expect in [
        ("a changed split file", lambda dd: (dd / "meta_val.parquet").write_bytes((dd / "meta_val.parquet").read_bytes() + b"x"), "not the pinned file"),
    ]:
        with tempfile.TemporaryDirectory() as t2:
            dd = build(t2, rows, F0); mutate(dd)
            ns["F0_SHA256"] = st.F0_SHA256
            try:
                ns["main"](str(dd / "F0.json"), str(dd), GTF, ZIP, str(dd / "out")); got = "no stop"
            except SystemExit as e:
                got = str(e)
            check(expect in got, f"refuses {label}")
    with tempfile.TemporaryDirectory() as t3:
        r2 = copy.deepcopy(rows); r2["train"] = r2["train"] + [("t7", "1", 0, "A", "C")]
        dd = build(t3, r2, F0); ns["F0_SHA256"] = st.F0_SHA256; ns["EXPECTED_ROWS"] = st.EXPECTED_ROWS; ns["EXPECTED_LITERAL_MT"] = st.EXPECTED_LITERAL_MT
        try:
            ns["main"](str(dd / "F0.json"), str(dd), GTF, ZIP, str(dd / "out")); got = "no stop"
        except SystemExit as e:
            got = str(e)
        check("nonpositive position" in got, "stops on a nonpositive position")
    with tempfile.TemporaryDirectory() as t4:
        dd = build(t4, rows, F0); ns["F0_SHA256"] = st.F0_SHA256; ns["EXPECTED_ROWS"] = st.EXPECTED_ROWS
        ns["EXPECTED_LITERAL_MT"] = {"train": 1, "val": 0, "test": 0}
        try:
            ns["main"](str(dd / "F0.json"), str(dd), GTF, ZIP, str(dd / "out")); got = "no stop"
        except SystemExit as e:
            got = str(e)
        check("literal-MT exposure" in got, "stops when literal-MT exposure differs from the control")
    try:
        ns["EXPECTED_LITERAL_MT"] = st.EXPECTED_LITERAL_MT; ns["main"](str(d / "F0.json"), str(d), GTF, ZIP, str(out)); got = "no stop"
    except FileExistsError:
        got = "exists"
    check(got == "exists", "never writes into an existing output folder")
print(f"RESULT: {ok} passed, {bad} failed"); sys.exit(bad != 0)
