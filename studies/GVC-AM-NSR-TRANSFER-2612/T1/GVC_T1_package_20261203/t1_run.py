"""T1 execution driver of study GVC-AM-NSR-TRANSFER-2612. Author: Monzia Moodie.

Chains the frozen steps of PROTOCOL.md section 10 so that no output digest is ever typed by hand: every later step's pin is
read from the receipt of the step that produced it and re-measured from the bytes.

  preflight CONFIG            hash every pinned production input named in CONFIG (no December data); report and refuse on
                              any mismatch
  prepare   CONFIG ADAPTER_DIR OUT_ROOT
                              verify the adapter outputs (staged from the owner's computer) against their receipt and the
                              T1 archive pin; run the membership; write the positions file for the device genome step
  execute   CONFIG OUT_ROOT GENOME_DIR
                              the planner and pinned Stage-2 decisions, census A and B, the pinned C0-D1 reconciliation, the
                              independent entry-manifest check on BOTH record files, and the report

CONFIG holds 'paths' and 'pins' for the fixed inputs (t1_config_production.json in the package). Nothing here reads a December
row except through the frozen modules, and nothing is run unless the previous step's receipt verifies.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t1_census_a as CA  # noqa: E402
import t1_census_b as CB  # noqa: E402
import t1_membership as MB  # noqa: E402
import t1_reconcile_inputs as RI  # noqa: E402
import t1_report as RP  # noqa: E402
import t1_selected as SE  # noqa: E402

SCHEMA = "gvc.transfer.run/1"
# REHEARSAL HOOK ONLY. None in every T1 execution (the run receipt records its value): a rehearsal on historical data without
# the owner's FASTA may name a wrapper script that runs t1_selected with a substituted genome verdict.
SELECTED_WRAPPER = None
ADAPTER_OUTPUTS = ("alleles.tsv", "source_ledger.tsv", "discrepancies.tsv")
# inputs whose pin is the digest of the DECOMPRESSED bytes (read through t1_report.gz_lines)
DECOMPRESSED = ("c0_records", "stage1_plan", "stage1_ledger", "stage1_manifest", "stage2_evidence")
DIRECTORIES = ("aj_package_dir",)


class Refused(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise Refused(msg)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha_decompressed(p):
    import gzip
    h = hashlib.sha256()
    with (gzip.open(p, "rb") if p.endswith(".gz") else open(p, "rb")) as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def preflight(cfg) -> dict:
    P, Q = cfg["paths"], cfg["pins"]
    out, bad = {}, []
    for k in sorted(P):
        if k in DIRECTORIES:
            continue
        got = sha_decompressed(P[k]) if k in DECOMPRESSED else sha_file(P[k])
        out[k] = got
        if got != Q[k]:
            bad.append(k)
    mod_dir = os.path.join(P["aj_package_dir"], "gvc_stage2b_aj")          # where pinned stage2.load_modules reads them
    for name, pin in Q["aj_modules"].items():
        got = sha_file(os.path.join(mod_dir, name))
        out[f"gvc_stage2b_aj/{name}"] = got
        if got != pin:
            bad.append(f"gvc_stage2b_aj/{name}")
    if sorted(f for f in os.listdir(mod_dir) if f.endswith(".py")) != sorted(Q["aj_modules"]):
        bad.append("gvc_stage2b_aj listing")
    require(not bad, f"inputs differ from their pins: {bad}")
    return {"checked": len(out), "digests": out}


def step(root, name, script, args, steps):
    """Run one heavy step in its OWN interpreter process (isolated memory; the frozen module's command-line entry) and record
    its wall time, peak resident memory and exit status; refuse on a nonzero exit."""
    logs = os.path.join(root, "logs")
    os.makedirs(logs, exist_ok=True)
    cmd = [sys.executable, "-I", "-B", script, *args]
    t = time.time()
    with open(os.path.join(logs, f"{name}.stdout"), "xb") as out, open(os.path.join(logs, f"{name}.stderr"), "xb") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err)
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
    steps[name] = {"script": os.path.basename(script), "script_sha256": sha_file(script), "exit": p.returncode,
                   "seconds": round(time.time() - t, 1), "peak_rss_mb": usage.ru_maxrss // 1024}
    if p.returncode != 0:
        with open(os.path.join(logs, f"{name}.stderr"), "rb") as fh:
            tail = fh.read()[-600:].decode("utf-8", "replace")
        raise Refused(f"step {name} exited {p.returncode}: {tail}")


def write_config(root, name, cfg):
    path = os.path.join(root, f"{name}_config.json")
    with open(path, "x", encoding="ascii") as fh:
        fh.write(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    return path


def verify_adapter(cfg, adir) -> dict:
    with open(os.path.join(adir, "adapter_receipt.json"), encoding="ascii") as fh:
        rec = json.load(fh)
    require(rec["schema"] == "gvc.transfer.adapter/1", "adapter receipt schema")
    require(rec["archive_sha256"] == cfg["pins"]["archive"] and rec["archive_bytes"] == cfg["pins"]["archive_bytes"],
            "the adapter read an archive other than the T1 pin")
    for name in ADAPTER_OUTPUTS:
        require(sha_file(os.path.join(adir, name)) == rec["outputs"][name], f"{name} is not the receipted bytes")
    return rec


def prepare(cfg, adir, root):
    P, Q = cfg["paths"], cfg["pins"]
    require(not os.path.exists(root), "output root exists")
    rec = verify_adapter(cfg, adir)
    os.makedirs(root)
    mcfg = {"paths": {"alleles": os.path.join(adir, "alleles.tsv"), "source_ledger": os.path.join(adir, "source_ledger.tsv"),
                      **{k: P[k] for k in ("baseline", "meta_train", "meta_val", "meta_test", "structural")}},
            "pins": {"alleles": rec["outputs"]["alleles.tsv"], "source_ledger": rec["outputs"]["source_ledger.tsv"],
                     **{k: Q[k] for k in ("baseline", "meta_train", "meta_val", "meta_test", "structural")},
                     "rows": Q["split_rows"]}}
    steps = {}
    step(root, "membership", os.path.join(HERE, "t1_membership.py"),
         [write_config(root, "membership", mcfg), os.path.join(root, "membership")], steps)
    with open(os.path.join(root, "membership", "membership_receipt.json"), encoding="ascii") as fh:
        mrec = json.load(fh)
    positions = os.path.join(root, "positions_t1.tsv")
    pos_sha = SE.write_positions(SE.iter_alleles(os.path.join(adir, "alleles.tsv")), positions)
    with open(positions, encoding="ascii") as fh:
        fh.readline()
        contigs = sorted({ln.split("\t", 1)[0] for ln in fh}, key=SE.NUCLEAR.index)
    receipt = {"schema": SCHEMA, "author": "Monzia Moodie", "step": "prepare", "adapter_dir": os.path.abspath(adir),
               "adapter_receipt_sha256": sha_file(os.path.join(adir, "adapter_receipt.json")), "adapter_outputs": rec["outputs"],
               "membership_receipt_sha256": sha_file(os.path.join(root, "membership", "membership_receipt.json")),
               "membership_outputs": mrec["outputs"], "strata": mrec["strata"], "positions_sha256": pos_sha,
               "contigs": contigs, "steps": steps}
    with open(os.path.join(root, "prepare_receipt.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return receipt


def execute(cfg, root, gdir):
    P, Q = cfg["paths"], cfg["pins"]
    with open(os.path.join(root, "prepare_receipt.json"), encoding="ascii") as fh:
        prep = json.load(fh)
    adir = prep["adapter_dir"]
    require(sha_file(os.path.join(adir, "adapter_receipt.json")) == prep["adapter_receipt_sha256"], "adapter receipt changed")
    rec = verify_adapter(cfg, adir)
    positions = os.path.join(root, "positions_t1.tsv")
    require(sha_file(positions) == prep["positions_sha256"], "positions file changed")
    membership = os.path.join(root, "membership", "membership.tsv")
    require(sha_file(membership) == prep["membership_outputs"]["membership.tsv"], "membership changed")
    s2keys = ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations", "canonical_segments",
              "canonical_witness_json", "canonical_witness_rows", "aj_package_dir", "adjudication")
    scfg = {"paths": {"alleles": os.path.join(adir, "alleles.tsv"), "positions": positions,
                      "revision4_zip": P["revision4_zip"], "gencode_v50_gtf": P["gencode_v50_gtf"], "genome_bases_dir": gdir,
                      "genome_instants": os.path.join(gdir, "instants.json"), "stage2_py": P["stage2_py"],
                      **{k: P[k] for k in s2keys}},
            "pins": {"alleles": rec["outputs"]["alleles.tsv"], "positions": prep["positions_sha256"],
                     **{k: Q[k] for k in ("revision4_zip", "planner", "gencode_v50_gtf", "stage2_py", "genome_bases_script",
                                          "fasta", "fai", "am_data_rows", "aj_modules")},
                     **{k: Q[k] for k in s2keys if k != "aj_package_dir"}}}
    steps = {}
    sel_script = SELECTED_WRAPPER or os.path.join(HERE, "t1_selected.py")
    step(root, "selected", sel_script, [write_config(root, "selected", scfg), os.path.join(root, "selected")], steps)
    with open(os.path.join(root, "selected", "selected_receipt.json"), encoding="ascii") as fh:
        srec = json.load(fh)
    decisions = os.path.join(root, "selected", "decisions.jsonl.gz")
    require(sha_file(decisions) == srec["outputs"]["decisions.jsonl.gz"], "decisions changed")
    ckeys = ("crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations", "canonical_segments", "canonical_witness_json",
             "canonical_witness_rows", "alphamissense", "aj_package_dir", "adjudication")
    ccfg = {"paths": {**{k: P[k] for k in ckeys}, "stage2_py": P["stage2_py"], "decisions": decisions,
                      "census_stream_py": P["census_stream_py"], "census_sql_py": P["census_sql_py"]},
            "pins": {**{k: Q[k] for k in ckeys if k != "aj_package_dir"}, "aj_modules": Q["aj_modules"],
                     "am_data_rows": Q["am_data_rows"], "fasta": Q["fasta"], "stage2_py": Q["stage2_py"],
                     "decisions": srec["outputs"]["decisions.jsonl.gz"], "census_stream_py": Q["census_stream_py"],
                     "census_sql_py": Q["census_sql_py"]}}
    cpath = write_config(root, "census", ccfg)
    step(root, "census_A", os.path.join(HERE, "t1_census_a.py"), [cpath, os.path.join(root, "census_A")], steps)
    step(root, "census_B", os.path.join(HERE, "t1_census_b.py"), [cpath, os.path.join(root, "census_B")], steps)
    a, b = os.path.join(root, "census_A", "records_A.jsonl"), os.path.join(root, "census_B", "records_B.jsonl")
    rdir = os.path.join(root, "reconcile")
    for key, name in (("reconcile_py", "reconcile.py"), ("record_multiset_py", "record_multiset.py")):
        require(sha_file(P[key]) == Q[key], f"{name} is not the pinned C0-D1 program")
    try:                                        # the pinned C0-D1 program, unchanged, over 16 key shards (memory)
        step(root, "reconcile", os.path.join(HERE, "t1_reconcile_sharded.py"),
             [P["reconcile_py"], P["record_multiset_py"], a, b, rdir], steps)
    except Refused:
        pass                                  # a reconciliation that does not close exits nonzero; its result is reported
    result = os.path.join(rdir, "reconcile_result.json")
    with open(result, encoding="ascii") as fh:
        res = json.load(fh)
    expected = RI.expected_units(decisions)
    entry = {"A": RI.compare(expected, a), "B": RI.compare(expected, b)}
    for side in entry.values():
        for k in ("missing", "unexpected", "relabelled"):
            side[k] = side[k][:50]
    with open(os.path.join(root, "entry_manifest_check.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(entry, indent=1, sort_keys=True) + "\n")
    require(entry["A"]["passes"] and entry["B"]["passes"], "the entry manifest disagrees with an implementation")
    rcfg = {"paths": {"membership": membership, "decisions": decisions, "records": a, "reconcile_result": result,
                      **{k: P[k] for k in ("crosswalk", "c0_records", "stage1_plan", "stage1_ledger", "stage1_manifest",
                                           "stage2_evidence")}},
            "pins": {"membership": prep["membership_outputs"]["membership.tsv"], "decisions": srec["outputs"]["decisions.jsonl.gz"],
                     "records": sha_file(a), "reconcile_result": sha_file(result),
                     **{k: Q[k] for k in ("crosswalk", "c0_records", "stage1_plan", "stage1_ledger", "stage1_manifest",
                                          "stage2_evidence", "stage1_observations", "stage1_plan_lines")}}}
    step(root, "report", os.path.join(HERE, "t1_report.py"), [write_config(root, "report", rcfg),
                                                               os.path.join(root, "report.json")], steps)
    with open(os.path.join(root, "report.json"), encoding="ascii") as fh:
        doc = json.load(fh)
    receipt = {"schema": SCHEMA, "author": "Monzia Moodie", "step": "execute", "steps": steps,
               "selected_wrapper": SELECTED_WRAPPER,
               "reconciliation_status": res["status"], "findings_issued": doc["findings_issued"],
               "outputs": {x: sha_file(os.path.join(root, x)) for x in (
                   "selected/decisions.jsonl.gz", "census_A/records_A.jsonl", "census_B/records_B.jsonl",
                   "reconcile/reconcile_result.json", "entry_manifest_check.json", "report.json")},
               "flow_all": doc["flow"]["all"]["parent_comparable"], "python": sys.version.split()[0]}
    with open(os.path.join(root, "run_receipt.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return receipt


def main(argv):
    if len(argv) < 3 or argv[1] not in ("preflight", "prepare", "execute"):
        raise SystemExit(__doc__)
    with open(argv[2], encoding="ascii") as fh:
        cfg = json.load(fh)
    try:
        if argv[1] == "preflight" and len(argv) == 3:
            res = preflight(cfg)
        elif argv[1] == "prepare" and len(argv) == 5:
            res = prepare(cfg, argv[3], argv[4])
        elif argv[1] == "execute" and len(argv) == 5:
            res = execute(cfg, argv[3], argv[4])
        else:
            raise SystemExit(__doc__)
    except (Refused, CA.Refused, MB.Refused, SE.Refused, RP.Refused) as exc:
        raise SystemExit(f"REFUSED: {exc}")
    print(json.dumps(res, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
