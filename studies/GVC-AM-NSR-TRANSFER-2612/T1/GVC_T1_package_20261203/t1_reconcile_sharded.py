"""The pinned C0-D1 reconciliation (reconcile.py 5465c48e..., unchanged bytes) run over key-partitioned shards of the two T1 record
files, and the shard results combined. Author: Monzia Moodie.

Why: reconcile.py holds both record sets as parsed records, raw lines and an in-memory SQLite copy with two indexes. That is
feasible for C0's 918,414 records; the December census has about 3.3 million records per implementation (1.7 GB of JSON each,
measured in the rehearsal), several times the workspace's memory. The program itself is not changed: it runs once per shard.

Shard rule (frozen): shard(record) = int(SHA-256(observation_id as ASCII)[:16 hex], 16) mod K, K = 16; both files are split by the
same rule, each shard in input order. Why the combination is exact: every compared quantity of reconcile.py is a property of one
record or of one record key, and a record line contains its key, so equal lines and equal keys always fall in the same shard.
Hence, summed over shards: records, the four anti-join counts, the two set differences, records reconciled and differing, every
control count and the POP disposition counts; the additive multiset screens add modulo 2^256 (record_multiset.py); primary
reconciliation, controls_pass and screen equality hold globally exactly when they hold in every shard; and the combined status is
'closed' exactly when every shard is closed (each shard's status already requires zero exact_row_present among its POP).
reconcile.py's cross-record summaries (units of analysis by gene, transcript, locus) are NOT combined -- the T1 report computes
its own from the full ledgers -- and each shard's complete result is kept beside the combination.
Shards are written a group at a time (default 4 of 16 per pass) so at most a quarter of the records is duplicated on disk.
Usage: python3 -I t1_reconcile_sharded.py RECONCILE_PY RECORD_MULTISET_PY RECORDS_A RECORDS_B OUT_DIR [SHARDS_PER_PASS]
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys

SHARDS = 16
SCHEMA = "gvc.transfer.reconcile-sharded/1"
SUM_FIELDS = ("records_A", "records_B", "records_reconciled", "records_differing")


def shard_of(line: bytes) -> int:
    oid = json.loads(line)["observation_id"]
    return int(hashlib.sha256(oid.encode("ascii")).hexdigest()[:16], 16) % SHARDS


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def combine(results: list[dict]) -> dict:
    rec = {k: sum(r["reconciliation"][k] for r in results) for k in SUM_FIELDS}
    anti = {k: sum(r["reconciliation"]["sql_anti_joins"][k] for r in results) for k in results[0]["reconciliation"]["sql_anti_joins"]}
    setd = {k: sum(r["reconciliation"]["set_differences"][k] for r in results) for k in results[0]["reconciliation"]["set_differences"]}
    screens = {}
    for side in ("screen_A", "screen_B"):
        n = sum(r["reconciliation"][side][0] for r in results)
        d = sum(int(r["reconciliation"][side][1], 16) for r in results) % (1 << 256)
        screens[side] = [n, f"{d:064x}"]
    controls = {k: sum(r["controls"][k] for r in results) for k in results[0]["controls"]}
    by_disp = {k: sum(r["population"]["by_disposition"][k] for r in results) for k in results[0]["population"]["by_disposition"]}
    return {"reconciliation": {**rec, "sql_anti_joins": anti, "set_differences": setd, **screens,
                               "screen_equal": screens["screen_A"] == screens["screen_B"],
                               "primary_reconciled": all(r["reconciliation"]["primary_reconciled"] for r in results),
                               "differences": [d for r in results for d in r["reconciliation"]["differences"]][:200]},
            "controls": controls, "controls_pass": all(r["controls_pass"] for r in results),
            "population": {"entrants": sum(r["population"]["entrants"] for r in results),
                           "reconciled": sum(r["population"]["reconciled"] for r in results), "by_disposition": by_disp},
            "status": "closed" if all(r["status"] == "closed" for r in results) else "not_closed"}


def main(reconcile_py, multiset_py, records_a, records_b, out_dir, per_pass=4):
    per_pass = int(per_pass)
    if SHARDS % per_pass:
        raise SystemExit("REFUSED: shards per pass must divide 16")
    os.makedirs(out_dir)
    prog = os.path.join(out_dir, "program")
    os.makedirs(prog)
    shutil.copyfile(reconcile_py, os.path.join(prog, "reconcile.py"))
    shutil.copyfile(multiset_py, os.path.join(prog, "record_multiset.py"))
    results, runs = [], []
    for first in range(0, SHARDS, per_pass):
        group = range(first, first + per_pass)
        paths = {(side, s): os.path.join(out_dir, f"shard_{s:02d}_{side}.jsonl") for side in "AB" for s in group}
        handles = {k: open(v, "xb") for k, v in paths.items()}
        try:
            for side, src in (("A", records_a), ("B", records_b)):
                with open(src, "rb") as fh:
                    for line in fh:
                        s = shard_of(line)
                        if s in group:
                            handles[(side, s)].write(line)
        finally:
            for h in handles.values():
                h.close()
        for s in group:
            res_path = os.path.join(out_dir, f"shard_{s:02d}_result.json")
            r = subprocess.run([sys.executable, "-I", "-B", os.path.join(prog, "reconcile.py"), paths[("A", s)], paths[("B", s)],
                                res_path], capture_output=True, text=True)
            if not os.path.exists(res_path):
                raise SystemExit(f"REFUSED: shard {s}: reconcile.py wrote no result (exit {r.returncode}): {r.stderr[-400:]}")
            with open(res_path, encoding="ascii") as fh:
                results.append(json.load(fh))
            runs.append({"shard": s, "exit": r.returncode, "result_sha256": sha_file(res_path),
                         "records_A_sha256": sha_file(paths[("A", s)]), "records_B_sha256": sha_file(paths[("B", s)])})
            os.remove(paths[("A", s)])
            os.remove(paths[("B", s)])
    doc = {"schema": SCHEMA, "author": "Monzia Moodie", "shards": SHARDS,
           "shard_rule": "int(sha256(observation_id)[:16], 16) mod 16",
           "program": {"reconcile.py": sha_file(reconcile_py), "record_multiset.py": sha_file(multiset_py)},
           "inputs": {"records_A_sha256": sha_file(records_a), "records_B_sha256": sha_file(records_b)},
           "runs": runs, **combine(results)}
    with open(os.path.join(out_dir, "reconcile_result.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": doc["status"], "controls_pass": doc["controls_pass"],
                      "primary_reconciled": doc["reconciliation"]["primary_reconciled"]}))
    return 0 if doc["status"] == "closed" else 1


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
