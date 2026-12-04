"""Independent manifest-to-output reconciliation for the T1 census (9262298a acceptance row 1; 403b48c9 row 8).
Author: Monzia Moodie.

Two implementations agreeing on their shared input cannot establish that the input reached them completely. This program
derives the expected census units directly from the sealed decisions ledger, with its own reading and its own population
rule, and compares each implementation's key universe and population labels with it.
Usage: python3 -I t1_reconcile_inputs.py DECISIONS_JSONL RECORDS_JSONL
"""
from __future__ import annotations

import gzip
import json
import sys


def expected_units(decisions_path) -> dict:
    exp = {}
    opener = gzip.open(decisions_path, "rt", encoding="ascii") if str(decisions_path).endswith(".gz") else \
        open(decisions_path, encoding="ascii")
    with opener as fh:
        for line in fh:
            d = json.loads(line)
            # the flow flags are recomputed from the ledger's own fields (9262298a: S >= G >= N), never trusted
            g = (d["support"] == (d["rows_at_allele"] > 0) and d["support"] and d["planner_state"] == "chosen_target"
                 and d["reference"] == "match")
            if d["support"] != (d["rows_at_allele"] > 0) or d["in_G"] != g or d["in_N"] != (g and d["state"] == "no_source_row"):
                raise SystemExit(f"REFUSED: {d['key']} flow flags disagree with the ledger's own fields")
            if d["in_N"]:
                pop = "POP"
            elif d["state"] == "bound":
                pop = "PC"
            elif d["state"] == "no_source_row":
                if d["rows_at_allele"]:
                    raise SystemExit(f"REFUSED: {d['key']} is a supported no_source_row allele outside N")
                pop = "NC"
            else:
                continue
            if d["key"] in exp:
                raise SystemExit(f"REFUSED: {d['key']} twice in the decisions ledger")
            exp[d["key"]] = pop
    return exp


def compare(expected: dict, records_path) -> dict:
    got = {}
    with open(records_path, encoding="ascii") as fh:
        for line in fh:
            r = json.loads(line)
            if r["observation_id"] in got:
                raise SystemExit(f"REFUSED: {r['observation_id']} twice in {records_path}")
            got[r["observation_id"]] = r["population"]
    missing = sorted(set(expected) - set(got))
    unexpected = sorted(set(got) - set(expected))
    relabelled = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
    return {"expected": len(expected), "emitted": len(got), "missing": missing, "unexpected": unexpected,
            "relabelled": relabelled, "passes": not (missing or unexpected or relabelled)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rep = compare(expected_units(sys.argv[1]), sys.argv[2])
    print(json.dumps(rep, indent=1, sort_keys=True))
    sys.exit(0 if rep["passes"] else 1)
