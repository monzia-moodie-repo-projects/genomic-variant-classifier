"""Exact reconciliation of implementations A and B, the frozen controls, and the summaries derived ONLY from the reconciled
records (study GVC-AM-NSR-CENSUS-1130). Author: Monzia Moodie.

Authority: the exact comparison of every record (canonical JSON) in both directions, as SQL anti-joins and as set
differences, and of the primary key (split, ordinal0, observation_id, population, disposition). record_multiset.py is a
screen only. Summaries are computed from records on which A and B agree exactly; any other record is listed, never merged.
Usage: python3 -I reconcile.py RECORDS_A RECORDS_B RESULT_JSON
"""
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from record_multiset import multiset_digest  # noqa: E402

DISPOSITIONS = ("no_counterpart", "transcript_absent_from_product", "site_absent_on_transcript", "allele_absent_at_site",
                "exact_row_present")


def load(path):
    out, raw = {}, {}
    with open(path, encoding="ascii") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("schema") != "gvc.census.nsr-record/1":
                raise SystemExit(f"REFUSED: {path}: schema")
            canon = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            if canon != line.rstrip("\n"):
                raise SystemExit(f"REFUSED: {path}: a record is not in canonical form")
            k = (r["split"], r["observation_id"])
            if k in out:
                raise SystemExit(f"REFUSED: {path}: {k} emitted twice")
            out[k], raw[k] = r, canon
    return out, raw


def screen(recs):
    return multiset_digest({"observation_id": f"{r['split']}|{r['ordinal0']}|{r['observation_id']}",
                            "disposition": f"{r['population']}:{r['disposition']}", "reason": r["reason"]}
                           for r in recs.values())


def main(pa, pb, out):
    A, rawA = load(pa)
    B, rawB = load(pb)
    db = sqlite3.connect(":memory:")
    for name, raw, recs in (("a", rawA, A), ("b", rawB, B)):
        db.execute(f"CREATE TABLE {name} (split, ord0, oid, pop, disp, line)")
        db.executemany(f"INSERT INTO {name} VALUES (?, ?, ?, ?, ?, ?)",
                       ((k[0], recs[k]["ordinal0"], k[1], recs[k]["population"], recs[k]["disposition"], raw[k]) for k in raw))
    # Deviation C0-D1 (2026-11-30, after both record files were derived): index the canonical line so each NOT EXISTS probe is an
    # index lookup instead of a full scan (the frozen form was quadratic: about 18 hours for 918,414 records). Results unchanged.
    db.execute("CREATE INDEX a_line ON a(line)")
    db.execute("CREATE INDEX b_line ON b(line)")
    key = "split, ord0, oid, pop, disp"
    anti = {
        "full_A_not_B": db.execute("SELECT COUNT(*) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.line = a.line)").fetchone()[0],
        "full_B_not_A": db.execute("SELECT COUNT(*) FROM b WHERE NOT EXISTS (SELECT 1 FROM a WHERE a.line = b.line)").fetchone()[0],
        "primary_A_not_B": db.execute(f"SELECT COUNT(*) FROM (SELECT {key} FROM a EXCEPT SELECT {key} FROM b)").fetchone()[0],
        "primary_B_not_A": db.execute(f"SELECT COUNT(*) FROM (SELECT {key} FROM b EXCEPT SELECT {key} FROM a)").fetchone()[0],
    }
    setdiff = {"full_A_not_B": len(set(rawA.values()) - set(rawB.values())),
               "full_B_not_A": len(set(rawB.values()) - set(rawA.values()))}
    if setdiff != {k: anti[k] for k in setdiff}:
        raise SystemExit(f"REFUSED: the SQL anti-joins and the set differences disagree: {anti} {setdiff}")
    sa, sb = screen(A), screen(B)
    differing = sorted(k for k in set(A) | set(B) if rawA.get(k) != rawB.get(k))
    diffs = []
    for k in differing:
        a, b = A.get(k), B.get(k)
        fields = sorted({f for r in (a, b) if r for f in r if (a or {}).get(f) != (b or {}).get(f)})
        diffs.append({"split": k[0], "observation_id": k[1], "fields": fields,
                      "A": None if a is None else {f: a.get(f) for f in fields},
                      "B": None if b is None else {f: b.get(f) for f in fields}})
    primary_ok = anti["primary_A_not_B"] == 0 and anti["primary_B_not_A"] == 0
    R = {k: A[k] for k in A if rawA[k] == rawB.get(k)}          # exactly reconciled records only

    # ---- frozen controls (on reconciled records; an unreconciled control record is itself a control failure) ----------
    pc = [r for r in A.values() if r["population"] == "PC"]
    nc = [r for r in A.values() if r["population"] == "NC"]
    controls = {
        "PC_units": len(pc),
        "PC_unreconciled": sum(1 for r in pc if (r["split"], r["observation_id"]) not in R),
        "PC_not_exact_row_present": sum(1 for r in pc if r["disposition"] != "exact_row_present"),
        "PC_exact_rows_not_the_adjudicated_row": sum(1 for r in pc if r.get("exact_rows") != [r.get("adjudicated_row")]),
        "PC_consequence_not_missense": sum(1 for r in pc if list(r.get("consequence", {}).values()) != ["missense"]),
        "NC_units": len(nc),
        "NC_unreconciled": sum(1 for r in nc if (r["split"], r["observation_id"]) not in R),
        "NC_rows_at_allele_present": sum(1 for r in nc if r["disposition"] != "no_rows_at_allele"),
    }
    controls_pass = all(v == 0 for k, v in controls.items() if not k.endswith("_units"))

    # ---- summaries from reconciled POP records ---------------------------------------------------------------------
    pop = [r for r in R.values() if r["population"] == "POP"]
    entrants = sum(1 for r in A.values() if r["population"] == "POP")
    by = Counter(r["disposition"] for r in pop)
    flow, remaining = [], len(pop)
    steps = [("Q1 counterpart in the canonical crosswalk", "no_counterpart"),
             ("Q2 counterpart has rows in the product", "transcript_absent_from_product"),
             ("Q3 counterpart has rows at the site", "site_absent_on_transcript"),
             ("Q4 counterpart has the exact allele", "allele_absent_at_site")]
    for label, stop in steps:
        flow.append({"step": label, "entrants": remaining, "excluded": by[stop], "excluded_as": stop,
                     "continue": remaining - by[stop]})
        remaining -= by[stop]
    flow.append({"step": "located (Stage 2 is contradicted)", "entrants": remaining, "excluded": 0,
                 "excluded_as": "exact_row_present", "continue": remaining})
    cls = Counter(f"{r['disposition']}|{r['reason']}" for r in pop)
    per_unit = {}
    for name, fn in (("observation", lambda r: (r["split"], r["observation_id"])),
                     ("allele", lambda r: tuple(r["allele"])),
                     ("locus", lambda r: tuple(r["allele"][:2])),
                     ("transcript_consequence", lambda r: (r["target_transcript"], *r["allele"])),
                     ("target_transcript", lambda r: r["target_transcript"]),
                     ("gene", lambda r: r["target_gene"].split(".")[0])):
        classes = defaultdict(set)
        for r in pop:
            classes[fn(r)].add(f"{r['disposition']}|{r['reason']}")
        per_unit[name] = {"units": len(classes), "units_with_one_class": sum(1 for v in classes.values() if len(v) == 1),
                          "units_with_mixed_classes": sum(1 for v in classes.values() if len(v) > 1),
                          "units_by_class": dict(sorted(Counter(c for v in classes.values() for c in v).items()))}
    doc = {"schema": "gvc.census.nsr-result/1", "author": "Monzia Moodie",
           "inputs": {"records_A_sha256": hashlib.sha256(open(pa, "rb").read()).hexdigest(),
                      "records_B_sha256": hashlib.sha256(open(pb, "rb").read()).hexdigest()},
           "reconciliation": {"records_A": len(A), "records_B": len(B), "sql_anti_joins": anti, "set_differences": setdiff,
                              "screen_A": sa, "screen_B": sb, "screen_equal": sa == sb, "primary_reconciled": primary_ok,
                              "records_reconciled": len(R), "records_differing": len(differing), "differences": diffs},
           "controls": controls, "controls_pass": controls_pass,
           "population": {"entrants": entrants, "reconciled": len(pop), "flow": flow,
                          "by_disposition": {d: by[d] for d in DISPOSITIONS}, "by_class": dict(sorted(cls.items())),
                          "by_split": {s: dict(sorted(Counter(r["disposition"] for r in pop if r["split"] == s).items()))
                                       for s in ("train", "val", "test")},
                          "counterparts_per_unit": dict(sorted(Counter(len(r["counterparts"]) for r in pop).items())),
                          "counterpart_states": dict(sorted(Counter(c.split("|")[1] for r in pop
                                                                    for c in r["counterparts"]).items())),
                          "stable_id_in_crosswalk_by_disposition": {
                              d: dict(sorted(Counter(r["stable_id_in_crosswalk"] for r in pop
                                                     if r["disposition"] == d).items())) for d in DISPOSITIONS},
                          "units_of_analysis": per_unit,
                          "hypotheses": {"H1_exact_row_present": by["exact_row_present"],
                                         "H2_transcript_absent_from_product": by["transcript_absent_from_product"],
                                         "H3_missense_absent": sum(1 for r in pop if r["reason"] == "missense")}},
           "status": ("closed" if primary_ok and controls_pass and by["exact_row_present"] == 0 else "not_closed")}
    with open(out, "x", encoding="ascii") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: doc[k] for k in ("status", "controls_pass")} | {"primary_reconciled": primary_ok,
                                                                          "records_differing": len(differing)}))
    return 0 if doc["status"] == "closed" else 1


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
