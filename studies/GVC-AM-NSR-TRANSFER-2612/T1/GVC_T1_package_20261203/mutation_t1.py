"""Mutation check of the T1 package: every listed mutant must make the test suite fail. Author: Monzia Moodie.
Usage: python3 -I mutation_t1.py PYTHON (the interpreter that runs the suite; environment variables pass through)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MUTANTS = [
    ("t1_estimands.py", '"no_counterpart_given_no_source": rate(c, n)', '"no_counterpart_given_no_source": rate(c, g)'),
    ("t1_estimands.py", "/ len(counts)) if counts else None", "/ max(total, 1)) if counts else None"),
    ("t1_estimands.py", "if abs(d) == big) if big is not None", "if d == big) if big is not None"),
    ("t1_estimands.py", "next(k for k, c in enumerate(cdf) if c >= p)", "next(k for k, c in enumerate(cdf) if c > p)"),
    ("t1_estimands.py", 'c = {"old_rate": p_old, "zero": Fraction(0)}[reference]', 'c = Fraction(0)'),
    ("t1_estimands.py", "dis = sorted(t for t in union if z1[t] != z0[t])", "dis = []"),
    ("t1_estimands.py", "lower_den, upper_den = certain + possible_others, certain + possible_events",
     "lower_den, upper_den = certain, certain + possible_events"),
    ("t1_adapter.py", "        if h == v:\n", "        if h[0] == v[0]:\n"),
    ("t1_adapter.py", 'if acc != "na" and acc != ACCESSION[chrom]:', "if False:"),
    ("t1_adapter.py", "if digest != pin_sha256 or size != pin_bytes:", "if False:"),
    ("t1_membership.py", "and qv in vids.get(x, ()) for qr, qv", "for qr, qv"),
    ("t1_membership.py", 'st = ("absent_from_both" if not inb and not ins else "baseline_only" if inb and not ins',
     'st = ("absent_from_both" if not inb and not ins else "split_only_reconcile" if inb and not ins'),
    ("t1_selected.py", 'require(instant(hb["end"]) < first_start,', "require(True,"),
    ("t1_selected.py", 'g = support and state == "chosen_target" and base == ref', 'g = support and state == "chosen_target"'),
    ("t1_census_a.py", 'pop = ("POP" if d["in_N"] else "PC" if d["state"] == "bound"',
     'pop = ("POP" if d["in_N"] else "PC" if False'),
    ("t1_census_a.py", 'require(d["state"] != "no_source_row" or d["rows_at_allele"] == 0 or d["in_N"],', "require(True,"),
    ("t1_census_a.py", "        shutil.rmtree(part)\n        raise", "        raise"),
    ("t1_census_b.py", "    for v in (P[\"alphamissense\"], *paths.values()):", "    for v in ():"),
    ("t1_reconcile_inputs.py", '"passes": not (missing or unexpected or relabelled)', '"passes": True'),
    ("t1_reconcile_inputs.py", 'or d["in_N"] != (g and d["state"] == "no_source_row"):', 'or False:'),
    ("t1_reconcile_inputs.py", "if d[\"rows_at_allele\"]:\n                    raise", "if False:\n                    raise"),
    ("t1_report.py", "z = {t: int(not rev.get(t)) for t in union}", "z = {t: int(bool(rev.get(t))) for t in union}"),
    ("t1_report.py", "zip(ledger_lines, manifest_lines, strict=True)", "zip(ledger_lines, manifest_lines)"),
    ("t1_report.py", 'require(p_raw == raw and p_int,', "require(True,"),
    ("t1_report.py", 'mine = (mine["annotation_sha256"], mine["policy"], tuple(map(tuple, mine["candidates"])))',
     'mine = (mine["annotation_sha256"], mine["policy"], tuple(map(tuple, mine["candidates"][:1])))'),
    ("t1_estimands.py", "if type(e) is not int or type(n) is not int or not 0 <= e <= n or n == 0:", "if False:"),
    ("t1_panel.py", 'states = "".join("?" if data[m] is None or k in data[m]["unresolved"] and k not in data[m]["eligible"]',
     'states = "".join("?" if data[m] is None'),
    ("t1_panel.py", "            if k is not None:\n                unresolved.add(k)", "            if False:\n                unresolved.add(k)"),
    ("t1_panel.py", 'require(terminal["receipt"]["archive_sha256"] == cfg["pins"]["december_archive"],', "require(True,"),
    ("t1_genome_driver.py", "if len(named) != len(set(named)) or set(named) != contigs_of(positions):", "if False:"),
    ("t1_report.py", 'require(d["key"] == key and d["ordinal"] == i,', "require(True,"),
    ("t1_census_b.py", 'order = db.execute("SELECT split, oid, pop FROM units ORDER BY split, oid").fetchall()',
     'order = db.execute("SELECT split, oid, pop FROM units ORDER BY ord0").fetchall()'),
    ("t1_reconcile_sharded.py", '"status": "closed" if all(r["status"] == "closed" for r in results) else "not_closed"}',
     '"status": "closed"}'),
    ("t1_reconcile_sharded.py", 'd = sum(int(r["reconciliation"][side][1], 16) for r in results) % (1 << 256)', "d = 0"),
    ("t1_reconcile_sharded.py", "                        if s in group:", "                        if s in group and False:"),
]


def main(python):
    for i, (fname, old, new) in enumerate(MUTANTS):            # every mutant must apply before any is run
        n = open(os.path.join(HERE, fname), encoding="utf-8").read().count(old)
        if n != 1:
            raise SystemExit(f"mutant {i}: the original text occurs {n} times in {fname}")
    results = []
    for i, (fname, old, new) in enumerate(MUTANTS):
        with tempfile.TemporaryDirectory() as d:
            work = os.path.join(d, "pkg")
            shutil.copytree(HERE, work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            path = os.path.join(work, fname)
            src = open(path, encoding="utf-8").read()
            if src.count(old) != 1:
                raise SystemExit(f"mutant {i}: the original text occurs {src.count(old)} times in {fname}")
            open(path, "w", encoding="utf-8").write(src.replace(old, new))
            r = subprocess.run([python, "-B", "-m", "pytest", "-q", "-x", "-rfE", "-p", "no:cacheprovider", "--rootdir", work,
                                os.path.join(work, "tests")], capture_output=True, text=True, cwd=work)
            lines = r.stdout.splitlines()
            failed = [l[len("FAILED "):] for l in lines if l.startswith("FAILED ")]
            errors = [l for l in lines if l.startswith("ERROR ")]
            # a mutant counts as killed only by a FAILED test; a collection or fixture ERROR is reported, never counted
            killed = r.returncode == 1 and bool(failed) and not errors
            results.append({"mutant": i, "file": fname, "killed": killed, "killed_by": failed, "errors": errors,
                            "returncode": r.returncode, "tail": lines[-1:]})
            print(json.dumps(results[-1]), flush=True)
    survivors = [x for x in results if not x["killed"]]
    print(json.dumps({"mutants": len(results), "killed": len(results) - len(survivors), "survivors": survivors}))
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
