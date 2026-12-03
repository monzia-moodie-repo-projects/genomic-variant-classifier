"""Mutation check: every mutant of the census code must make tests/test_census.py fail. Author: Monzia Moodie.
Equivalent mutant left out, with its reason: removing `rows_at_allele == 0` from the negative-control definition changes
nothing on valid input, because both implementations refuse an unadjudicated no_source_row observation with rows at the
allele (the Stage-2 invariant, asserted in A and B).
Usage (from this directory): python3 -I mutation_census.py"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MUTANTS = [
    ("census_stream.py", 'disp = ("exact_row_present" if E else "allele_absent_at_site" if S',
     'disp = ("allele_absent_at_site" if S else "exact_row_present" if E'),
    ("census_stream.py", "S = sorted({x for (_, _, _, x) in rows if x in T_in})", "S = sorted({x for (_, _, _, x) in rows})"),
    ("census_stream.py", "E = sorted(row_id(o) for (o, rr, aa, x) in rows if x in S and (rr, aa) == (r, a))",
     "E = sorted(row_id(o) for (o, rr, aa, x) in rows if x in S and rr == r)"),
    ("census_stream.py", 'if st is Status.OUTSIDE_CDS and any(a <= pos <= b for a, b in gtf_t.stop):',
     "if False:"),
    ("census_stream.py", '"same_gene_other_transcript" if unversioned(tgene) in g', '"same_gene_other_transcript" if tgene in g'),
    ("census_stream.py", '"disposition": "no_rows_at_allele" if k == 0 else', '"disposition": "no_rows_at_allele" if k >= 0 else'),
    ("census_stream.py", '"synonymous" if c.alt_aa == c.ref_aa else "missense"', '"missense" if c.alt_aa == c.ref_aa else "synonymous"'),
    ("census_stream.py", 'require(hr.h.hexdigest() == Q["alphamissense"]', 'require(True or hr.h.hexdigest() == Q["alphamissense"]'),
    ("census_stream.py", 'require(dict(counts) == {"POP"', 'require(True or dict(counts) == {"POP"'),
    ("census_stream.py", 'return f"{release}:{o + 1}"', 'return f"{release}:{o}"'),
    ("census_stream.py", '"stable_id_in_crosswalk": unversioned(t50) in stable', '"stable_id_in_crosswalk": t50 in stable'),
    ("census_sql.py", 'if (($1 "\\t" $2) in loc) print n "\\t" $0 > OL', 'if (($1 "\\t" $2) in loc) print n + 1 "\\t" $0 > OL'),
    ("census_sql.py", "CASE WHEN EXISTS (SELECT 1 FROM cand c WHERE c.split = u.split AND c.oid = u.oid AND c.exact) THEN 'exact_row_present'",
     "CASE WHEN EXISTS (SELECT 1 FROM cand c WHERE c.split = u.split AND c.oid = u.oid AND c.at_site) THEN 'exact_row_present'"),
    ("census_sql.py", '    if j == 0:\n        return "initiation_codon"', '    if False:\n        return "initiation_codon"'),
    ("census_sql.py", 'return "stop_codon" if pos in stop else "outside_cds"', 'return "outside_cds"'),
    ("census_sql.py", "AND gene.g = substr(k.gene, 1, instr(k.gene || '.', '.') - 1)) THEN 'same_gene_other_transcript'",
     "AND gene.g = k.gene) THEN 'same_gene_other_transcript'"),
    ("census_sql.py", 'for k in ("alphamissense", "crosswalk", "v32_gtf"', 'for k in ("crosswalk", "v32_gtf"'),
    ("census_sql.py", 'if got != {"POP"', 'if False and got != {"POP"'),
    ("census_sql.py", 'return "stop_gained" if aa == "*" else "synonymous" if aa == ra else "missense"',
     'return "stop_gained" if aa == "*" else "missense"'),
    ("census_stream.py", 'require((o["gz_sha256"], o["decompressed_sha256"]) == (Q[f"{k}_gz"], Q[k])',
     'require(True or (o["gz_sha256"], o["decompressed_sha256"]) == (Q[f"{k}_gz"], Q[k])'),
    ("census_sql.py", 'if [rec2["outputs"][k]["gz_sha256"], rec2["outputs"][k]["decompressed_sha256"]] != [Q[f"{k}_gz"], Q[k]]:',
     'if False:'),
    ("census_sql.py", 'if rec2["config"]["pins"]["alphamissense"] != Q["alphamissense"]:', 'if False:'),
    ("reconcile.py", 'primary_ok = anti["primary_A_not_B"] == 0 and anti["primary_B_not_A"] == 0',
     'primary_ok = anti["primary_A_not_B"] == 0'),
    ("reconcile.py", '"PC_exact_rows_not_the_adjudicated_row": sum(1 for r in pc if r.get("exact_rows") != [r.get("adjudicated_row")]),',
     '"PC_exact_rows_not_the_adjudicated_row": 0,'),
    ("reconcile.py", 'differing = sorted(k for k in set(A) | set(B) if rawA.get(k) != rawB.get(k))',
     'differing = sorted(k for k in set(A) | set(B) if (k in A) != (k in B))'),
]


def main():
    res = {}
    for f, old, new in MUTANTS:
        path = os.path.join(HERE, f)
        with open(path, encoding="ascii") as fh:
            src = fh.read()
        if src.count(old) != 1:
            raise SystemExit(f"mutant anchor not unique in {f}: {old[:70]}")
        try:
            with open(path, "w", encoding="ascii") as fh:
                fh.write(src.replace(old, new))
            r = subprocess.run([sys.executable, "-W", "error", "-m", "unittest", "test_census"], cwd=os.path.join(HERE, "tests"),
                               capture_output=True, text=True, timeout=900)
            res[f"{f}: {old.strip()[:80]}"] = "caught" if r.returncode else "SURVIVED"
        finally:
            with open(path, "w", encoding="ascii") as fh:
                fh.write(src)
    print(json.dumps(res, indent=1))
    caught = sum(v == "caught" for v in res.values())
    print(caught, "/", len(res))
    return 0 if caught == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
