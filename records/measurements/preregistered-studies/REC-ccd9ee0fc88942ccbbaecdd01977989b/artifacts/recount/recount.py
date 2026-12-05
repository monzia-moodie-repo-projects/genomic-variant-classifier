"""Independent recount of the T1 flow per stratum from the released ledgers (membership, decisions, census A records).
Author: Monzia Moodie. Shares no code with t1_report.py. Run: python3 -I -B recount.py RUN_DIR"""
import gzip, json, sys
from collections import Counter, defaultdict
run = sys.argv[1]
pop = {}
with open(f"{run}/census_A/records_A.jsonl", "rb") as fh:
    for line in fh:
        if b'"population":"POP"' not in line:
            continue
        r = json.loads(line)
        genes = [g for g in r.get("allele_row_genes") or []]
        tg = (r.get("target_gene") or "").split(".")[0]
        other_only = bool(genes) and all(g is not None and g != tg for g in genes)
        pop[r["observation_id"]] = (r["disposition"], other_only)
cnt = defaultdict(Counter)
with open(f"{run}/membership/membership.tsv") as m, gzip.open(f"{run}/selected/decisions.jsonl.gz", "rt") as d:
    head = m.readline().rstrip("\n").split("\t")
    for mline, dline in zip(m, d):
        row = dict(zip(head, mline.rstrip("\n").split("\t")))
        dec = json.loads(dline)
        key = f"{row['assembly']}:{row['contig']}:{row['pos']}:{row['ref']}:{row['alt']}"
        if key != dec["key"]:
            raise SystemExit(f"order differs at {key} / {dec['key']}")
        for st in (row["stratum"], "all"):
            c = cnt[st]
            c["alleles"] += 1
            if dec["support"]:
                c["S"] += 1
                if dec["in_G"]:
                    c["G"] += 1
                    if dec["in_N"]:
                        c["N"] += 1
                        disp, oth = pop[key]
                        c["disp:" + disp] += 1
                        if disp == "no_counterpart":
                            c["C"] += 1
                            c["other_gene_only_among_C"] += oth
                        c["other_gene_only_among_N"] += oth
            elif dec["in_G"] or dec["in_N"]:
                raise SystemExit(f"flow flags inconsistent at {key}")
    if m.readline() or d.readline():
        raise SystemExit("lengths differ")
print(json.dumps({k: dict(sorted(v.items())) for k, v in sorted(cnt.items())}, indent=1))
print("POP records", len(pop))
