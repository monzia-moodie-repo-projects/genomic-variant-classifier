"""Score-free cross-check of the GENCODE v50 annotation the planner used against the official MANE v1.5 Ensembl genomic annotation
(study GVC-SHADOW-RUN15-0606; F0 to-pin item 3). Both files are verified by SHA-256 first. For every transcript tagged MANE_Select or
MANE_Plus_Clinical in either file: versioned transcript and gene identifiers, contig, strand, exon set and CDS (coding sequence) set
are compared exactly; then every transcript the Stage-1 plan named (chosen or as an ambiguous candidate) is checked against MANE v1.5.
Usage: python -I -B mane_crosscheck.py GENCODE_GTF MANE_GTF MANE_SUMMARY CHOICE_PLAN OUT_JSON. Author: Monzia Moodie."""
from __future__ import annotations
import gzip, hashlib, json, re, sys
from collections import Counter, defaultdict

PINS = {"gencode": "83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453",
        "mane_gtf": "71d4b3c89c9d948683bf0db5d81b00d9ae9f3b943177b74cbd87e68f08e34d66",
        "summary": "d10ace2720681a3b2e0eefd9da4f551274a6b4141ac9bfd6a2565dfb6e9ad55c",
        "plan": "067dfaa36df04111a0f291d3e54a78705816af2440e6062809fc353a8abef41f"}
TAGS = ("MANE_Select", "MANE_Plus_Clinical")
PRIMARY = {f"chr{c}" for c in list(range(1, 23)) + ["X", "Y", "M"]}
ATTR = re.compile(r'(\S+) "([^"]*)"')


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path, filter_tags):
    tx = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            if filter_tags and "MANE_" not in line:
                continue
            p = line.rstrip("\n").split("\t")
            if p[2] not in ("transcript", "exon", "CDS"):
                continue
            a = {}
            tags = []
            for k, v in ATTR.findall(p[8]):
                if k == "tag":
                    tags.append(v)
                else:
                    a[k] = v
            mane = [t for t in tags if t in TAGS]
            if not mane:
                continue
            t = tx.setdefault(a["transcript_id"], {"gene": a["gene_id"], "contig": p[0], "strand": p[6], "tags": set(),
                                                   "exons": set(), "cds": set(), "type": None, "span": None})
            if (t["gene"], t["contig"], t["strand"]) != (a["gene_id"], p[0], p[6]):
                raise SystemExit(f"inconsistent records for {a['transcript_id']}")
            t["tags"].update(mane)
            if p[2] == "transcript":
                t["type"] = a.get("transcript_type"); t["span"] = (int(p[3]), int(p[4]))
            elif p[2] == "exon":
                t["exons"].add((int(p[3]), int(p[4])))
            else:
                t["cds"].add((int(p[3]), int(p[4])))
    return tx


def main(gencode, mane, summary, plan, out):
    got = {"gencode": sha(gencode), "mane_gtf": sha(mane), "summary": sha(summary), "plan": sha(plan)}
    for k, v in got.items():
        if v != PINS[k]:
            raise SystemExit(f"{k} is not the pinned file ({v})")
    G = load(gencode, True)
    M = load(mane, False)
    res = {"pins": got}
    for name, D in (("gencode_v50", G), ("mane_v1_5", M)):
        res[name] = {"transcripts": len(D),
                     "by_tag": dict(Counter("+".join(sorted(t["tags"])) for t in D.values())),
                     "on_primary_contigs": sum(t["contig"] in PRIMARY for t in D.values()),
                     "off_primary_contigs": sum(t["contig"] not in PRIMARY for t in D.values()),
                     "with_cds": sum(bool(t["cds"]) for t in D.values()),
                     "without_cds": sum(not t["cds"] for t in D.values())}
    # Summary file: Ensembl_nuc and status.
    S = {}
    with gzip.open(summary, "rt", encoding="utf-8") as f:
        head = f.readline().lstrip("#").rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            S[r["Ensembl_nuc"]] = r
    res["summary"] = {"rows": len(S), "by_status": dict(Counter(r["MANE_status"] for r in S.values()))}
    stat = {"MANE Select": "MANE_Select", "MANE Plus Clinical": "MANE_Plus_Clinical"}
    res["mane_gtf_vs_summary"] = {"ids_equal": set(S) == set(M),
                                  "only_in_summary": sorted(set(S) - set(M))[:20], "only_in_gtf": sorted(set(M) - set(S))[:20],
                                  "status_disagreements": sorted(k for k in set(S) & set(M) if {stat[S[k]["MANE_status"]]} != M[k]["tags"])[:20]}
    # GENCODE v50 (primary contigs only, as the planner's CHR file) against MANE v1.5 on primary contigs.
    Mp = {k: v for k, v in M.items() if v["contig"] in PRIMARY}
    common = set(G) & set(Mp)
    cmp = Counter(); diffs = defaultdict(list)
    for k in sorted(common):
        g, m = G[k], Mp[k]
        for field in ("gene", "contig", "strand", "tags", "exons", "cds", "type", "span"):
            same = g[field] == m[field]
            cmp[f"{field}_equal" if same else f"{field}_differs"] += 1
            if not same and len(diffs[field]) < 10:
                diffs[field].append(k)
    # unversioned matches among the non-common ones
    def base(x): return x.split(".")[0]
    gb = {base(k): k for k in set(G) - common}; mb = {base(k): k for k in set(Mp) - common}
    res["gencode_v50_vs_mane_v1_5_primary"] = {
        "common_versioned_ids": len(common), "only_gencode": len(set(G) - common), "only_mane_primary": len(set(Mp) - common),
        "only_gencode_examples": sorted(set(G) - common)[:20], "only_mane_examples": sorted(set(Mp) - common)[:20],
        "same_accession_other_version": sorted((gb[b], mb[b]) for b in set(gb) & set(mb))[:20],
        "same_accession_other_version_count": len(set(gb) & set(mb)),
        "field_comparison": dict(sorted(cmp.items())), "difference_examples": dict(diffs)}
    no_cds_g = sorted(k for k, t in G.items() if not t["cds"])
    res["gencode_select_without_cds"] = {"count": len(no_cds_g),
                                         "in_mane_with_cds": sum(1 for k in no_cds_g if k in M and M[k]["cds"]),
                                         "in_mane": sum(1 for k in no_cds_g if k in M), "examples": no_cds_g[:10],
                                         "gencode_types": dict(Counter(G[k]["type"] for k in no_cds_g))}
    # Every transcript the plan named.
    chosen = Counter(); cand = Counter()
    with open(plan, "rb") as f:
        for line in f:
            r = json.loads(line)
            if r["state"] == "chosen_target":
                chosen[r["candidates"][0][1]] += 1
            elif r["state"] == "ambiguous_mane_cds":
                for c in r["candidates"]:
                    cand[c[1]] += 1
    def judge(ids):
        out = Counter(); bad = []
        for k in ids:
            if k not in M:
                out["absent_from_mane_v1_5"] += 1; bad.append(k)
            elif "MANE_Select" not in M[k]["tags"]:
                out["in_mane_not_select"] += 1; bad.append(k)
            elif k in G and G[k]["cds"] == M[k]["cds"] and G[k]["contig"] == M[k]["contig"] and G[k]["strand"] == M[k]["strand"]:
                out["select_identical_cds"] += 1
            else:
                out["select_cds_differs"] += 1; bad.append(k)
        return dict(out), bad[:20]
    jc, bc = judge(chosen); ja, ba = judge(cand)
    res["plan_transcripts"] = {"chosen_distinct": len(chosen), "chosen_observations": sum(chosen.values()), "chosen": jc,
                               "chosen_problem_examples": bc, "ambiguous_candidate_distinct": len(cand), "ambiguous": ja,
                               "ambiguous_problem_examples": ba}
    txt = json.dumps(res, indent=1, sort_keys=True, default=sorted)
    open(out, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(*sys.argv[1:6])
