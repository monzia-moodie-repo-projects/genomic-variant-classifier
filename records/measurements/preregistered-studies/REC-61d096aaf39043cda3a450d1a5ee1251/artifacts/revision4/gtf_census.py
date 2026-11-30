"""Score-free census of the frozen GENCODE v50 annotation (CHR product, SHA-256 83fba3e9...) for the four-arm selector.
Uses the owner's locus_plan.build_index unchanged for the index, plus an independent second pass. Author: Monzia Moodie."""
from __future__ import annotations
import gzip, hashlib, json, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, "/tmp/claude-0/s1x/an/owner_in/v2")
import locus_plan as lp

GTF = "/mnt/user-data/uploads/external/gencode/gencode.v50.annotation.gtf.gz"
assert hashlib.sha256(open(GTF, "rb").read()).hexdigest() == lp.V50
ATTR = re.compile(r'(\w+) "([^"]*)"')
contigs, cds_tags, chrM = Counter(), Counter(), Counter()
select_tx, plus_tx = defaultdict(set), defaultdict(set)
mt_genes = {}
selgenes = defaultdict(set)
segs = defaultdict(list)
with gzip.open(GTF, "rt", encoding="utf-8") as f:
    for line in f:
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        contigs[p[0]] += 1
        a = defaultdict(list)
        for k, v in ATTR.findall(p[8]):
            a[k].append(v)
        if p[0] == "chrM":
            chrM[p[2]] += 1
            if p[2] == "gene":
                mt_genes[a["gene_name"][0]] = a["gene_type"][0]
            for t in a["tag"]:
                chrM["tag:" + t] += 1
        if p[2] == "CDS":
            if "MANE_Select" in a["tag"]:
                select_tx[p[0]].add(a["transcript_id"][0]); selgenes[p[0]].add(a["gene_id"][0])
                segs[p[0]].append((int(p[3]), int(p[4]), a["transcript_id"][0]))
            if "MANE_Plus_Clinical" in a["tag"]:
                plus_tx[p[0]].add(a["transcript_id"][0])
# positions covered by >= 2 distinct MANE Select transcripts (sweep over interval endpoints, per contig)
multi = {}
for c, s in segs.items():
    ev = []
    for lo, hi, tx in s:
        ev.append((lo, 0, tx)); ev.append((hi + 1, 1, tx))
    ev.sort()
    active, covered2, prev = Counter(), 0, None
    for pos, kind, tx in ev:
        if prev is not None and pos > prev and len(active) >= 2:
            covered2 += pos - prev
        if kind == 0: active[tx] += 1
        else:
            active[tx] -= 1
            if not active[tx]: del active[tx]
        prev = pos
    multi[c] = covered2
with gzip.open(GTF, "rt", encoding="utf-8") as f:
    idx = lp.build_index(f)   # the owner's index builder, unchanged (raises on any malformed MANE identity)
out = {
    "gtf_sha256": lp.V50,
    "contigs_with_records": sorted(contigs, key=lambda c: (len(c), c)),
    "mane_select_cds_transcripts_by_contig": {c: len(v) for c, v in sorted(select_tx.items())},
    "mane_select_cds_transcripts_total": sum(len(v) for v in select_tx.values()),
    "mane_select_cds_genes_total": sum(len(v) for v in selgenes.values()),
    "mane_select_par_y_transcripts": sorted(t for v in select_tx.values() for t in v if t.endswith("_PAR_Y")),
    "mane_plus_clinical_cds_transcripts_total": sum(len(v) for v in plus_tx.values()),
    "chrM_feature_counts": {k: v for k, v in sorted(chrM.items()) if not k.startswith("tag:")},
    "chrM_tags": {k[4:]: v for k, v in sorted(chrM.items()) if k.startswith("tag:")},
    "chrM_protein_coding_genes": sorted(g for g, t in mt_genes.items() if t == "protein_coding"),
    "chrM_mane_select_cds_transcripts": sorted(select_tx.get("chrM", set())),
    "owner_index_contigs": sorted(idx, key=lambda c: (len(c), c)),
    "bases_covered_by_two_or_more_mane_select_cds_by_contig": {c: v for c, v in sorted(multi.items()) if v},
}
print(json.dumps(out, indent=1))
