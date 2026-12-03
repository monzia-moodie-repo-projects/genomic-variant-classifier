"""Implementation A of study GVC-AM-NSR-CENSUS-1130: the streaming, score-free census of the no_source_row observations.
Author: Monzia Moodie.

A reuses the published Stage-2 producer of study GVC-SHADOW-RUN15-0606 (stage2.py, pinned) for the crosswalk reader
(phase_d), the in-stream product hash (HashingReader) and the one binding authority (Binder -> SealedProduct.consequence),
so the census asks its questions with exactly the conventions that produced the reason it decomposes. Implementation B
(census_sql.py) shares no code with A, with stage2.py or with the binding authority.

Units (frozen in PROTOCOL.md): POP = Stage-2 adjudication records (conclusive_abstention, no_source_row); PC = adjudication
records (bound); NC = evidence records whose arm-01 state is no_source_row with zero product rows at the allele.
Questions, in frozen order, for each POP and PC unit with MANE Select CDS target T and allele (c, p, r, a):
  Q1 counterpart   C = canonical crosswalk publisher transcripts whose GENCODE v50 image is T (any crosswalk state)
  Q2 transcript    T_in = members of C with at least one row anywhere in the product
  Q3 site          S = members of T_in with a row at (c, p)
  Q4 allele        E = members of S with a row at (c, p, r, a)
The AlphaMissense product's columns 8-10 are never split or decoded: each data row is cut at its first seven tabs only.
Usage: python3 -I census_stream.py CENSUS_CONFIG_JSON OUT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter, defaultdict

SCHEMA = "gvc.census.nsr-record/1"
COHORT_TO_AM = {**{str(i): f"chr{i}" for i in range(1, 23)}, "X": "chrX", "Y": "chrY"}   # nuclear only: MT never enters
AM_HEADER = b"#CHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tam_pathogenicity\tam_class\n"
DISPOSITIONS = ("no_counterpart", "transcript_absent_from_product", "site_absent_on_transcript", "allele_absent_at_site",
                "exact_row_present")


class Refused(Exception):
    """The census cannot proceed without guessing; nothing is published."""


def require(ok, message):
    if not ok:
        raise Refused(message)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def gz_json_lines(path, pin_gz, pin_raw, what):
    """Yield parsed lines of a pinned gzip JSON-lines file; the compressed and decompressed digests are both checked."""
    require(sha_file(path) == pin_gz, f"{what} is not the pinned compressed bytes")
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            h.update(raw)
            yield json.loads(raw)
    require(h.hexdigest() == pin_raw, f"{what} is not the pinned decompressed bytes")


def unversioned(x):
    return None if x is None else x.split(".", 1)[0]


def load_stage2(path, pin):
    require(sha_file(path) == pin, "stage2.py is not the pinned producer")
    spec = importlib.util.spec_from_file_location("stage2_pinned", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gtf_genes(path, pin):
    """transcript_id -> gene_id from the pinned GENCODE v32 GTF ('transcript' features only)."""
    require(sha_file(path) == pin, "v32 GTF is not the pinned bytes")
    out = {}
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] != "transcript":
                continue
            attrs = dict(a.strip().split(" ", 1) for a in f[8].strip().rstrip(";").split(";") if a.strip())
            tid, gid = attrs["transcript_id"].strip('"'), attrs["gene_id"].strip('"')
            require(tid not in out, f"duplicate transcript {tid} in the GTF")
            out[tid] = gid
    return out


def consequence_class(sp, gtf_t, chrom, pos, ref, alt, Status):
    """The binding authority's consequence; a position the sealed model leaves outside its coding geometry is named
    stop_codon when it lies in the transcript's annotated stop codon (GENCODE v32 stop_codon features)."""
    if sp is None:
        return "unsealable"
    st, c = sp.consequence(chrom, pos, ref, alt)
    if st is Status.OUTSIDE_CDS and any(a <= pos <= b for a, b in gtf_t.stop):
        return "stop_codon"
    if st is Status.BOUND:
        return "stop_gained" if c.alt_aa == "*" else "synonymous" if c.alt_aa == c.ref_aa else "missense"
    return {"OUTSIDE_CDS": "outside_cds", "REF_BASE_MISMATCH": "ref_base_mismatch", "PARTIAL_CODON": "terminal_or_partial_codon",
            "TERMINATOR_CODON": "terminal_or_partial_codon", "INITIATION_CODON": "initiation_codon"}[st.value]


def run(cfg, out_dir):
    t0 = time.time()
    P, Q = cfg["paths"], cfg["pins"]
    os.makedirs(out_dir)                                   # refuses an existing directory
    s2 = load_stage2(P["stage2_py"], Q["stage2_py"])
    with open(P["stage2_config"], encoding="ascii") as fh:
        s2cfg = json.load(fh)
    require(sha_file(P["stage2_config"]) == Q["stage2_config"], "stage2 config is not the pinned bytes")
    require(sha_file(P["stage2_receipt"]) == Q["stage2_receipt"], "stage2 receipt is not the pinned bytes")
    with open(P["stage2_receipt"], encoding="ascii") as fh:
        s2rec = json.load(fh)
    for k in ("adjudication", "evidence"):
        o = s2rec["outputs"][k]
        require((o["gz_sha256"], o["decompressed_sha256"]) == (Q[f"{k}_gz"], Q[k]), f"{k}: the pin is not Stage 2's receipt")
    for k in ("crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations", "canonical_segments", "canonical_witness_json",
              "canonical_witness_rows", "alphamissense", "aj_package_dir"):
        s2cfg["paths"][k] = P[k]                           # the pins stay those of the published Stage-2 configuration
    s2cfg["paths"]["adjudication"] = P["adjudication_module"]
    release = s2cfg["pins"]["alphamissense"]
    require(release == Q["alphamissense"], "the census and Stage 2 name different products")

    # ---- units ------------------------------------------------------------------------------------------------
    manifest = {}
    for r in gz_json_lines(P["observation_manifest"], Q["observation_manifest_gz"], Q["observation_manifest"], "manifest"):
        k = (r["split"], r["observation_id"])
        require(k not in manifest, f"duplicate manifest identity {k}")
        manifest[k] = (r["chrom"], r["pos"], r["ref"], r["alt"])
    adj = {}
    for r in gz_json_lines(os.path.join(P["stage2_out"], "adjudication.jsonl.gz"), Q["adjudication_gz"], Q["adjudication"],
                           "adjudication"):
        k = (r["split"], r["observation_id"])
        require(k not in adj, f"duplicate adjudication identity {k}")
        if (r["disposition"], r["reason"]) == ("conclusive_abstention", "no_source_row"):
            adj[k] = ("POP", None)
        elif (r["disposition"], r["reason"]) == ("bound", "bound"):
            adj[k] = ("PC", r["physical_row"])
        else:
            adj[k] = ("OTHER", None)                       # adjudicated, outside every census population
    units = {}
    for e in gz_json_lines(os.path.join(P["stage2_out"], "evidence.jsonl.gz"), Q["evidence_gz"], Q["evidence"], "evidence"):
        k = (e["split"], e["observation_id"])
        pop = adj.get(k)
        require(not (pop is None and e["cells"]["01"]["state"] == "no_source_row" and e["rows_at_allele"] > 0),
                f"{k}: a no_source_row observation with rows at the allele was not adjudicated (Stage-2 invariant)")
        nc = pop is None and e["cells"]["01"]["state"] == "no_source_row" and e["rows_at_allele"] == 0
        if (pop is None and not nc) or (pop is not None and pop[0] == "OTHER"):
            continue
        require(k not in units, f"duplicate evidence identity {k}")
        chrom, pos, ref, alt = manifest[k]
        require(chrom in COHORT_TO_AM, f"{k}: a census unit outside the nuclear spellings")
        units[k] = {"ordinal0": e["ordinal0"], "population": "NC" if pop is None else pop[0], "physical_row": None if pop is None else pop[1],
                    "allele": (COHORT_TO_AM[chrom], pos, ref, alt), "target": tuple(e["target"])}
    counts = Counter(u["population"] for u in units.values())
    require(dict(counts) == {"POP": Q["expected"]["POP"], "PC": Q["expected"]["PC"], "NC": Q["expected"]["NC"]},
            f"unit counts {dict(counts)} differ from the frozen expectation")

    # ---- crosswalk (Stage 2's own reader) ------------------------------------------------------------------------
    p2, rev = s2.phase_d(s2cfg)
    stable = set()
    for ptx, (t50, _, _) in p2.items():
        stable.add(unversioned(ptx))
        if t50 is not None:
            stable.add(unversioned(t50))

    # ---- one pass over the product: transcripts anywhere; rows at the census loci; any-transcript rows at NC alleles ----
    loci = {f"{u['allele'][0]}\t{u['allele'][1]}".encode() for u in units.values() if u["population"] != "NC"}
    nc_keys = {"\t".join(map(str, u["allele"])).encode() for u in units.values() if u["population"] == "NC"}
    tx_rows = Counter()
    at_loci = defaultdict(list)                            # b"chrom\tpos" -> [(ordinal, ref, alt, tx)]
    nc_hits = Counter()
    n = 0
    with open(P["alphamissense"], "rb") as raw:
        hr = s2.HashingReader(raw)
        with gzip.GzipFile(fileobj=hr, mode="rb") as gz:
            line = gz.readline()
            header = []
            while line.startswith(b"#"):
                header.append(line)
                line = gz.readline()
            require(header and header[-1] == AM_HEADER, "AM column header differs")
            while line:
                require(line.endswith(b"\n") and line.count(b"\t") == 9, f"AM data row {n} framing")
                t1 = line.index(b"\t"); t2 = line.index(b"\t", t1 + 1); t3 = line.index(b"\t", t2 + 1)
                t4 = line.index(b"\t", t3 + 1); t5 = line.index(b"\t", t4 + 1); t6 = line.index(b"\t", t5 + 1)
                t7 = line.index(b"\t", t6 + 1)
                tx = line[t6 + 1:t7]                       # column 7; columns 8-10 are never split or decoded
                tx_rows[tx] += 1
                if line[:t2] in loci:
                    at_loci[line[:t2]].append((n, line[t2 + 1:t3].decode("ascii"), line[t3 + 1:t4].decode("ascii"),
                                               tx.decode("ascii")))
                if line[:t4] in nc_keys:
                    nc_hits[line[:t4]] += 1
                n += 1
                line = gz.readline()
        hr.drain()
    require(hr.h.hexdigest() == Q["alphamissense"], "AM product is not the pinned bytes")
    require(n == Q["am_data_rows"], f"AM physical data rows {n}")
    in_product = {k.decode("ascii") for k in tx_rows}

    # ---- genes and the binding authority's consequences ------------------------------------------------------------
    genes = gtf_genes(P["v32_gtf"], Q["v32_gtf"])
    M, _ = s2.load_modules(s2cfg)
    Status = M["context"].Status
    needed = set()
    for u in units.values():
        if u["population"] != "NC":
            needed.update(p for p in rev.get(u["target"][1], []) if p in in_product)
    binder = s2.Binder(s2cfg, M, needed)

    def row_id(o):
        return f"{release}:{o + 1}"

    out_path = os.path.join(out_dir, "records_A.jsonl")
    tally = Counter()
    with open(out_path, "x", encoding="ascii", newline="\n") as fh:
        for (split, oid), u in sorted(units.items()):
            c, p, r, a = u["allele"]
            rec = {"schema": SCHEMA, "split": split, "ordinal0": u["ordinal0"], "observation_id": oid,
                   "population": u["population"], "allele": list(u["allele"])}
            rows = at_loci.get(f"{c}\t{p}".encode(), [])
            if u["population"] == "NC":
                k = nc_hits.get("\t".join(map(str, u["allele"])).encode(), 0)
                rec.update({"disposition": "no_rows_at_allele" if k == 0 else "rows_at_allele_present", "reason": "-",
                            "rows_at_allele": k})
            else:
                t50, tgene = u["target"][1], u["target"][0]
                C = sorted(rev.get(t50, []))
                T_in = [x for x in C if x in in_product]
                S = sorted({x for (_, _, _, x) in rows if x in T_in})
                E = sorted(row_id(o) for (o, rr, aa, x) in rows if x in S and (rr, aa) == (r, a))
                E_tx = sorted({x for (_, rr, aa, x) in rows if x in S and (rr, aa) == (r, a)})
                allele_rows = [(o, x) for (o, rr, aa, x) in rows if (rr, aa) == (r, a)]
                disp = ("exact_row_present" if E else "allele_absent_at_site" if S else "site_absent_on_transcript" if T_in
                        else "transcript_absent_from_product" if C else "no_counterpart")
                cons = {}
                if disp in ("allele_absent_at_site", "site_absent_on_transcript") or u["population"] == "PC":
                    for x in (E_tx if u["population"] == "PC" else S if disp == "allele_absent_at_site" else T_in):
                        sp, _ = binder.product(x)
                        cons[x] = consequence_class(sp, binder.gtf.get(x), c, p, r, a, Status)
                if disp == "no_counterpart":
                    g = {unversioned(genes.get(x)) for (_, x) in allele_rows}
                    reason = ("no_rows_at_allele" if not allele_rows else "same_gene_other_transcript" if unversioned(tgene) in g
                              else "gene_unresolved" if None in g else "other_gene_only")
                elif disp in ("allele_absent_at_site", "site_absent_on_transcript"):
                    vals = set(cons.values())
                    reason = vals.pop() if len(vals) == 1 else "counterparts_disagree"
                else:
                    reason = "-"
                rec.update({"disposition": disp, "reason": reason, "rows_at_allele": len(allele_rows),
                            "counterparts": [f"{x}|{p2[x][1]}" for x in C], "n_in_product": len(T_in), "n_at_site": len(S),
                            "exact_rows": E, "consequence": dict(sorted(cons.items())),
                            "stable_id_in_crosswalk": unversioned(t50) in stable, "target_transcript": t50,
                            "target_gene": tgene})
                if u["population"] == "PC":
                    rec["adjudicated_row"] = u["physical_row"]
            tally[f"{rec['population']}|{rec['disposition']}|{rec['reason']}"] += 1
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
    receipt = {"schema": "gvc.census.nsr-receipt-A/1", "author": "Monzia Moodie", "records": "records_A.jsonl",
               "records_sha256": sha_file(out_path), "tally": dict(sorted(tally.items())), "units": dict(sorted(counts.items())),
               "am_data_rows": n, "product_transcripts": len(in_product), "binder_products_sealed": len(binder.products),
               "binder_seal_refusals": len(binder.seal_refusals), "script_sha256": sha_file(os.path.abspath(__file__)),
               "python": sys.version.split()[0], "seconds": round(time.time() - t0, 3), "am_columns_8_10_decoded": False}
    with open(os.path.join(out_dir, "receipt_A.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="ascii") as fh:
        config = json.load(fh)
    try:
        print(json.dumps(run(config, sys.argv[2]), indent=1, sort_keys=True))
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
