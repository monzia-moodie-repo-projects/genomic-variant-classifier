"""Implementation A of the T1 transfer census (study GVC-AM-NSR-TRANSFER-2612) on December allele units. Author: Monzia Moodie.

The question order, dispositions, reasons and consequence classes are C0's, executed by the PINNED C0 implementation A
(census_stream.py, d5a784c2...: unversioned, gtf_genes, consequence_class) and the PINNED Stage-2 producer it reuses (phase_d,
HashingReader, load_modules, Binder). Only the unit source changes: one unit per December allele, from t1_selected's
decisions.jsonl.
  POP  in_N (score-free allele support, chosen target, matching reference, selected-arm no_source_row)
  PC   selected-arm bound (its physical row is the adjudicated row)
  NC   selected-arm no_source_row with zero product rows at the allele
Record schema gvc.census.nsr-record/1 with split 'D', ordinal0 = December allele ordinal, observation_id = the allele key; one
additional field, allele_row_genes, lists the unversioned GENCODE v32 gene (or null) of every exact-allele product row, in
custody order, for the secondary cross-gene diagnostic (49f93bc6 section 3). Columns 8-10 of the product are never split.
Usage: python3 -I t1_census_a.py CONFIG_JSON OUT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict

SCHEMA = "gvc.census.nsr-record/1"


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


def load_pinned(path, pin, name):
    require(sha_file(path) == pin, f"{os.path.basename(path)} is not the pinned bytes")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Unit:
    """One census unit (about 2.9 million at production scale: slots, not dicts)."""
    __slots__ = ("ordinal0", "population", "physical_row", "allele", "target")

    def __init__(self, ordinal0, population, physical_row, allele, target):
        self.ordinal0, self.population, self.physical_row, self.allele, self.target = (
            ordinal0, population, physical_row, allele, target)

    def __getitem__(self, name):
        return getattr(self, name)


def units_from_decisions(path, pin):
    require(sha_file(path) == pin, "decisions.jsonl.gz is not the pinned t1_selected output")
    units = {}
    with (gzip.open(path, "rt", encoding="ascii") if path.endswith(".gz") else open(path, encoding="ascii")) as fh:
        for line in fh:
            d = json.loads(line)
            # checked for EVERY decision before any is skipped: pinned stage2.selected_cell emits no_source_row only for a
            # chosen target whose genome base equals REF, so a supported no_source_row is always in N; a ledger that says
            # otherwise is refused, never silently dropped
            require(d["state"] != "no_source_row" or d["rows_at_allele"] == 0 or d["in_N"],
                    f"{d['key']}: a supported no_source_row allele outside N")
            pop = ("POP" if d["in_N"] else "PC" if d["state"] == "bound"
                   else "NC" if d["state"] == "no_source_row" else None)
            if pop is None:
                continue
            _, c, p, r, a = d["key"].split(":")
            units[d["key"]] = Unit(d["ordinal"], pop, d["physical_row"], (sys.intern(f"chr{c}"), int(p), r, a),
                                   (sys.intern(d["target"][0]), sys.intern(d["target"][1])))
    return units


def run(cfg, out_dir):
    """Writes into OUT_DIR.partial and publishes OUT_DIR only when every check has passed; nothing of a refused or
    interrupted run survives."""
    final = os.path.abspath(out_dir)
    part = final + ".partial"
    require(not os.path.exists(final) and not os.path.exists(part), "output directory exists")
    os.makedirs(part)
    try:
        receipt = _run(cfg, part)
    except BaseException:
        shutil.rmtree(part)
        raise
    os.rename(part, final)
    return receipt


def _run(cfg, out_dir):
    t0 = time.time()
    P, Q = cfg["paths"], cfg["pins"]
    cs = load_pinned(P["census_stream_py"], Q["census_stream_py"], "census_stream_pinned_t1")
    s2 = cs.load_stage2(P["stage2_py"], Q["stage2_py"])
    s2cfg = {"paths": {k: P[k] for k in ("crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations",
                                          "canonical_segments", "canonical_witness_json", "canonical_witness_rows",
                                          "alphamissense", "aj_package_dir", "adjudication")},
             "pins": {k: Q[k] for k in ("crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations",
                                         "canonical_segments", "canonical_witness_json", "canonical_witness_rows",
                                         "alphamissense", "aj_modules", "adjudication", "fasta")}}
    release = Q["alphamissense"]
    units = units_from_decisions(P["decisions"], Q["decisions"])
    p2, rev = s2.phase_d(s2cfg)
    stable = set()
    for ptx, (t50, _, _) in p2.items():
        stable.add(cs.unversioned(ptx))
        if t50 is not None:
            stable.add(cs.unversioned(t50))
    loci = {f"{u['allele'][0]}\t{u['allele'][1]}".encode() for u in units.values() if u["population"] != "NC"}
    nc_keys = {"\t".join(map(str, u["allele"])).encode() for u in units.values() if u["population"] == "NC"}
    tx_rows, at_loci, nc_hits, n = Counter(), defaultdict(list), Counter(), 0
    with open(P["alphamissense"], "rb") as raw:
        hr = s2.HashingReader(raw)
        with gzip.GzipFile(fileobj=hr, mode="rb") as gz:
            line = gz.readline()
            header = []
            while line.startswith(b"#"):
                header.append(line)
                line = gz.readline()
            require(header and header[-1] == cs.AM_HEADER, "AM column header differs")
            while line:
                require(line.endswith(b"\n") and line.count(b"\t") == 9, f"AM data row {n} framing")
                t1 = line.index(b"\t"); t2 = line.index(b"\t", t1 + 1); t3 = line.index(b"\t", t2 + 1)
                t4 = line.index(b"\t", t3 + 1); t5 = line.index(b"\t", t4 + 1); t6 = line.index(b"\t", t5 + 1)
                t7 = line.index(b"\t", t6 + 1)
                tx = line[t6 + 1:t7]
                tx_rows[tx] += 1
                if line[:t2] in loci:
                    at_loci[line[:t2]].append((n, line[t2 + 1:t3].decode("ascii"), line[t3 + 1:t4].decode("ascii"),
                                               sys.intern(tx.decode("ascii"))))
                if line[:t4] in nc_keys:
                    nc_hits[line[:t4]] += 1
                n += 1
                line = gz.readline()
        hr.drain()
    require(hr.h.hexdigest() == release, "AM product is not the pinned bytes")
    require(n == Q["am_data_rows"], f"AM physical data rows {n}")
    in_product = {k.decode("ascii") for k in tx_rows}
    genes = cs.gtf_genes(P["v32_gtf"], Q["v32_gtf"])
    M, _ = s2.load_modules(s2cfg)
    Status = M["context"].Status
    needed = set()
    for u in units.values():
        if u["population"] != "NC":
            needed.update(p for p in rev.get(u["target"][1], []) if p in in_product)
    binder = s2.Binder(s2cfg, M, needed)
    out_path = os.path.join(out_dir, "records_A.jsonl")
    tally = Counter()
    with open(out_path, "x", encoding="ascii", newline="\n") as fh:
        for key, u in sorted(units.items()):
            c, p, r, a = u["allele"]
            rec = {"schema": SCHEMA, "split": "D", "ordinal0": u["ordinal0"], "observation_id": key,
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
                E = sorted(f"{release}:{o + 1}" for (o, rr, aa, x) in rows if x in S and (rr, aa) == (r, a))
                E_tx = sorted({x for (_, rr, aa, x) in rows if x in S and (rr, aa) == (r, a)})
                allele_rows = [(o, x) for (o, rr, aa, x) in rows if (rr, aa) == (r, a)]
                disp = ("exact_row_present" if E else "allele_absent_at_site" if S else "site_absent_on_transcript" if T_in
                        else "transcript_absent_from_product" if C else "no_counterpart")
                cons = {}
                if disp in ("allele_absent_at_site", "site_absent_on_transcript") or u["population"] == "PC":
                    for x in (E_tx if u["population"] == "PC" else S if disp == "allele_absent_at_site" else T_in):
                        sp, _ = binder.product(x)
                        cons[x] = cs.consequence_class(sp, binder.gtf.get(x), c, p, r, a, Status)
                if disp == "no_counterpart":
                    g = {cs.unversioned(genes.get(x)) for (_, x) in allele_rows}
                    reason = ("no_rows_at_allele" if not allele_rows else "same_gene_other_transcript"
                              if cs.unversioned(tgene) in g else "gene_unresolved" if None in g else "other_gene_only")
                elif disp in ("allele_absent_at_site", "site_absent_on_transcript"):
                    vals = set(cons.values())
                    reason = vals.pop() if len(vals) == 1 else "counterparts_disagree"
                else:
                    reason = "-"
                rec.update({"disposition": disp, "reason": reason, "rows_at_allele": len(allele_rows),
                            "counterparts": [f"{x}|{p2[x][1]}" for x in C], "n_in_product": len(T_in), "n_at_site": len(S),
                            "exact_rows": E, "consequence": dict(sorted(cons.items())),
                            "stable_id_in_crosswalk": cs.unversioned(t50) in stable, "target_transcript": t50,
                            "target_gene": tgene,
                            "allele_row_genes": [cs.unversioned(genes.get(x)) for (_, x) in sorted(allele_rows)]})
                if u["population"] == "PC":
                    rec["adjudicated_row"] = u["physical_row"]
            tally[f"{rec['population']}|{rec['disposition']}|{rec['reason']}"] += 1
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
    receipt = {"schema": "gvc.transfer.census-receipt-A/1", "author": "Monzia Moodie", "records": "records_A.jsonl",
               "records_sha256": sha_file(out_path), "tally": dict(sorted(tally.items())),
               "units": dict(sorted(Counter(u["population"] for u in units.values()).items())), "am_data_rows": n,
               "product_transcripts": len(in_product), "census_stream_py": Q["census_stream_py"],
               "stage2_py": Q["stage2_py"], "seconds": round(time.time() - t0, 3), "am_columns_8_10_decoded": False}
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
