"""T1 allele-history membership of study GVC-AM-NSR-TRANSFER-2612. Author: Monzia Moodie.

Rulings: T0 strata; 403b48c9 sections 2 and 4 (B = cleaned baseline, S = three Run 15 splits, S \\ B over the WHOLE history,
unresolved historical placements as bounded possible members); 9262298a (key = assembly, canonical contig, position, REF,
ALT; identifiers are provenance only).

FROZEN POLICY
  historical key  ('GRCh38', contig, pos, REF, ALT) with contig = the spelling c or 'chr'+c for c in 1-22, X, Y mapped to c
                  (the revision-4 selector's alias rule); pos a positive int; REF and ALT single A/C/G/T after ASCII
                  upper-casing (the Stage-1 normalization), REF != ALT. Every other historical row is counted by reason and
                  never matched.
  B               clinvar_grch38_clean.parquet (8d8747eb...), columns chrom, pos, ref, alt.
  S               meta_{train,val,test}.parquet (d2c73394... / f385c6e3... / 43fe2694...), columns variant_id, chrom, pos,
                  ref, alt; per-observation multiplicity kept before reduction to distinct keys.
  strata          absent_from_both (d not in B, d not in S) PRIMARY; baseline_only (in B, not S) SECONDARY;
                  split_replay (in B and S) REPLAY; split_only_reconcile (not B, in S) RECONCILE.
  possible member a December key is a possible historical member when a row of the B quarantine
                  (clinvar_grch38_structural.parquet, 173eb8ad...; the 21,091 rows removed in building B) has the same
                  contig and position, the same REF where the quarantined REF is a single base, and a VariationID equal to a
                  VariationID of one of the December source rows of that key (traceable identity; never position alone).
                  Possible membership never changes a stratum: it feeds the identification bounds.
Usage: python3 -I t1_membership.py CONFIG_JSON OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter

SCHEMA = "gvc.transfer.membership/1"
NUCLEAR = [str(i) for i in range(1, 23)] + ["X", "Y"]
ALIAS = {raw: c for c in NUCLEAR for raw in (c, "chr" + c)}
BASES = frozenset("ACGT")
STRATA = ("absent_from_both", "baseline_only", "split_replay", "split_only_reconcile")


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


def historical_key(chrom, pos, ref, alt):
    """(key, None) for an eligible historical SNV, else (None, reason)."""
    if chrom is None or pos is None or ref is None or alt is None:
        return None, "null_field"
    c = ALIAS.get(chrom)
    if c is None:
        return None, "contig_mt" if chrom in ("MT", "M", "chrM") else "contig_other"
    if type(pos) is not int or pos < 1:
        return None, "position"
    r = ref.upper() if ref.isascii() else ref
    a = alt.upper() if alt.isascii() else alt
    if r not in BASES or a not in BASES or r == a:
        return None, "not_snv"
    return ("GRCh38", c, pos, r, a), None


CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
SPLIT_BIT = {"train": 1, "val": 2, "test": 4}


def pack(k):
    """One int per key (memory: 4.4 million baseline and about 4.5 million December keys); the integer order equals the
    published order (contig in NUCLEAR order, position, REF, ALT in A < C < G < T order)."""
    _, contig, pos, ref, alt = k
    require(0 < pos < 1 << 40, f"position {pos} outside the packed key range")
    return ((NUCLEAR.index(contig) << 40 | pos) << 4) | CODE[ref] << 2 | CODE[alt]


def unpack(x):
    y = x >> 4
    return ("GRCh38", NUCLEAR[y >> 40], y & ((1 << 40) - 1), "ACGT"[(x >> 2) & 3], "ACGT"[x & 3])


def parquet_rows(path, pin, columns):
    """Rows of the projected columns, one record batch at a time (never the whole table as Python objects)."""
    import pyarrow.parquet as pq
    require(sha_file(path) == pin, f"{os.path.basename(path)} is not the pinned bytes")
    f = pq.ParquetFile(path)
    require([c for c in columns if c not in f.schema_arrow.names] == [], f"{os.path.basename(path)} lacks {columns}")
    n = 0
    for batch in f.iter_batches(columns=columns, batch_size=1 << 16, use_threads=False):
        require(batch.schema.names == columns, f"projection of {os.path.basename(path)} returned {batch.schema.names}")
        cols = [batch.column(i).to_pylist() for i in range(len(columns))]
        n += batch.num_rows
        yield from zip(*cols)
    require(n == f.metadata.num_rows, f"{os.path.basename(path)}: read {n} rows of {f.metadata.num_rows}")


def run(cfg, out_dir):
    P, Q = cfg["paths"], cfg["pins"]
    final = os.path.abspath(out_dir)
    part = final + ".partial"
    require(not os.path.exists(final) and not os.path.exists(part), "output directory exists")
    for k in ("alleles", "source_ledger"):
        require(sha_file(P[k]) == Q[k], f"{k} is not the adapter output named in the configuration")
    excluded = Counter()
    # the B quarantine first: only December keys at a quarantined position need their VariationIDs
    quarantine = {}
    for chrom, pos, ref, vid in parquet_rows(P["structural"], Q["structural"], ["chrom", "pos", "ref", "source_id"]):
        c = ALIAS.get(chrom)
        if c is None or type(pos) is not int:
            excluded["quarantine|not_nuclear_or_position"] += 1
            continue
        quarantine.setdefault((c, pos), []).append((ref if ref in BASES else None, str(vid)))
    D = []
    with open(P["alleles"], encoding="ascii") as fh:
        require(fh.readline() == "assembly\tcontig\tpos\tref\talt\tsource_rows\tsource_ordinals\tflags\n", "alleles header")
        for ln in fh:
            f = ln.split("\t", 5)
            D.append(pack((f[0], f[1], int(f[2]), f[3], f[4])))
    dset = set(D)
    require(len(dset) == len(D), "duplicate December key")
    require(D == sorted(D), "the allele table is not in the published order")
    del dset
    vids, ledger_keys = {}, 0
    keyset = set(D)
    seen = set()
    with open(P["source_ledger"], encoding="ascii") as fh:
        require(fh.readline() == "ordinal\tallele_id\tvariation_id\tassembly\tdisposition\tcomparison\tkey\n", "ledger header")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if f[4] == "eligible_snv":
                a, c, p, r, x = f[6].split(":")
                k = pack((a, c, int(p), r, x))
                require(k in keyset, f"ledger row {f[0]} names a key absent from the allele table")
                seen.add(k)
                if (c, int(p)) in quarantine:
                    vids.setdefault(k, set()).add(f[2])
    require(len(seen) == len(keyset), "the allele table and the source ledger name different keys")
    del seen, keyset
    B = set()
    nb = 0
    for row in parquet_rows(P["baseline"], Q["baseline"], ["chrom", "pos", "ref", "alt"]):
        nb += 1
        k, why = historical_key(*row)
        if k is None:
            excluded[f"B|{why}"] += 1
        else:
            B.add(pack(k))
    s_obs, s_split = Counter(), {}
    for split in ("train", "val", "test"):
        ns = 0
        for vid, *row in parquet_rows(P[f"meta_{split}"], Q[f"meta_{split}"], ["variant_id", "chrom", "pos", "ref", "alt"]):
            ns += 1
            k, why = historical_key(*row)
            if k is None:
                excluded[f"S:{split}|{why}"] += 1
                continue
            x = pack(k)
            s_obs[x] += 1
            s_split[x] = s_split.get(x, 0) | SPLIT_BIT[split]
        require(ns == Q["rows"][split], f"{split} has {ns} rows")
    s_minus_b = sorted(x for x in s_obs if x not in B)       # whole-history check, independent of December

    def splits(bits):
        return ",".join(s for s in ("test", "train", "val") if bits & SPLIT_BIT[s]) or "-"
    os.makedirs(part)
    counts = Counter()
    possible = Counter()
    try:
        with open(os.path.join(part, "membership.tsv"), "x", encoding="ascii", newline="\n") as fh:
            fh.write("assembly\tcontig\tpos\tref\talt\tin_B\tin_S\tstratum\tsplit_observations\tsplits\tpossible_member\n")
            for x in D:
                k = unpack(x)
                inb, ins = x in B, x in s_obs
                st = ("absent_from_both" if not inb and not ins else "baseline_only" if inb and not ins
                      else "split_replay" if inb and ins else "split_only_reconcile")
                pm = any((qr is None or qr == k[3]) and qv in vids.get(x, ()) for qr, qv in quarantine.get((k[1], k[2]), []))
                counts[st] += 1
                possible[st] += int(pm)
                fh.write("\t".join(map(str, k)) + f"\t{int(inb)}\t{int(ins)}\t{st}\t{s_obs.get(x, 0)}\t"
                         f"{splits(s_split.get(x, 0))}\t{int(pm)}\n")
        with open(os.path.join(part, "s_minus_b.tsv"), "x", encoding="ascii", newline="\n") as fh:
            fh.write("assembly\tcontig\tpos\tref\talt\tsplit_observations\tsplits\n")
            for x in s_minus_b:
                fh.write("\t".join(map(str, unpack(x))) + f"\t{s_obs[x]}\t{splits(s_split[x])}\n")
        receipt = {"schema": SCHEMA, "author": "Monzia Moodie", "december_alleles": len(D),
                   "strata": {s: counts.get(s, 0) for s in STRATA},
                   "possible_members_by_stratum": {s: possible.get(s, 0) for s in STRATA},
                   "baseline_rows": nb, "baseline_distinct_keys": len(B), "split_distinct_keys": len(s_obs),
                   "split_observations_keyed": sum(s_obs.values()), "s_minus_b_whole_history": len(s_minus_b),
                   "historical_rows_not_keyed": dict(sorted(excluded.items())),
                   "quarantine_positions": len(quarantine),
                   "inputs": {k: Q[k] for k in ("alleles", "source_ledger", "baseline", "meta_train", "meta_val",
                                                "meta_test", "structural")},
                   "outputs": {x: sha_file(os.path.join(part, x)) for x in ("membership.tsv", "s_minus_b.tsv")}}
        require(sum(receipt["strata"].values()) == len(D), "strata do not partition D")
        with open(os.path.join(part, "membership_receipt.json"), "x", encoding="ascii") as fh:
            fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        os.rename(part, final)
        return receipt
    except BaseException:
        for x in os.listdir(part):
            os.remove(os.path.join(part, x))
        os.rmdir(part)
        raise


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="ascii") as fh:
        config = json.load(fh)
    try:
        print(json.dumps(run(config, sys.argv[2]), indent=1, sort_keys=True))
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
