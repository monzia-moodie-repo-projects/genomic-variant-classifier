"""T1 source adapter of study GVC-AM-NSR-TRANSFER-2612: the December 2026 ClinVar variant_summary archive -> the eligible
normalized nuclear SNV allele set D, with a complete source-accounting ledger. Author: Monzia Moodie.

Rulings: T0 (064a5793...), 403b48c9 section 3 (one coherent primary triple, legacy triple compared like-for-like, declared
header and missing-value policy, chromosome-accession compatibility, identity fields only), 9262298a (unit = one normalized
allele; source multiplicity kept; every rejected or merged input accounted), 49f93bc6 (rehash the archive through the reader's
own file handle; refuse to publish if the bytes differ from the T1 pin).

FROZEN POLICY (before any December row is read)
  header     the first line begins with '#AlleleID'; the REQUIRED identity columns below each appear exactly once; their order
             is not assumed; the full header line's SHA-256 is recorded; every data row has exactly the header's field count.
  decoding   only the required identity columns are converted (strict ASCII); no other field is converted or retained.
  assembly   rows with Assembly == 'GRCh38' enter; every other value is counted by value and leaves.
  contig     Chromosome in 1-22, X, Y (no other spelling); 'MT' -> contig_mt_out_of_scope; anything else ->
             contig_out_of_scope.
  accession  ChromosomeAccession must equal the GRCh38 RefSeq accession of that contig (table verified against the pinned MANE
             v1.5 summary d10ace27...), or be the missing token 'na' (counted, allowed); any other value ->
             accession_incompatible.
  primary    the VCF triple (PositionVCF, ReferenceAlleleVCF, AlternateAlleleVCF): position = canonical positive decimal;
             alleles each exactly one of A, C, G, T; REF != ALT.
  legacy     the triple (Start, ReferenceAllele, AlternateAllele) under the same rules.
  precedence (first match) for a GRCh38 nuclear row with a compatible accession:
             1 primary eligible SNV, legacy eligible and identical          -> eligible_snv, comparison 'agree'
             2 primary eligible SNV, legacy not an eligible SNV             -> eligible_snv, comparison 'legacy_not_snv'
             3 primary eligible SNV, legacy eligible SNV but different      -> conflicting_representation (row leaves D;
                                                                               kept in the discrepancy ledger)
             4 primary not an eligible SNV, legacy eligible SNV             -> primary_not_snv_legacy_snv (row leaves D;
                                                                               counted for the membership sensitivity)
             5 primary position missing ('-1', 'na', empty)                 -> missing_placement
             6 otherwise                                                    -> not_snv
  key        ('GRCh38', contig, position, REF, ALT); one row per distinct key in D; the source ledger maps every row
             (custody ordinal = 0-based data-row index) to its key and disposition.
Usage: python3 -I t1_adapter.py ARCHIVE PIN_SHA256 PIN_BYTES OUT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter

SCHEMA = "gvc.transfer.adapter/1"
REQUIRED = ("#AlleleID", "VariationID", "Type", "Assembly", "ChromosomeAccession", "Chromosome", "Start", "Stop",
            "ReferenceAllele", "AlternateAllele", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF")
NUCLEAR = tuple([str(i) for i in range(1, 23)] + ["X", "Y"])
BASES = frozenset("ACGT")
# GRCh38 RefSeq chromosome accessions; verified against the pinned MANE v1.5 summary (column GRCh38_chr) by the test suite.
ACCESSION = {"1": "NC_000001.11", "2": "NC_000002.12", "3": "NC_000003.12", "4": "NC_000004.12", "5": "NC_000005.10",
             "6": "NC_000006.12", "7": "NC_000007.14", "8": "NC_000008.11", "9": "NC_000009.12", "10": "NC_000010.11",
             "11": "NC_000011.10", "12": "NC_000012.12", "13": "NC_000013.11", "14": "NC_000014.9", "15": "NC_000015.10",
             "16": "NC_000016.10", "17": "NC_000017.11", "18": "NC_000018.10", "19": "NC_000019.10", "20": "NC_000020.11",
             "21": "NC_000021.9", "22": "NC_000022.11", "X": "NC_000023.11", "Y": "NC_000024.10"}
MISSING = ("", "na", "-1")
DISPOSITIONS = ("eligible_snv", "conflicting_representation", "primary_not_snv_legacy_snv", "missing_placement", "not_snv",
                "contig_mt_out_of_scope", "contig_out_of_scope", "accession_incompatible")


class Refused(Exception):
    """The adapter cannot proceed without guessing; nothing is published."""


def require(ok, msg):
    if not ok:
        raise Refused(msg)


class HashingReader:
    """Hashes every compressed byte the decompressor reads, through the reader's own file handle."""

    def __init__(self, fh):
        self.fh, self.h, self.n = fh, hashlib.sha256(), 0

    def read(self, n=-1):
        b = self.fh.read(n)
        self.h.update(b)
        self.n += len(b)
        return b

    def drain(self):
        for b in iter(lambda: self.fh.read(1 << 22), b""):
            self.h.update(b)
            self.n += len(b)


def snv_triple(pos: str, ref: str, alt: str):
    """(position, REF, ALT) when the triple is an eligible SNV, else None; position must be a canonical positive decimal."""
    if pos in MISSING or not pos.isdigit() or str(int(pos)) != pos or int(pos) < 1:
        return None
    if ref not in BASES or alt not in BASES or ref == alt:
        return None
    return int(pos), ref, alt


def classify(f: dict) -> tuple[str, str | None, tuple | None]:
    """One GRCh38 row's (disposition, comparison, key) under the frozen precedence."""
    chrom = f["Chromosome"]
    if chrom == "MT":
        return "contig_mt_out_of_scope", None, None
    if chrom not in NUCLEAR:
        return "contig_out_of_scope", None, None
    acc = f["ChromosomeAccession"]
    if acc != "na" and acc != ACCESSION[chrom]:
        return "accession_incompatible", None, None
    v = snv_triple(f["PositionVCF"], f["ReferenceAlleleVCF"], f["AlternateAlleleVCF"])
    h = snv_triple(f["Start"], f["ReferenceAllele"], f["AlternateAllele"])
    if v is not None:
        key = ("GRCh38", chrom, *v)
        if h is None:
            return "eligible_snv", "legacy_not_snv", key
        if h == v:
            return "eligible_snv", "agree", key
        return "conflicting_representation", "conflict", key
    if h is not None:
        return "primary_not_snv_legacy_snv", None, ("GRCh38", chrom, *h)
    if f["PositionVCF"] in MISSING:
        return "missing_placement", None, None
    return "not_snv", None, None


CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def pack(key: tuple) -> int:
    """One int per allele key (memory: the owner's computer has 3 GB). The integer order equals the published order
    (contig in NUCLEAR order, then position, then REF, then ALT in A < C < G < T order)."""
    _, contig, pos, ref, alt = key
    require(0 < pos < 1 << 40, f"position {pos} outside the packed key range")
    return ((NUCLEAR.index(contig) << 40 | pos) << 4) | CODE[ref] << 2 | CODE[alt]


def unpack(x: int) -> tuple:
    ref, alt = "ACGT"[(x >> 2) & 3], "ACGT"[x & 3]
    y = x >> 4
    return ("GRCh38", NUCLEAR[y >> 40], y & ((1 << 40) - 1), ref, alt)


def run(archive: str, pin_sha256: str, pin_bytes: int, out_dir: str) -> dict:
    final = os.path.abspath(out_dir)
    part = final + ".partial"
    require(not os.path.exists(final) and not os.path.exists(part), "output directory exists")
    os.makedirs(part)
    try:
        return _run(archive, pin_sha256, pin_bytes, final, part)
    except BaseException:
        for x in os.listdir(part):                    # nothing from a refused or interrupted run survives
            os.remove(os.path.join(part, x))
        os.rmdir(part)
        raise


def _run(archive: str, pin_sha256: str, pin_bytes: int, final: str, part: str) -> dict:
    t0 = time.time()
    alleles: dict = {}                            # packed key -> custody ordinal (int) or ordinals (list, when several)
    flags: dict = {}                              # packed key -> set of discrepant dispositions naming it
    census = Counter()
    assemblies = Counter()
    comparison = Counter()
    accession_missing = 0
    n = 0
    with open(archive, "rb") as raw, open(os.path.join(part, "source_ledger.tsv"), "x", encoding="ascii",
                                                   newline="\n") as led, \
            open(os.path.join(part, "discrepancies.tsv"), "x", encoding="ascii", newline="\n") as dis:
        hr = HashingReader(raw)
        led.write("ordinal\tallele_id\tvariation_id\tassembly\tdisposition\tcomparison\tkey\n")
        dis.write("ordinal\tallele_id\tvariation_id\tdisposition\tprimary\tlegacy\n")
        with gzip.GzipFile(fileobj=hr, mode="rb") as gz:
            header = gz.readline()
            require(header.startswith(b"#AlleleID\t") and header.endswith(b"\n"), "header does not begin with #AlleleID")
            names = header.rstrip(b"\n").decode("ascii", "strict").split("\t")
            for col in REQUIRED:
                require(names.count(col) == 1, f"required column {col!r} appears {names.count(col)} times")
            idx = {c: names.index(c) for c in REQUIRED}
            width = len(names)
            header_sha = hashlib.sha256(header).hexdigest()
            for line in gz:
                require(line.endswith(b"\n"), f"data row {n} has no line end")
                parts = line[:-1].split(b"\t")
                require(len(parts) == width, f"data row {n} has {len(parts)} fields, header {width}")
                f = {c: parts[i].decode("ascii", "strict") for c, i in idx.items()}
                assemblies[f["Assembly"]] += 1
                if f["Assembly"] != "GRCh38":
                    n += 1
                    continue
                disp, cmp_, key = classify(f)
                census[disp] += 1
                if f["ChromosomeAccession"] == "na" and f["Chromosome"] in NUCLEAR:
                    accession_missing += 1
                if cmp_:
                    comparison[cmp_] += 1
                k = "" if key is None else ":".join(map(str, key))
                led.write(f"{n}\t{f['#AlleleID']}\t{f['VariationID']}\tGRCh38\t{disp}\t{cmp_ or '-'}\t{k or '-'}\n")
                if disp == "eligible_snv":
                    x = pack(key)
                    v = alleles.get(x)
                    alleles[x] = n if v is None else [v, n] if type(v) is int else v + [n]
                elif disp in ("conflicting_representation", "primary_not_snv_legacy_snv"):
                    dis.write(f"{n}\t{f['#AlleleID']}\t{f['VariationID']}\t{disp}\t"
                              f"{f['PositionVCF']}|{f['ReferenceAlleleVCF']}|{f['AlternateAlleleVCF']}\t"
                              f"{f['Start']}|{f['ReferenceAllele']}|{f['AlternateAllele']}\n")
                    if key is not None:
                        flags.setdefault(pack(key), set()).add(disp)
                n += 1
        hr.drain()
    digest, size = hr.h.hexdigest(), hr.n
    if digest != pin_sha256 or size != pin_bytes:
        # the archive is not the pinned edition: nothing is published (49f93bc6 acceptance row 9)
        raise Refused(f"archive is not the T1-pinned edition ({digest}, {size} bytes)")
    with open(os.path.join(part, "alleles.tsv"), "x", encoding="ascii", newline="\n") as fh:
        fh.write("assembly\tcontig\tpos\tref\talt\tsource_rows\tsource_ordinals\tflags\n")
        for x in sorted(alleles):
            ords = alleles[x] if type(alleles[x]) is list else [alleles[x]]
            fh.write("\t".join(map(str, unpack(x))) + f"\t{len(ords)}\t{','.join(map(str, ords))}\t"
                     f"{','.join(sorted(flags.get(x, ()))) or '-'}\n")
    rows_grch38 = sum(census.values())
    require(rows_grch38 == assemblies["GRCh38"], "GRCh38 accounting does not close")
    require(sum(len(v) if type(v) is list else 1 for v in alleles.values()) == census["eligible_snv"],
            "eligible rows do not map to alleles")
    receipt = {"schema": SCHEMA, "author": "Monzia Moodie", "archive_sha256": digest, "archive_bytes": size,
               "header_sha256": header_sha, "header_fields": width, "required_columns": list(REQUIRED),
               "data_rows": n, "rows_by_assembly": dict(sorted(assemblies.items())),
               "grch38_rows_by_disposition": {d: census.get(d, 0) for d in DISPOSITIONS},
               "eligible_row_comparison": dict(sorted(comparison.items())),
               "nuclear_rows_with_missing_accession": accession_missing,
               "distinct_eligible_alleles": len(alleles),
               "alleles_with_several_rows": sum(1 for v in alleles.values() if type(v) is list),
               "alleles_also_named_by_a_discrepant_row": sum(1 for k in alleles if k in flags),
               "outputs": {x: hashlib.sha256(open(os.path.join(part, x), "rb").read()).hexdigest()
                           for x in ("alleles.tsv", "source_ledger.tsv", "discrepancies.tsv")},
               "fields_decoded": list(REQUIRED), "seconds": round(time.time() - t0, 3), "python": sys.version.split()[0]}
    with open(os.path.join(part, "adapter_receipt.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    os.rename(part, final)
    return receipt


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    try:
        print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]), indent=1, sort_keys=True))
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
