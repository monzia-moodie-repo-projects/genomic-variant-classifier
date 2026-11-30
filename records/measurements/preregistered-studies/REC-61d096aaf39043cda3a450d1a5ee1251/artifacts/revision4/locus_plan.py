"""Build a score-free locus choice per input allele record (Python stdlib).

Revision 3 (2026-11-28, Monzia Moodie; from the owner's revision 2): a STRUCTURAL abstention state for a named contig that
carries no MANE_Select CDS in the pinned annotation (measured: chrM in GENCODE v50, 0 of 19,229 Select CDS transcripts); the
projected TSV is read with quoting disabled and strict parsing, so a raw field is never rewritten; every record carries a
domain-separated SHA-256 choice digest over its canonical JSON (raw allele, disposition, full candidate set, policy, edition).
"""
import argparse
import bisect
import csv
import gzip
import hashlib
import io
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

V50 = "83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453"
POLICY = "gvc.shadow.locus-mane-select-cds/3"   # unchanged in revision 4: the selector did not change
DOMAIN = b"gvc.shadow.choice/1\x00"
FIELDS = ["assembly", "chrom", "pos", "ref", "alt"]
NAMED = [str(i) for i in range(1, 23)] + ["X", "Y"]
ALIASES = {raw: c for c in NAMED for raw in (c, "chr" + c)}
ALIASES.update({"M": "MT", "chrM": "MT", "MT": "MT"})
ATTR = re.compile(r'(\w+) "([^"]*)"')
ENST = re.compile(r"ENST[0-9]+\.[0-9]+(?:_PAR_Y)?\Z")


def contig(raw):
    return ALIASES.get(raw)


def build_index(lines):
    spans = defaultdict(list)
    for line in lines:
        if line.startswith("#"):
            continue
        chrom, _, kind, start, end, _, strand, _, attrs = line.rstrip("\n").split("\t")
        if kind != "CDS" or contig(chrom) is None:
            continue
        fields = defaultdict(list)
        for key, value in ATTR.findall(attrs):
            fields[key].append(value)
        if "MANE_Select" not in fields["tag"]:
            continue
        gene, = fields["gene_id"]
        tx, = fields["transcript_id"]
        lo, hi = int(start), int(end)
        if not ENST.fullmatch(tx) or not gene or strand not in {"+", "-"} or not 1 <= lo <= hi:
            raise ValueError("invalid MANE CDS identity or interval")
        spans[contig(chrom)].append((lo, hi, gene, tx, strand))
    if not spans:
        raise ValueError("empty MANE CDS index")
    result = {}
    for chrom, segments in spans.items():
        segments.sort()
        starts = [seg[0] for seg in segments]
        width = max(seg[1] - seg[0] for seg in segments)
        result[chrom] = starts, segments, width
    return result


def decide(index, assembly, chrom, pos, ref, alt):
    if assembly != "GRCh38":
        return "assembly_out_of_scope", []
    if contig(chrom) is None:
        return "contig_out_of_scope", []
    if type(pos) is not int or pos < 1:
        raise ValueError("invalid 1-based position")
    if ref.isascii() and alt.isascii():
        ref, alt = ref.upper(), alt.upper()
    if ref not in {"A", "C", "G", "T"} or alt not in {"A", "C", "G", "T"} or ref == alt:
        return "outside_snv", []
    if contig(chrom) not in index:
        return "no_mane_cds_on_contig", []
    starts, segments, width = index[contig(chrom)]
    first = bisect.bisect_left(starts, pos - width)
    last = bisect.bisect_right(starts, pos)
    hits = sorted({(g, tx, strand) for _, end, g, tx, strand in segments[first:last] if end >= pos})
    if not hits:
        return "no_mane_cds", []
    if len(hits) > 1:
        return "ambiguous_mane_cds", hits
    return "chosen_target", hits


def canonical(obj):
    """Canonical JSON bytes: sorted keys, no whitespace, ASCII escapes; integers and strings only (no floats)."""
    def check(x):
        if isinstance(x, float):
            raise ValueError("floats are not allowed in a choice record")
        if isinstance(x, dict):
            for k, v in x.items():
                if not isinstance(k, str):
                    raise ValueError("non-string key")
                check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                check(v)
    check(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def choice_record(raw, state, hits):
    body = {"annotation_sha256": V50, "candidates": [list(h) for h in hits], "policy": POLICY,
            "raw": list(raw), "state": state}
    body["choice_digest"] = hashlib.sha256(DOMAIN + canonical(body)).hexdigest()
    return body


def digest(stream):
    stream.seek(0)
    result = hashlib.file_digest(stream, "sha256").hexdigest()
    stream.seek(0)
    return result


def make_plan(gtf, loci, output, loci_pin):
    # Hash and parse each through the same open handle. Pin the producer's
    # read-only input snapshot. Registry rows preserve input order and raw spelling.
    with gtf.open("rb") as ann, loci.open("rb") as source:
        if digest(ann) != V50 or digest(source) != loci_pin:
            raise ValueError("input pin mismatch")
        with gzip.open(ann, "rt", encoding="utf-8") as lines:
            index = build_index(lines)
        reader = csv.reader(io.TextIOWrapper(source, encoding="utf-8", newline=""), delimiter="\t",
                            quoting=csv.QUOTE_NONE, strict=True)
        if next(reader, None) != FIELDS:
            raise ValueError("exact score-free schema required")
        # Output becomes visible only after successful processing. Refuse replacement.
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, mode="wb") as tmp:
            name = Path(tmp.name)
        try:
            with name.open("wb") as dest:
                count = 0
                for fields in reader:
                    if len(fields) != len(FIELDS):
                        raise ValueError("a row does not have exactly five fields")
                    assembly, chrom, raw_pos, ref, alt = fields
                    pos = int(raw_pos)
                    if str(pos) != raw_pos:
                        raise ValueError("noncanonical coordinate")
                    state, hits = decide(index, assembly, chrom, pos, ref, alt)
                    record = choice_record([assembly, chrom, pos, ref, alt], state, hits)
                    dest.write(canonical(record) + b"\n")
                    count += 1
                if not count:
                    raise ValueError("empty locus projection")
            with name.open("rb") as stream:
                plan_pin = digest(stream)
            os.link(name, output)
        finally:
            name.unlink(missing_ok=True)
    return {"gtf_sha256": V50, "loci_sha256": loci_pin, "plan_sha256": plan_pin, "rows": count}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ["gtf", "loci", "output"]:
        cli.add_argument(arg, type=Path)
    cli.add_argument("loci_sha256")
    args = cli.parse_args()
    print(json.dumps(make_plan(args.gtf, args.loci, args.output, args.loci_sha256), sort_keys=True))
