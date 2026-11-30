"""Readers for the pinned GENCODE and AlphaMissense-derived files (delivery ah 2026-11-25; delivery ai keeps start_codon
intervals). Author: Monzia Moodie.

Independent of the delivery-af readers: the builder re-derives every model from the primary files, so the af certificate rows
are not an input to the decision (they are only compared afterwards)."""
from __future__ import annotations

import gzip
import hashlib
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_ATTR = re.compile(r'(\S+) "([^"]*)"')
RECODING_TAGS = frozenset({"seleno", "ribosomal_slippage", "stop_codon_readthrough"})
STOPS_NUCLEAR = frozenset({"TAA", "TAG", "TGA"})
STOPS_MITO = frozenset({"TAA", "TAG", "AGA", "AGG"})


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class GtfTranscript:
    chrom: str
    strand: str
    ttype: str | None
    tags: frozenset
    feature_tags: set = field(default_factory=set)
    cds: list = field(default_factory=list)          # (start, end, phase)
    stop: list = field(default_factory=list)
    selenocysteine: int = 0
    start_codon: int = 0
    start: list = field(default_factory=list)        # start_codon intervals (start, end), transcript order (delivery ai)


def read_gtf(path) -> dict[str, GtfTranscript]:
    out: dict[str, GtfTranscript] = {}
    pending: dict[str, list] = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            kind = f[2]
            if kind not in ("transcript", "CDS", "stop_codon", "Selenocysteine", "start_codon"):
                continue
            tid, tags, ttype = None, [], None
            for k, v in _ATTR.findall(f[8]):
                if k == "transcript_id" and tid is None:
                    tid = v
                elif k == "tag":
                    tags.append(v)
                elif k == "transcript_type" and ttype is None:
                    ttype = v
            if tid is None:
                raise ValueError("GTF feature without transcript_id")
            if kind == "transcript":
                if tid in out:
                    raise ValueError(f"duplicate transcript feature {tid}")
                out[tid] = GtfTranscript(f[0], f[6], ttype, frozenset(tags))
            else:
                pending[tid].append((kind, f[0], f[6], int(f[3]), int(f[4]), f[7], frozenset(tags)))
    for tid, feats in pending.items():
        t = out.get(tid)
        if t is None:
            raise ValueError(f"features for {tid} without a transcript feature")
        for kind, chrom, strand, a, b, ph, tags in feats:
            if (chrom, strand) != (t.chrom, t.strand):
                raise ValueError(f"mixed locus in {tid}")
            t.feature_tags |= tags
            if kind == "CDS":
                t.cds.append((a, b, int(ph)))
            elif kind == "stop_codon":
                t.stop.append((a, b))
            elif kind == "Selenocysteine":
                t.selenocysteine += 1
            else:
                t.start_codon += 1
                t.start.append((a, b))
    for t in out.values():
        rev = t.strand == "-"
        t.cds.sort(key=lambda e: e[0], reverse=rev)
        t.stop.sort(reverse=rev)
        t.start.sort(reverse=rev)
    return out


def read_pc_transcripts(path, wanted: set[str] | None = None) -> dict[str, str]:
    """Versioned transcript -> the FASTA coding range (header CDS:a-b), which includes the stop codon when annotated."""
    out: dict[str, str] = {}
    name, rng, parts = None, None, []

    def flush():
        if name is not None and rng is not None and (wanted is None or name in wanted):
            if name in out:
                raise ValueError(f"duplicate FASTA record {name}")
            s = "".join(parts)
            a, b = rng
            if not 1 <= a <= b <= len(s):
                raise ValueError(f"CDS range outside the record for {name}")
            out[name] = s[a - 1:b]

    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line.startswith(">"):
                flush()
                h = line[1:].rstrip("\n").split("|")
                name = h[0]
                c = [x for x in h if x.startswith("CDS:")]
                if len(c) > 1:
                    raise ValueError(f"ambiguous CDS range for {name}")
                rng = tuple(int(x) for x in c[0][4:].split("-")) if c else None
                parts = []
            else:
                parts.append(line.strip())
        flush()
    return out


def read_translations(path) -> dict[str, str]:
    out: dict[str, str] = {}
    name, parts = None, []
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    if name in out:
                        raise ValueError(f"duplicate translation {name}")
                    out[name] = "".join(parts)
                name, parts = line[1:].split("|")[1], []
            else:
                parts.append(line.strip())
    if name is not None:
        if name in out:
            raise ValueError(f"duplicate translation {name}")
        out[name] = "".join(parts)
    return out


def read_scored(path) -> dict[str, str]:
    out: dict[str, str] = {}
    name, parts = None, []
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    if name in out:
                        raise ValueError(f"duplicate scored protein {name}")
                    out[name] = "".join(parts)
                name, parts = line[1:].split("|")[0], []
            else:
                parts.append(line.strip())
    if name is not None:
        if name in out:
            raise ValueError(f"duplicate scored protein {name}")
        out[name] = "".join(parts)
    return out


def sense_from_fasta(fasta_cds: str | None, t: GtfTranscript, coding_length: int) -> tuple[str | None, str]:
    """The sense coding bases (the GTF CDS features, which exclude a separately annotated stop codon) taken from the FASTA
    coding range by GEOMETRY. The range begins at the first coding base, so the sense bases are its first `coding_length`
    bases whenever the range is the CDS length or the CDS length plus one 3' codon; the genome witness then tests that
    anchoring independently (a wrong anchor is a DISAGREE). The trailing codon is classified, never used to decide:
      range_equals_cds                       no trailing bases
      trailing_annotated_stop                a 3-base stop_codon feature, bases a terminator of the contig's code
      trailing_UNANNOTATED_<terminator|codon>|end_NF=<bool>   3 bases in the range with no stop feature (an annotation
                                                              inconsistency recorded per release, measured in delivery ah)
    Any other length difference leaves the sense bases UNAVAILABLE."""
    if fasta_cds is None:
        return None, "fasta_absent"
    stops = STOPS_MITO if t.chrom == "chrM" else STOPS_NUCLEAR
    stop_len = sum(b - a + 1 for a, b in t.stop)
    extra = len(fasta_cds) - coding_length
    if extra == 0:
        return fasta_cds, "range_equals_cds"
    if extra == 3:
        tail = fasta_cds[-3:]
        if stop_len == 3:
            return fasta_cds[:coding_length], "trailing_annotated_stop" if tail in stops else "trailing_annotated_NONSTOP"
        return fasta_cds[:coding_length], (f"trailing_UNANNOTATED_{'terminator' if tail in stops else 'codon'}"
                                           f"|end_NF={'cds_end_NF' in t.tags}|stop_feature_bases={stop_len}")
    return None, f"range_length_{extra:+d}_stop_feature_bases_{stop_len}"
