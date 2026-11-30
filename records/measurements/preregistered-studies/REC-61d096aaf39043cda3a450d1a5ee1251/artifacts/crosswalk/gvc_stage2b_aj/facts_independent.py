"""Independent recomputation of the six certificate facts (delivery ai, 2026-11-25). Author: Monzia Moodie.

Owner ruling (ah review): the policy/3 table oracle consumed the builder's own fact vector, so a shared extraction mistake
would satisfy both decision implementations. This module re-derives every fact from the raw pinned bytes with separate
code: it imports nothing from the builder, the readers or the policy module, parses the GTF with its own field logic,
reads FASTA with its own reader and recomputes every digest. Agreement is required per key before publication.

Delivery aj (owner ruling of 2026-11-27): in ai the builder handed this module its own list of comparable pairs, so 78,325
agreeing fact vectors corroborated facts on a population the builder chose; an omission shared by the builder loop and its
caller could not be seen. derive_universe() now reads both publisher membership lists, both GTFs, the release-50 coding
FASTA and translations ITSELF and gives every one of the product-transcript keys a disposition (COMPARABLE, or one of the
three exclusion reasons) with its counterpart. recompute() evaluates facts on that independently derived comparable set.
The builder must reproduce the complete keyed relation and the exact set of evaluated keys (compared by digest and per key)
before anything is published.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import logging

logger = logging.getLogger(__name__)


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def _cds_models(gtf_path: str, wanted: set[str]) -> dict[str, tuple[str, str, list[tuple[int, int]]]]:
    acc: dict[str, list] = {}
    with gzip.open(gtf_path, "rb") as fh:
        for raw in fh:
            if raw[:1] == b"#":
                continue
            cols = raw.split(b"\t", 8)
            if cols[2] != b"CDS":
                continue
            attrs = cols[8]
            k = attrs.find(b'transcript_id "')
            if k < 0:
                raise ValueError("CDS without transcript_id")
            tid = attrs[k + 15:attrs.index(b'"', k + 15)].decode("ascii")
            if tid not in wanted:
                continue
            e = acc.setdefault(tid, [cols[0].decode(), cols[6].decode(), []])
            if (e[0], e[1]) != (cols[0].decode(), cols[6].decode()):
                raise ValueError(f"mixed locus for {tid}")
            e[2].append((int(cols[3]), int(cols[4])))
    out = {}
    for tid, (chrom, strand, segs) in acc.items():
        segs.sort(key=lambda x: x[0], reverse=strand == "-")
        out[tid] = (chrom, strand, segs)
    return out


def _fasta(path: str, wanted: set[str], key_field: int, cds_range: bool) -> dict[str, str]:
    out, name, keep, buf, rng = {}, None, False, [], None
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            if raw[:1] == b">":
                if keep:
                    seq = b"".join(buf).decode("ascii")
                    out[name] = seq[rng[0] - 1:rng[1]] if cds_range else seq
                head = raw[1:].rstrip(b"\n").split(b"|")
                name = head[key_field].decode("ascii")
                rng = None
                if cds_range:
                    r = [x for x in head if x.startswith(b"CDS:")]
                    rng = tuple(int(v) for v in r[0][4:].split(b"-")) if len(r) == 1 else None
                keep = name in wanted and (rng is not None or not cds_range)
                if keep and name in out:
                    raise ValueError(f"duplicate {name}")
                buf = []
            elif keep:
                buf.append(raw.strip())
        if keep:
            seq = b"".join(buf).decode("ascii")
            out[name] = seq[rng[0] - 1:rng[1]] if cds_range else seq
    return out


def _scored(path: str) -> dict[str, str]:
    out, name, buf = {}, None, []
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            if raw[:1] == b">":
                if name is not None:
                    out[name] = b"".join(buf).decode("ascii")
                name, buf = raw[1:].split(b"|", 1)[0].decode("ascii"), []
            else:
                buf.append(raw.strip())
    if name is not None:
        out[name] = b"".join(buf).decode("ascii")
    return out


COMPARABLE = "COMPARABLE"
NO_PUBLISHER = "NO_PUBLISHER_CODING_MODEL"
NO_TARGET = "NO_TARGET_MODEL"
NONCODING = "TARGET_NONCODING"
# The builder's reason strings for the three exclusions (policy4.certify), mapped to these tokens.
REASON_TOKEN = {"no publisher-release coding model": NO_PUBLISHER, "no target model": NO_TARGET,
                "target counterpart non-coding": NONCODING}


def _transcripts(gtf_path: str) -> dict[str, bool]:
    """Every transcript named by a 'transcript' feature -> whether any CDS feature names it (own parser)."""
    seen: dict[str, bool] = {}
    cds: set[str] = set()
    with gzip.open(gtf_path, "rb") as fh:
        for raw in fh:
            if raw[:1] == b"#":
                continue
            cols = raw.split(b"\t", 8)
            kind = cols[2]
            if kind not in (b"transcript", b"CDS"):
                continue
            attrs = cols[8]
            k = attrs.find(b'transcript_id "')
            if k < 0:
                raise ValueError(f"{kind.decode()} feature without transcript_id")
            tid = attrs[k + 15:attrs.index(b'"', k + 15)].decode("ascii")
            if kind == b"transcript":
                if tid in seen:
                    raise ValueError(f"duplicate transcript feature {tid}")
                seen[tid] = False
            else:
                cds.add(tid)
    if cds - set(seen):
        raise ValueError("CDS features for a transcript with no transcript feature")
    return {t: t in cds for t in seen}


def _headers(path: str, key_field: int) -> set[str]:
    out = set()
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            if raw[:1] == b">":
                out.add(raw[1:].rstrip(b"\n").split(b"|")[key_field].decode("ascii"))
    return out


def _member_list(path: str) -> list[str]:
    with open(path, "rb") as fh:
        ids = [raw.split(b"\t", 1)[0].strip().decode("ascii") for raw in fh if raw.strip()]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate publisher transcript in {path}")
    return ids


def derive_universe(paths: dict) -> dict[tuple[str, str], tuple[str, str | None]]:
    """(product, publisher transcript) -> (disposition, GENCODE 50 counterpart or None), for EVERY key of both lists.
    Rules (precedence as in policy/4 certify): a publisher model needs a v32 transcript with CDS that is not _PAR_Y; the
    counterpart is the unique non-_PAR_Y v50 transcript with the same stable ID; a target model needs that counterpart to
    have CDS; a counterpart without CDS that is absent from the v50 coding FASTA and translations is observed non-coding."""
    t32, t50 = _transcripts(paths["v32_gtf"]), _transcripts(paths["v50_gtf"])
    fa50, tr50 = _headers(paths["v50_pc_transcripts"], 0), _headers(paths["v50_translations"], 1)
    stable50: dict[str, list[str]] = {}
    for t in t50:
        if not t.endswith("_PAR_Y"):
            stable50.setdefault(t.split(".")[0], []).append(t)
    out = {}
    for product in ("canonical", "isoform"):
        for p in _member_list(paths[f"{product}_list"]):
            cands = stable50.get(p.split(".")[0], [])
            target = cands[0] if (len(cands) == 1 and p in t32 and not p.endswith("_PAR_Y")) else None
            if not (t32.get(p, False) and not p.endswith("_PAR_Y")):
                disp = NO_PUBLISHER
            elif target is None:
                disp = NO_TARGET
            elif t50[target]:
                disp = COMPARABLE
            elif target not in fa50 and target not in tr50:
                disp = NONCODING
            else:
                disp = NO_TARGET
            if (product, p) in out:
                raise ValueError(f"duplicate key {(product, p)}")
            out[(product, p)] = (disp, target)
    return out


def recompute(paths: dict) -> tuple[dict, dict[tuple[str, str], tuple[str, ...]]]:
    """Derive the key universe independently, then recompute the six facts on its COMPARABLE keys.
    Returns (universe, facts) with facts: (product, publisher) -> (geometry, sense_cds, protein, genome_publisher,
    genome_target, scored_residues)."""
    universe = derive_universe(paths)
    pairs = sorted((pr, p, t) for (pr, p), (d, t) in universe.items() if d == COMPARABLE)
    w32 = {p for _, p, _ in pairs}
    w50 = {t for _, _, t in pairs}
    g = {"v32": _cds_models(paths["v32_gtf"], w32), "v50": _cds_models(paths["v50_gtf"], w50)}
    fa = {"v32": _fasta(paths["v32_pc_transcripts"], w32, 0, True), "v50": _fasta(paths["v50_pc_transcripts"], w50, 0, True)}
    pr = {"v32": _fasta(paths["v32_translations"], w32, 1, False), "v50": _fasta(paths["v50_translations"], w50, 1, False)}
    wit = {}
    for product in ("canonical", "isoform"):
        with open(paths[f"{product}_witness_rows"], encoding="ascii", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                wit[(product, r["release"], r["transcript"])] = r
    sc = {product: _scored(paths[f"{product}_scored"]) for product in ("canonical", "isoform")}

    def sense(rel, tid):
        chrom, strand, segs = g[rel][tid]
        n = sum(b - a + 1 for a, b in segs)
        s = fa[rel].get(tid)
        return None if s is None or len(s) - n not in (0, 3) else s[:n]

    def genome(product, rel, tid):
        r = wit.get((product, rel, tid))
        if r is None:
            return "UNAVAILABLE"
        chrom, strand, segs = g[rel][tid]
        seg = ";".join(f"{a}-{b}" for a, b in segs)
        if (r["chrom"], r["strand"], r["segments_sha256"], int(r["extracted_len"])) != (
                chrom, strand, _h(seg), sum(b - a + 1 for a, b in segs)):
            return "CONFLICT"
        s = sense(rel, tid)
        if s is None:
            return "UNAVAILABLE"
        return "AGREE" if r["extracted_sense_sha256"] == _h(s) else "DISAGREE"

    out = {}
    for product, p, t in pairs:
        a, b = g["v32"][p], g["v50"][t]
        sa, sb = sense("v32", p), sense("v50", t)
        pa, pb = pr["v32"].get(p), pr["v50"].get(t)
        geometry = "AGREE" if a == b else "DISAGREE"
        sense_f = "UNAVAILABLE" if sa is None or sb is None else ("AGREE" if sa == sb else "DISAGREE")
        prot_f = "UNAVAILABLE" if pa is None or pb is None else ("AGREE" if pa == pb else "DISAGREE")
        s = sc[product].get(p)
        if s is None or pb is None:
            scored = "UNAVAILABLE"
        elif "?" in s:
            scored = "CONFLICT"
        else:
            idx = [i for i, c in enumerate(s) if c != "-"]
            scored = "UNAVAILABLE" if not idx else (
                "DISAGREE" if any(i >= len(pb) or pb[i] != s[i] for i in idx) else "AGREE")
        out[(product, p)] = (geometry, sense_f, prot_f, genome(product, "v32", p), genome(product, "v50", t), scored)
    return universe, out
