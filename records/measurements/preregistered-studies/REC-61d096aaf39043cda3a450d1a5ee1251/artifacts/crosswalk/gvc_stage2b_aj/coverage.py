"""Shadow coverage accounting for AlphaMissense genomic rows (delivery ai, 2026-11-25; repaired in delivery aj, 2026-11-27).
Author: Monzia Moodie.

Measured on the repository at b7983ab6 (delivery ai probes): the legacy connector keeps the maximum score per genomic allele
after discarding the transcript, fills absence with 0.5, and two callers report coverage as "score != 0.5" and as "not
missing". ClinVar cohorts name the mitochondrial contig MT while the AlphaMissense index names it M (chrM in the publisher).
Delivery aj measured the June 6 Run 15 metadata splits: 1,732 literal-MT observations, 987 of them with a source key that the
legacy spelling missed (all 987 would change value), 2,591 observations on alleles with several source rows and 117 with
several distinct candidate values.

Delivery aj repair (owner ruling of 2026-11-27): the ai version accepted a caller-supplied Boolean `bound` per source row, so
the string "False" counted as a supported molecular assertion. Support is now DERIVED: this module calls
SealedProduct.bind() itself on each selected physical row and accepts only a receipt that names exactly that row. A caller
cannot assert support. The mitochondrial alias map is scoped to the declared assembly (GRCh38 / hg38, rCRS chrM); any other
assembly, and any unknown contig spelling, is refused rather than guessed.

Each attempted allele gets exactly one state; four counts are derived separately (attempted, source keys found, molecular
assertions supported, measurements admitted). A genuine 0.5 is an observed value and plays no role here. Multiple
transcript rows are preserved until a declared selection rule runs; the rule sees only score-free rows. This is a research
shadow: it admits nothing (admitted is always 0; admission belongs to the project's admission authority).
"""
from __future__ import annotations

import logging
from collections import Counter
from enum import Enum
from typing import Callable, Iterable, Mapping

from . import policy4 as P
from .context import AMRow, RowBinding, SealedProduct, Status

logger = logging.getLogger(__name__)

ASSEMBLIES = {"GRCh38": "GRCh38", "hg38": "GRCh38"}
_CONTIG = {**{str(i): f"chr{i}" for i in range(1, 23)}, "X": "chrX", "Y": "chrY", "MT": "chrM", "M": "chrM"}


def canonical_contig(name: str, assembly: str) -> str:
    """Explicit contig normalisation within one declared assembly (no character stripping). On GRCh38 the mitochondrial
    names M, MT and chrM denote the same rCRS sequence; on any other assembly nothing is normalised. Unknown names refuse."""
    if type(name) is not str or type(assembly) is not str:
        raise P.Refusal("contig and assembly must be strings")
    if ASSEMBLIES.get(assembly) != "GRCh38":
        raise P.Refusal(f"assembly {assembly!r} is outside the verified GRCh38 alias map")
    key = name[3:] if name.startswith("chr") else name
    if key not in _CONTIG:
        raise P.Refusal(f"contig {name!r} is outside the declared universe")
    return _CONTIG[key]


class AlleleState(str, Enum):
    SOURCE_KEY_ABSENT = "SOURCE_KEY_ABSENT"                       # no physical source row carries this allele
    SELECTION_UNRESOLVED = "SELECTION_UNRESOLVED"                 # rows exist; the declared rule chose no transcript
    SELECTED_TRANSCRIPT_ABSENT = "SELECTED_TRANSCRIPT_ABSENT"     # the chosen transcript carries no row for this allele
    BINDER_UNAVAILABLE = "BINDER_UNAVAILABLE"                     # no sealed release product for the chosen transcript
    BINDING_REFUSED = "BINDING_REFUSED"                           # a selected row's receipt is not BOUND
    BOUND_SELECTED_TRANSCRIPT = "BOUND_SELECTED_TRANSCRIPT"       # every selected physical row is BOUND by its receipt


def account(targets: Iterable[tuple[str, int, str, str]], rows: Iterable[AMRow],
            select: Callable[[tuple, list[AMRow]], str | None],
            binders: Mapping[tuple[str, str], SealedProduct], *, assembly: str) -> dict:
    """targets: attempted genomic alleles (cohort spelling) on `assembly`; rows: every physical source row (multiplicity
    kept); select(allele, rows) -> chosen transcript or None (score-free, declared before any value is read);
    binders: (product, transcript) -> SealedProduct. Support is derived from the receipts bind() returns."""
    if type(assembly) is not str or ASSEMBLIES.get(assembly) != "GRCh38":
        raise P.Refusal(f"assembly {assembly!r} is outside the verified GRCh38 alias map")
    index: dict[tuple, list[AMRow]] = {}
    physical, seen_rows = 0, set()
    for r in rows:
        if type(r) is not AMRow:
            raise P.Refusal("source rows must be AMRow objects")
        ident = (r.product, r.release_sha256, r.ordinal)
        if ident in seen_rows:
            raise P.Refusal(f"physical row {ident} supplied twice")
        seen_rows.add(ident)
        k = (canonical_contig(r.chrom, assembly), r.pos, r.ref, r.alt)
        index.setdefault(k, []).append(r)
        physical += 1
    states, attempted, refused = Counter(), 0, Counter()
    seen = set()
    for c, p, ref, alt in targets:
        if type(p) is not int or type(ref) is not str or type(alt) is not str:
            raise P.Refusal("an attempted allele is (contig, int position, ref, alt)")
        k = (canonical_contig(c, assembly), p, ref.upper(), alt.upper())
        if k in seen:
            raise P.Refusal(f"duplicate attempted allele {k}")
        seen.add(k)
        attempted += 1
        found = index.get(k, [])
        if not found:
            states[AlleleState.SOURCE_KEY_ABSENT] += 1
            continue
        chosen = select(k, sorted(found, key=lambda r: (r.transcript_id, r.product, r.ordinal)))
        if chosen is None:
            states[AlleleState.SELECTION_UNRESOLVED] += 1
            continue
        hit = [r for r in found if r.transcript_id == chosen]
        if not hit:
            states[AlleleState.SELECTED_TRANSCRIPT_ABSENT] += 1
            continue
        receipts = []
        for r in hit:
            sp = binders.get((r.product, r.transcript_id))
            if sp is None:
                break
            if type(sp) is not SealedProduct:
                raise P.Refusal("binders must map to SealedProduct objects")
            b = sp.bind(r)
            if type(b) is not RowBinding or not b.names(r):
                raise P.Refusal("internal: a receipt does not name its row")       # unreachable by construction
            receipts.append(b)
        if len(receipts) < len(hit):
            states[AlleleState.BINDER_UNAVAILABLE] += 1
        elif all(b.status is Status.BOUND for b in receipts):
            states[AlleleState.BOUND_SELECTED_TRANSCRIPT] += 1
        else:
            states[AlleleState.BINDING_REFUSED] += 1
            for b in receipts:
                if b.status is not Status.BOUND:
                    refused[b.status.value] += 1
    present = attempted - states[AlleleState.SOURCE_KEY_ABSENT]
    supported = states[AlleleState.BOUND_SELECTED_TRANSCRIPT]
    return {"assembly": ASSEMBLIES.get(assembly), "attempted": attempted, "physical_rows_indexed": physical,
            "source_keys_found": present, "molecular_assertions_supported": supported,
            "measurements_admitted": 0, "states": {s.value: states[s] for s in AlleleState},
            "refused_receipts": dict(sorted(refused.items())),
            "fractions": {"source_key_presence": present / attempted if attempted else None,
                          "supported": supported / attempted if attempted else None}}


def unique_transcript_rule(allele: tuple, rows: list[AMRow]) -> str | None:
    """Example declared rule: choose only when exactly one transcript carries the allele."""
    ts = {r.transcript_id for r in rows}
    return next(iter(ts)) if len(ts) == 1 else None


def mapping_rule(chosen: Mapping[tuple, str]) -> Callable[[tuple, list[AMRow]], str | None]:
    """Declared rule from an external label-blind selection (e.g. the project's locus/MANE choice), keyed by allele."""
    return lambda allele, rows: chosen.get(allele)
