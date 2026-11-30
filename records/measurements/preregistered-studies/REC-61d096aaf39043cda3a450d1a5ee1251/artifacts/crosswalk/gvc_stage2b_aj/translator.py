"""The ONE translation and numbering authority of the successor (delivery ai, 2026-11-25). Author: Monzia Moodie.

Owner ruling of 2026-11-25 (ah review): numbering accepted a terminal leftover base on a purported complete mitochondrial CDS
that the translation profile refused, and an initiating ATG->ACG was returned as ordinary M1T. Both followed from two
implementations of one question. Here a single function projects a sense CDS onto a NAMED released peptide under explicit
5'/3' status, the profile's genetic code, terminator and incomplete-stop rules, and records how residue 1 is rendered.
No annotated phase and no predictor is read; a residue offset is never chosen by agreement with any predictor.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from .translation import TranslationProfile

logger = logging.getLogger(__name__)

BASES = frozenset("ACGT")


class Rendering(str, Enum):
    """How the released peptide renders the residue of the first complete codon."""
    LITERAL = "LITERAL"                      # the profile's amino acid for that codon
    M_INITIATOR = "M_INITIATOR"              # M for a codon the profile lists as an initiator (ATG; chrM ATT/ATC/ATA/GTG)
    M_ANNOTATED_START = "M_ANNOTATED_START"  # M for a non-initiator codon covered by an aligned start_codon feature
    M_UNANNOTATED = "M_UNANNOTATED"          # M without either support (measured GENCODE 48+ behaviour); residue 1 unresolved
    PLACEHOLDER_X = "PLACEHOLDER_X"          # released peptide begins with X for a split 5' codon; first complete codon = 2


@dataclass(frozen=True, slots=True)
class Grid:
    seed: int                 # bases before the first complete codon
    first_residue: int        # released-peptide number of the first complete codon (1, or 2 after a placeholder X)
    codons: int               # complete codons projected onto the released peptide (terminator excluded)
    trailing: int             # 3' bases after the last complete codon (0..2)
    terminator_in_cds: bool   # a terminator codon at the physical end of the CDS feature (chrM AGA/AGG)
    rendering: Rendering
    start_complete: bool

    @property
    def last_residue(self) -> int:
        return self.first_residue + self.codons - 1


def project(sense: str, released: str, profile: TranslationProfile | None, *, start_complete: bool, end_complete: bool,
            annotated_start_first_codon: bool) -> Grid | None:
    """Unique codon grid of `sense` on `released`, or None (no hypothesis or several: refusal is the correct outcome)."""
    if profile is None or not sense or set(sense) - BASES or not released:
        return None
    if type(start_complete) is not bool or type(end_complete) is not bool or type(annotated_start_first_codon) is not bool:
        raise TypeError("completeness flags must be bools")
    code = profile.table()
    hits: list[Grid] = []
    for seed in ((0,) if start_complete else (0, 1, 2)):
        n, trailing = divmod(len(sense) - seed, 3)
        if trailing:
            tail = sense[len(sense) - trailing:]
            # trailing bases are legitimate only on an incomplete 3' end, or as an incomplete stop the profile completes
            if end_complete and not (profile.incomplete_stop_completion and (tail + "AA")[:3] == "TAA"):
                continue
        aas = [code[sense[seed + 3 * i:seed + 3 * i + 3]] for i in range(n)]
        term = False
        if aas and aas[-1] == "*" and trailing == 0 and end_complete:
            aas.pop()
            term = True
        if not aas or "*" in aas:
            continue
        p = "".join(aas)
        first_codon = sense[seed:seed + 3]
        if start_complete and seed == 0:
            if released == p:
                rendering = Rendering.M_INITIATOR if (p[0] == "M" and first_codon in profile.initiators) else Rendering.LITERAL
            elif len(released) == len(p) and released[1:] == p[1:] and released[0] == "M":
                rendering = (Rendering.M_INITIATOR if first_codon in profile.initiators else
                             Rendering.M_ANNOTATED_START if annotated_start_first_codon else Rendering.M_UNANNOTATED)
            else:
                continue
            hits.append(Grid(seed, 1, n, trailing, term, rendering, start_complete))
            continue
        if released == p:
            hits.append(Grid(seed, 1, n, trailing, term, Rendering.LITERAL, start_complete))
        elif seed == 0 and len(released) == len(p) and released[1:] == p[1:] and released[0] == "M":
            # an incomplete-5' model whose released peptide nevertheless renders M at residue 1 (measured: GENCODE 50 for
            # 172 cds_start_NF transcripts); numbering of complete codons 2.. is unambiguous, residue 1 is not interpretable
            hits.append(Grid(seed, 1, n, trailing, term, Rendering.M_UNANNOTATED, start_complete))
        elif seed and released == "X" + p:
            hits.append(Grid(seed, 2, n, trailing, term, Rendering.PLACEHOLDER_X, start_complete))
    return hits[0] if len(hits) == 1 else None
