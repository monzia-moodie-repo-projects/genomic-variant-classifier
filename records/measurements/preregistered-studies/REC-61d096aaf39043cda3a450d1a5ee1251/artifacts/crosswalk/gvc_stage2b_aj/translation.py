"""Versioned translation profiles for residue-level consequences (delivery ah, 2026-11-25).

A profile is data: genetic code (NCBI translation table), the initiation codons that are read
as methionine at position 1 of a complete 5' coding sequence (CDS), the terminators, and the
rule for an incomplete terminal stop. Profiles are selected from annotation facts (contig,
translation-exception features), never from agreement with any predictor.
Author: Monzia Moodie.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

_BASES = "TCAG"
_TABLE1 = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"


def _code(overrides: dict[str, str]) -> dict[str, str]:
    code = {a + b + c: _TABLE1[16 * i + 4 * j + k]
            for i, a in enumerate(_BASES) for j, b in enumerate(_BASES) for k, c in enumerate(_BASES)}
    code.update(overrides)
    return code


@dataclass(frozen=True, slots=True)
class TranslationProfile:
    name: str
    ncbi_table: int
    code: tuple[tuple[str, str], ...]
    initiators: frozenset[str]
    incomplete_stop_completion: bool   # T / TA completed to TAA by polyadenylation

    def table(self) -> dict[str, str]:
        return dict(self.code)


def _profile(name: str, table: int, overrides: dict[str, str], initiators: set[str], completion: bool) -> TranslationProfile:
    return TranslationProfile(name, table, tuple(sorted(_code(overrides).items())), frozenset(initiators), completion)


NUCLEAR_STANDARD = _profile("nuclear_standard/1", 1, {}, {"ATG"}, False)
VERTEBRATE_MITOCHONDRIAL = _profile(
    "vertebrate_mitochondrial/1", 2, {"AGA": "*", "AGG": "*", "ATA": "M", "TGA": "W"},
    {"ATT", "ATC", "ATA", "ATG", "GTG"}, True)


class Translated(str, Enum):
    EXACT = "EXACT"
    DIFFERS = "DIFFERS"
    INTERNAL_STOP = "INTERNAL_STOP"
    UNSUPPORTED_SEQUENCE = "UNSUPPORTED_SEQUENCE"


def translate_complete_cds(cds: str, profile: TranslationProfile) -> tuple[Translated, str]:
    """Translate a complete-5' CDS that may end in a complete or (profile permitting) an
    incomplete terminal stop. Returns the peptide without the terminator."""
    if not cds or set(cds) - set("ACGT"):
        return Translated.UNSUPPORTED_SEQUENCE, ""
    code = profile.table()
    full = len(cds) - len(cds) % 3
    tail = cds[full:]
    codons = [cds[i:i + 3] for i in range(0, full, 3)]
    aas = [code[c] for c in codons]
    if aas and codons[0] in profile.initiators:
        aas[0] = "M"
    if tail:
        if not (profile.incomplete_stop_completion and (tail + "AA")[:3] == "TAA"):
            return Translated.UNSUPPORTED_SEQUENCE, ""
    elif aas and aas[-1] == "*":
        aas.pop()
    peptide = "".join(aas)
    if "*" in peptide:
        return Translated.INTERNAL_STOP, peptide
    return Translated.EXACT, peptide


def profile_for(contig: str, exception_features: frozenset[str]) -> TranslationProfile | None:
    """Select by annotation facts. A recoding feature (selenocysteine, readthrough, slippage)
    has no profile here: the caller must defer residue-level consequences."""
    if exception_features:
        return None
    if contig in ("chrM", "MT"):
        return VERTEBRATE_MITOCHONDRIAL
    return NUCLEAR_STANDARD
