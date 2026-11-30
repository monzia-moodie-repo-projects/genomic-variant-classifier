"""Sealed release products: the only place a consequence or an AlphaMissense row binding can be computed (delivery ai,
2026-11-25; delivery aj, 2026-11-27). Author: Monzia Moodie.

Delivery aj (owner ruling of 2026-11-27, measured on the ai release): a directly constructed AMRow carrying genome "hg19",
or a canonical AMRow with no UniProt accession, was BOUND because only AMRow.parse() validated. The invariant now lives on
the row object itself (__post_init__ runs on every construction path, including dataclasses.replace), every row names its
physical source (publisher product digest and 0-based data-row ordinal), and SealedProduct.bind() returns a receipt that
only bind() can construct and that names the product, the physical row, the allele, the transcript and the sealed model.

Owner counterexamples of 2026-11-25 (ah review), each a refusal here through the normal entry point:
  * a model pinned to ATGAAA/MK bound P2T when handed ATGCCC/MP; a model with both pins absent bound too
    -> seal() requires both digests present and equal to the supplied bytes, and a genome witness that AGREEs
  * derive_consequence accepted a caller grid giving residue 71 on a two-residue peptide
    -> the grid is derived inside seal() by translator.project; no public call accepts a grid; every residue is bounded
  * an initiating ATG->ACG bound as M1T -> INITIATION_CODON endpoint
  * chrM numbering accepted a leftover C on a complete CDS that the profile refused -> one translator decides both
Rows are typed per AlphaMissense genomic product (canonical: 8 score-free columns with the UniProt accession; isoform: 7) and
must name this product's assembly, contig and versioned transcript.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum

from . import policy4 as P
from .translator import BASES, Grid, Rendering, project

logger = logging.getLogger(__name__)

_COMP = str.maketrans("ACGT", "TGCA")
_SEAL = object()
_RECEIPT = object()
_SHA = re.compile(r"[0-9a-f]{64}\Z")
ASSEMBLY = "hg38"           # the only assembly named by both AlphaMissense GRCh38 genomic products
_ACCESSION = re.compile(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\Z")


class Status(str, Enum):
    BOUND = "BOUND"
    RESIDUE_OFFSET = "RESIDUE_OFFSET"
    LETTER_MISMATCH = "LETTER_MISMATCH"
    REF_BASE_MISMATCH = "REF_BASE_MISMATCH"
    OUTSIDE_CDS = "OUTSIDE_CDS"
    PARTIAL_CODON = "PARTIAL_CODON"
    INITIATION_CODON = "INITIATION_CODON"
    TERMINATOR_CODON = "TERMINATOR_CODON"
    NOT_MISSENSE = "NOT_MISSENSE"


@dataclass(frozen=True, slots=True)
class AMRow:
    """One score-free AlphaMissense genomic row with its physical identity. canonical: (chrom, pos, ref, alt, genome,
    uniprot_id, transcript_id, protein_variant); isoform: the same without uniprot_id. release_sha256 is the SHA-256 of the
    publisher product file; ordinal is the 0-based index of the row among that file's non-header data rows. Every
    construction path validates (the invariant is on the object, not on one constructor)."""
    product: str
    chrom: str
    pos: int
    ref: str
    alt: str
    genome: str
    uniprot_id: str | None
    transcript_id: str
    protein_variant: str
    release_sha256: str
    ordinal: int

    def __post_init__(self):
        if self.product not in ("canonical", "isoform"):
            raise P.Refusal("product must be canonical or isoform")
        for name in ("chrom", "ref", "alt", "genome", "transcript_id", "protein_variant", "release_sha256"):
            if type(getattr(self, name)) is not str:
                raise P.Refusal(f"AMRow.{name} must be a string")
        if type(self.pos) is not int or self.pos < 1 or type(self.ordinal) is not int or self.ordinal < 0:
            raise P.Refusal("AMRow.pos must be a positive int and AMRow.ordinal a non-negative int")
        if self.genome != ASSEMBLY or self.chrom not in P.CONTIGS or P.ENST_V.fullmatch(self.transcript_id) is None:
            raise P.Refusal("row assembly, contig or transcript is outside the declared universe")
        if self.ref not in BASES or self.alt not in BASES or self.ref == self.alt:
            raise P.Refusal("a named single-nucleotide substitution is required")
        if P.PV.fullmatch(self.protein_variant) is None:
            raise P.Refusal(f"protein_variant {self.protein_variant!r} is not a one-residue change")
        if self.product == "canonical":
            if type(self.uniprot_id) is not str or _ACCESSION.fullmatch(self.uniprot_id) is None:
                raise P.Refusal(f"a canonical row needs a well-formed UniProt accession, not {self.uniprot_id!r}")
        elif self.uniprot_id is not None:
            raise P.Refusal("the isoform product carries no UniProt accession")
        if _SHA.fullmatch(self.release_sha256) is None:
            raise P.Refusal("release_sha256 must be the 64-hex SHA-256 of the publisher product file")

    @classmethod
    def parse(cls, product: str, fields: list[str], *, release_sha256: str, ordinal: int) -> "AMRow":
        width = {"canonical": 8, "isoform": 7}
        if product not in width or type(fields) is not list or len(fields) != width[product]:
            raise P.Refusal(f"an {product} row has {width.get(product)} score-free fields")
        if any(type(x) is not str for x in fields):
            raise P.Refusal("row fields must be strings")
        if product == "canonical":
            chrom, pos, ref, alt, genome, uni, tx, pv = fields
        else:
            chrom, pos, ref, alt, genome, tx, pv = fields
            uni = None
        if not pos.isascii() or not pos.isdigit() or pos.startswith("0"):
            raise P.Refusal("a named single-nucleotide substitution is required")
        return cls(product, chrom, int(pos), ref, alt, genome, uni, tx, pv, release_sha256, ordinal)


@dataclass(frozen=True, slots=True)
class Consequence:
    release: str
    transcript: str
    chrom: str
    pos: int
    ref: str
    alt: str
    segment: tuple[int, int]
    codon_genomic_positions: tuple[int, int, int]
    ref_codon: str
    alt_codon: str
    residue: int
    ref_aa: str
    alt_aa: str


@dataclass(frozen=True, slots=True)
class RowBinding:
    """A binding receipt. Only SealedProduct.bind() can construct one; it names the publisher product and physical row,
    the allele and transcript, and the sealed release model (release, transcript, protein digest) that decided it."""
    status: Status
    delta: int | None
    consequence: Consequence | None
    product: str
    release_sha256: str
    ordinal: int
    allele: tuple[str, int, str, str]
    transcript: str
    model_release: str
    model_transcript: str
    model_protein_sha256: str
    _token: object = field(repr=False, compare=False)

    def __post_init__(self):
        if self._token is not _RECEIPT:
            raise P.Refusal("a RowBinding is issued only by SealedProduct.bind()")
        if type(self.status) is not Status:
            raise P.Refusal("a RowBinding status must be a Status")

    def names(self, row: "AMRow") -> bool:
        """True only if this receipt was issued for exactly this physical row."""
        return (type(row) is AMRow and self.product == row.product and self.release_sha256 == row.release_sha256
                and self.ordinal == row.ordinal and self.allele == (row.chrom, row.pos, row.ref, row.alt)
                and self.transcript == row.transcript_id)


class SealedProduct:
    """A release product sealed from verified bytes. Construct only with SealedProduct.seal()."""

    __slots__ = ("model", "product", "_sense", "_peptide", "grid", "_coords")

    def __init__(self, token, model, product, sense, peptide, grid, coords):
        if token is not _SEAL:
            raise P.Refusal("SealedProduct is constructed only by SealedProduct.seal()")
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "product", product)
        object.__setattr__(self, "_sense", sense)
        object.__setattr__(self, "_peptide", peptide)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "_coords", coords)

    def __setattr__(self, name, value):
        raise P.Refusal("a sealed product is immutable")

    @classmethod
    def seal(cls, model: P.ReleaseModel, sense: str, peptide: str, witness: P.GenomeWitness, *,
             product: str) -> "SealedProduct":
        if type(model) is not P.ReleaseModel or type(witness) is not P.GenomeWitness:
            raise P.Refusal("a verified release model and genome witness are required")
        if product not in ("canonical", "isoform"):
            raise P.Refusal("product must be canonical or isoform")
        if model.fasta_sense_cds_sha256 is None or model.protein_sha256 is None:
            raise P.Refusal("the model carries no sequence pins; nothing can be verified")
        if type(sense) is not str or type(peptide) is not str or P.sha256_text(sense) != model.fasta_sense_cds_sha256:
            raise P.Refusal("the supplied coding bases are not the bytes pinned by the model")
        if P.sha256_text(peptide) != model.protein_sha256:
            raise P.Refusal("the supplied peptide is not the protein pinned by the model")
        if len(sense) != model.coding_length:
            raise P.Refusal("coding bases and model geometry differ in length")
        fact, why = witness.fact(model)
        if fact is not P.Fact.AGREE:
            raise P.Refusal(f"genome witness is {fact.value}: {why}")
        grid = project(sense, peptide, model.profile, start_complete=not model.start_nf, end_complete=not model.end_nf,
                       annotated_start_first_codon=model.start_codon_first_codon)
        if grid is None:
            raise P.Refusal("no unique codon grid projects these bases onto this peptide (or the profile defers)")
        coords = tuple(i for a, b in model.segments
                       for i in (range(a, b + 1) if model.strand == "+" else range(b, a - 1, -1)))
        return cls(_SEAL, model, product, sense, peptide, grid, coords)

    def consequence(self, chrom: str, pos: int, ref: str, alt: str) -> tuple[Status, Consequence | None]:
        m, g = self.model, self.grid
        if chrom != m.chrom or type(pos) is not int or ref not in BASES or alt not in BASES or ref == alt:
            raise P.Refusal("a single-nucleotide substitution on this product's contig is required")
        try:
            i = self._coords.index(pos)
        except ValueError:
            return Status.OUTSIDE_CDS, None
        gref = ref if m.strand == "+" else ref.translate(_COMP)
        galt = alt if m.strand == "+" else alt.translate(_COMP)
        if self._sense[i] != gref:
            return Status.REF_BASE_MISMATCH, None
        if i < g.seed:
            return Status.PARTIAL_CODON, None
        j, k = divmod(i - g.seed, 3)
        if j >= g.codons:
            return (Status.TERMINATOR_CODON if (g.terminator_in_cds and j == g.codons) else Status.PARTIAL_CODON), None
        residue = g.first_residue + j
        if not 1 <= residue <= len(self._peptide) or residue > g.last_residue:
            raise P.Refusal("internal: residue outside the sealed peptide")          # unreachable by construction
        if j == 0 and (g.start_complete or g.rendering is Rendering.M_UNANNOTATED):
            return Status.INITIATION_CODON, None
        start = g.seed + 3 * j
        codon = self._sense[start:start + 3]
        mut = codon[:k] + galt + codon[k + 1:]
        code = m.profile.table()
        ref_aa, alt_aa = code[codon], code[mut]
        if ref_aa != self._peptide[residue - 1]:
            raise P.Refusal("internal: sealed grid and peptide disagree")            # unreachable by construction
        return Status.BOUND, Consequence(m.release, m.transcript, m.chrom, pos, ref, alt,
                                         next((a, b) for a, b in m.segments if a <= pos <= b),
                                         tuple(self._coords[g.seed + 3 * j + x] for x in range(3)), codon, mut, residue,
                                         ref_aa, alt_aa)

    def bind(self, row: AMRow) -> RowBinding:
        if type(row) is not AMRow:
            raise P.Refusal("a parsed AMRow is required")
        if row.product != self.product or row.transcript_id != self.model.transcript or row.chrom != self.model.chrom:
            raise P.Refusal("the row names another product, transcript or contig")

        def receipt(status, delta, c):
            return RowBinding(status, delta, c, row.product, row.release_sha256, row.ordinal,
                              (row.chrom, row.pos, row.ref, row.alt), row.transcript_id, self.model.release,
                              self.model.transcript, self.model.protein_sha256, _RECEIPT)
        st, c = self.consequence(row.chrom, row.pos, row.ref, row.alt)
        if st is not Status.BOUND:
            return receipt(st, None, c)
        if c.alt_aa in ("*", c.ref_aa):
            return receipt(Status.NOT_MISSENSE, None, c)
        m = P.PV.fullmatch(row.protein_variant)
        am_ref, am_pos, am_alt = m.group(1), int(m.group(2)), m.group(3)
        if (am_ref, am_alt) != (c.ref_aa, c.alt_aa):
            return receipt(Status.LETTER_MISMATCH, am_pos - c.residue, c)
        if am_pos != c.residue:
            return receipt(Status.RESIDUE_OFFSET, am_pos - c.residue, c)
        return receipt(Status.BOUND, 0, c)
