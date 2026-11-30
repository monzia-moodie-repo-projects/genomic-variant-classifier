"""ah-Q1 research view (owner ruling of 2026-11-25): first-residue rendering registry, native start-evidence strata,
dual-release downstream consequence comparison, and the cds_start_NF population view. Author: Monzia Moodie.

Nothing here changes an issued state or confers any admission. The issued partition is an input, never an output.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass

from . import policy4 as P
from .context import AMRow, RowBinding, SealedProduct, Status

logger = logging.getLogger(__name__)

STRATA = ("BILATERAL_ANNOTATED_START", "TARGET_START_GAIN", "BOTH_START_NF", "NO_START_EVIDENCE")


def registry_protocol() -> dict:
    doc = {"schema": "gvc.stage2b.first-residue-rendering-registry/1", "author": "Monzia Moodie",
           "policy": {"schema": P.SCHEMA, "sha256": P.policy_digest()},
           "population": "issued partition keys whose ONLY non-AGREE fact is protein=DISAGREE (measured: 276); frozen",
           "strata": {
               "BILATERAL_ANNOTATED_START": "both releases: aligned start_codon feature on the first three CDS bases, "
                                            "non_ATG_start tag, no cds_start_NF",
               "TARGET_START_GAIN": "the target release alone has the aligned start feature and the non_ATG_start tag",
               "BOTH_START_NF": "cds_start_NF in both releases and no start feature in either",
               "NO_START_EVIDENCE": "no start feature, no non_ATG_start tag and no cds_start_NF in either release"},
           "endpoints": {"residue_1": "INITIATION_CODON endpoint; never an ordinary substitution",
                         "residues_2_on": "DUAL_RELEASE_CONCORDANT when both sealed release products bind the allele to the "
                                          "same ordered genomic codon, residue number, reference and alternative amino acid "
                                          "and the publisher's protein_variant equals that change"},
           "authority": "native GENCODE GTFs (v32 da9dc827..., GENCODE 50 83fba3e9...); Ensembl start features recorded "
                        "separately by the owner (69 bilateral, 52 shared) and not used",
           "issued_states_changed": 0, "admission": "none; descriptive research stratum only",
           "primary_analysis": "historical exact/equivalent arms; the 80 bilateral members as a separately reported "
                               "expansion with incremental coverage and an exclusion sensitivity analysis"}
    doc["sha256"] = P.canonical_digest("gvc.stage2b.first-residue-rendering-registry/1", doc)
    return doc


def stratum(m32: P.ReleaseModel, m50: P.ReleaseModel, tags32: frozenset, tags50: frozenset) -> str:
    n32, n50 = "non_ATG_start" in tags32, "non_ATG_start" in tags50
    if m32.start_codon_first_codon and m50.start_codon_first_codon and n32 and n50 and not (m32.start_nf or m50.start_nf):
        return "BILATERAL_ANNOTATED_START"
    if m50.start_codon_first_codon and n50 and not m50.start_nf and not (m32.start_codon_first_codon and n32):
        return "TARGET_START_GAIN"
    if m32.start_nf and m50.start_nf and not (m32.start_codon_first_codon or m50.start_codon_first_codon):
        return "BOTH_START_NF"
    if not any((m32.start_codon_first_codon, m50.start_codon_first_codon, n32, n50, m32.start_nf, m50.start_nf)):
        return "NO_START_EVIDENCE"
    return "UNCLASSIFIED"


@dataclass(frozen=True, slots=True)
class DualBinding:
    status: str
    residue: int | None
    source_receipt: "RowBinding"          # names the publisher product, physical row and sealed v32 model (delivery aj)


def dual_release(source: SealedProduct, target: SealedProduct, row: AMRow) -> DualBinding:
    """Bind one publisher row on the v32 product AND re-derive the same allele on the v50 product."""
    if source.model.release != "v32" or target.model.release != "v50" or \
            source.model.transcript.split(".")[0] != target.model.transcript.split(".")[0]:
        raise P.Refusal("ordered release pair of one stable transcript required")
    a = source.bind(row)
    st, c50 = target.consequence(row.chrom, row.pos, row.ref, row.alt)
    if a.status is Status.INITIATION_CODON or st is Status.INITIATION_CODON:
        return DualBinding("INITIATION_CODON", None, a)
    if a.status is not Status.BOUND or st is not Status.BOUND:
        return DualBinding(f"SOURCE_{a.status.value}|TARGET_{st.value}", None, a)
    c32 = a.consequence
    same = (c32.residue, c32.codon_genomic_positions, c32.ref_aa, c32.alt_aa) == \
        (c50.residue, c50.codon_genomic_positions, c50.ref_aa, c50.alt_aa)
    return DualBinding("DUAL_RELEASE_CONCORDANT" if same else "DUAL_RELEASE_DISCORDANT", c32.residue, a)


def population_view(assignments: list[dict], tagged: dict[str, set[str]]) -> dict:
    """Keys whose mapped v32 or GENCODE 50 transcript carries cds_start_NF, independent of the issued terminal state."""
    by_state, total = Counter(), Counter()
    for r in assignments:
        if r["publisher_transcript"] in tagged["v32"] or r["gencode50_transcript"] in tagged["v50"]:
            total[r["file"]] += 1
            by_state[f"{r['file']}|{r['state']}"] += 1
    return {"keys": sum(total.values()), "by_product": dict(total), "by_state": dict(sorted(by_state.items())),
            "outside_incomplete_state": sum(v for k, v in by_state.items() if not k.endswith("AM_INCOMPLETE_CDS_UNRESOLVED"))}
