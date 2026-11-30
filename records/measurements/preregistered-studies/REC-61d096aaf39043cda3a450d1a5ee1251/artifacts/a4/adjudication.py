"""A4 (2026-11-28, owner ruling): the adjudication classification of historically supported nuclear observations
(study GVC-SHADOW-RUN15-0606). A reporting classification derived from evidence; it never changes revision 4's typed states.

retention_report is the owner's reference code (ruling of 2026-11-28) with four additions, each fail-loud:
  1. classify(): the frozen table from revision 4's selected-arm states to a disposition. A state is CONCLUSIVE only when its
     named completeness witness is the literal True; otherwise it is UNRESOLVED (the ruling: "if the frozen outputs do not support
     that distinction, publish the cases as unresolved"). reference_missing is never conclusive (the input needed to decide is absent).
  2. ExecutionFailure (a ValueError, so the owner's semantics hold): a state impossible for this population by its definition or by
     the measured annotation census (all 24 nuclear contigs carry MANE_Select CDS in GENCODE v50: gtf_census.json 9416bc67...;
     the Stage-1 projection fixes the assembly as GRCh38) is a broken invariant, never a scientific abstention.
  3. bound requires membership of its physical row in the verified publisher row set when that set is supplied.
  4. per-split counts and JSON-safe exact output (fractions as "n/d" strings, reasons nested by disposition).
Author: Monzia Moodie."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Literal, Mapping

Disposition = Literal["bound", "conclusive_abstention", "unresolved"]
Key = tuple[str, str]  # split, source observation ID
SPLITS = ("train", "val", "test")


class ExecutionFailure(ValueError):
    """A broken invariant: the frozen failure rule applies; never converted into a scientific abstention."""


# Revision 4's selected-arm states (verify_pairs.SELECTED) -> the completeness witness that makes the abstention conclusive.
# Locus-rule states come from the planner's complete candidate census over the pinned annotation (choice ledger verified in F1).
WITNESS = {
    "no_mane_cds": "locus_census_complete",
    "ambiguous_mane_cds": "locus_census_complete",
    "outside_snv": "locus_census_complete",
    "unreachable": "reachability_check_complete",
    "no_source_row": "source_search_complete",
    "ambiguous_source_rows": "source_search_complete",
    "binding_refused": "contradiction_demonstrated",
    "reference_mismatch": "reference_check_complete",
}
NEVER_CONCLUSIVE = {"reference_missing"}
IMPOSSIBLE_NUCLEAR = {"contig_out_of_scope", "no_mane_cds_on_contig", "assembly_out_of_scope"}
REVISION4_SELECTED = {"bound", *WITNESS, *NEVER_CONCLUSIVE, *IMPOSSIBLE_NUCLEAR}


@dataclass(frozen=True)
class Adjudication:
    key: Key
    disposition: Disposition
    reason: str
    evidence_id: str
    physical_row_id: str | None


def classify(key: Key, state: str, evidence_id: str, physical_row_id: str | None,
             witness: Mapping[str, object]) -> Adjudication:
    """One selected-arm cell of a historically supported nuclear observation -> its adjudication."""
    if state not in REVISION4_SELECTED:
        raise ExecutionFailure(f"state outside revision 4's vocabulary: {state!r}")
    if state in IMPOSSIBLE_NUCLEAR:
        raise ExecutionFailure(f"{state} is impossible for a positively resolved nuclear GRCh38 observation: {key!r}")
    unknown = set(witness) - set(WITNESS.values())
    if unknown:
        raise ExecutionFailure(f"unknown witness field(s): {sorted(unknown)}")
    if state == "bound":
        return Adjudication(key, "bound", "bound", evidence_id, physical_row_id)
    if physical_row_id is not None:
        raise ExecutionFailure(f"an abstention names a physical row: {key!r}")
    if state in NEVER_CONCLUSIVE:
        return Adjudication(key, "unresolved", state, evidence_id, None)
    conclusive = witness.get(WITNESS[state]) is True     # only the literal True; a truthy string or 1 is not evidence
    return Adjudication(key, "conclusive_abstention" if conclusive else "unresolved", state, evidence_id, None)


def retention_report(expected_keys: set[Key], decisions: Iterable[Adjudication],
                     physical_rows: set[str] | None = None) -> dict:
    """Finite-population accounting after successful execution and binding checks (the owner's reference code, extended)."""
    seen: set[Key] = set()
    states = Counter()
    reasons = Counter()
    by_split = {s: Counter() for s in SPLITS}

    for decision in decisions:
        if decision.key not in expected_keys:
            raise ValueError(f"Unexpected observation: {decision.key!r}")
        if decision.key in seen:
            raise ValueError(f"Duplicate observation: {decision.key!r}")
        seen.add(decision.key)
        if decision.key[0] not in by_split:
            raise ValueError(f"Unknown split: {decision.key!r}")

        if not decision.evidence_id or not decision.reason:
            raise ValueError("Each disposition needs a reason and evidence reference")

        if decision.disposition == "bound":
            if not decision.physical_row_id:
                raise ValueError("A bound observation requires a physical row")
            if physical_rows is not None and decision.physical_row_id not in physical_rows:
                raise ExecutionFailure(f"bound row is not a verified publisher row: {decision.key!r}")
        elif decision.disposition in {"conclusive_abstention", "unresolved"}:
            if decision.physical_row_id is not None:
                raise ValueError("An abstention cannot claim a qualified row")
        elif decision.disposition == "execution_failure":
            raise ExecutionFailure(f"execution failure is not a scientific disposition: {decision.key!r}")
        else:
            raise ValueError(f"Invalid scientific disposition: {decision.disposition}")

        states[decision.disposition] += 1
        reasons[decision.disposition, decision.reason] += 1
        by_split[decision.key[0]][decision.disposition] += 1

    if seen != expected_keys:
        raise ValueError(f"Missing adjudications: {len(expected_keys - seen)}")

    h = len(seen)
    b = states["bound"]
    a = states["conclusive_abstention"]
    u = states["unresolved"]
    if h != b + a + u:
        raise ValueError("Disposition counts do not reconcile")

    def rate(n: int, d: int) -> str | None:
        return None if not d else f"{Fraction(n, d).numerator}/{Fraction(n, d).denominator}"

    nested: dict[str, dict[str, int]] = {}
    for (disposition, reason), n in sorted(reasons.items()):
        nested.setdefault(disposition, {})[reason] = n
    return {
        "historically_supported_nuclear": h,
        "bound": b,
        "conclusive_abstentions": a,
        "unresolved": u,
        "operational_retention": rate(b, h),
        "retention_lower": rate(b, h),
        "retention_upper": rate(b + u, h),
        "unresolved_fraction": rate(u, h),
        "counts_by_disposition_and_reason": nested,
        "by_split": {s: {"n": sum(c.values()), "bound": c["bound"], "conclusive_abstentions": c["conclusive_abstention"],
                         "unresolved": c["unresolved"]} for s, c in by_split.items()},
    }
