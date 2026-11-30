"""Derived secondary analysis (owner ruling 2026-11-28): how much the nuclear encoded change depends on encoding absence as 0.5.
summarize_nuclear is the owner's reference code (decision e5470150, section 3), unchanged in logic; paired_ecdf_dominates adds the
distribution-wide control of section 2: on the jointly supported population B, for every threshold t, #{s > t} <= #{h > t}.
Consumes already verified paired nuclear observations; None means absence; a genuine 0.5 is an ordinary observed value.
No fitting, no scores beyond those the verified pass already produced. Author: Monzia Moodie."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

Q = Fraction


@dataclass(frozen=True)
class NuclearPair:
    historical: Q | None
    selected: Q | None
    reason: str


def summarize_nuclear(pairs: Iterable[NuclearPair]) -> dict:
    population = retained = lost = absent_both = 0
    substitution = lost_historical_sum = historical_delta = Q(0)
    lost_by_reason = Counter()
    for pair in pairs:
        population += 1
        old, new = pair.historical, pair.selected
        for value in (old, new):
            if value is not None and (not isinstance(value, Fraction) or not 0 <= value <= 1):
                raise ValueError("Expected an exact score in [0, 1]")
        if new is not None:
            if old is None:
                raise ValueError("Nuclear selection created publisher support")
            if pair.reason != "bound" or new > old:
                raise ValueError("Binding or maximum-dominance failure")
            retained += 1
            substitution += new - old
        else:
            if not pair.reason or pair.reason == "bound":
                raise ValueError("Missing typed abstention")
            if old is None:
                absent_both += 1
            else:
                lost += 1
                lost_by_reason[pair.reason] += 1
                lost_historical_sum += old
        old_encoded = Q(1, 2) if old is None else old
        new_encoded = Q(1, 2) if new is None else new
        historical_delta += new_encoded - old_encoded
    if not population:
        raise ValueError("Empty nuclear population")
    if retained + lost + absent_both != population:
        raise ValueError("Population does not close")
    delta_at_zero = substitution - lost_historical_sum
    delta_at_one = delta_at_zero + lost
    if historical_delta != delta_at_zero + Q(lost, 2):
        raise ValueError("Direct and decomposed historical changes disagree")
    crossing = -delta_at_zero / lost if lost else None
    return {
        "nuclear_observations": population,
        "support_retained": retained,
        "support_lost": lost,
        "absent_both": absent_both,
        "support_lost_by_reason": dict(sorted(lost_by_reason.items())),
        "within_support_total_reduction": -substitution,
        "within_support_mean_change": substitution / retained if retained else None,
        "historical_encoded_mean_change": historical_delta / population,
        "mean_sensitivity_to_absence_encoding": Q(lost, population),
        "encoded_mean_range": (delta_at_zero / population, delta_at_one / population),
        "zero_crossing_on_score_scale": crossing if crossing is not None and 0 <= crossing <= 1 else None,
    }


def paired_ecdf_dominates(pairs: Iterable[NuclearPair]) -> bool:
    """On jointly supported pairs, the selected survival count never exceeds the historical one at any threshold."""
    both = [(p.historical, p.selected) for p in pairs if p.historical is not None and p.selected is not None]
    for t in sorted({v for pair in both for v in pair}):
        if sum(s > t for _, s in both) > sum(h > t for h, _ in both):
            return False
    return True
