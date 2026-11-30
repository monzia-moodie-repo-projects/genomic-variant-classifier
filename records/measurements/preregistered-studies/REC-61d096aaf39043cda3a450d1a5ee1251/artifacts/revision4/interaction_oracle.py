"""Independent per-observation structural check, downstream of native-precision replay.
values are exact integers in one common unit from the historic encoding.
'bound' names evidence-backed rows only; upstream must validate the receipts.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Selected:
    state: str
    encoded: int
    row: str | None

    def __post_init__(self):
        if type(self.encoded) is not int or not self.state:
            raise ValueError("invalid selected cell")
        if self.state == "bound":
            if not isinstance(self.row,str) or not self.row:
                raise ValueError("missing bound row")
        elif self.row is not None:
            raise ValueError("abstention names a bound row")


def check_row(raw_contig, legacy, alias, old_choice, new_choice, *,
              historical_half, mt_locus_eligible):
    # mt_locus_eligible means an otherwise well-formed in-scope allele that
    # reached the locus lookup; malformed input may receive an earlier refusal.
    if any(type(x) is not int for x in (legacy, alias, historical_half)):
        raise ValueError("exact integer units required")
    for cell in (old_choice,new_choice):
        if cell.state != "bound" and cell.encoded != historical_half:
            raise ValueError("wrong abstention encoding")
    mt = raw_contig == "MT"
    expected = legacy - alias if mt else 0
    if mt:
        if legacy != historical_half:
            raise ValueError("historical MT control failed")
        for cell in (old_choice,new_choice):
            if cell.state == "bound":
                raise ValueError("MT exceeds its zero support ceiling")
            if mt_locus_eligible and cell.state != "no_mane_cds_on_contig":
                raise ValueError("structural reason lost")
    elif alias != legacy:
        raise ValueError("alias spilled outside literal MT")
    if old_choice != new_choice:
        raise ValueError("alias changed selected disposition, value or physical identity")
    observed = new_choice.encoded - alias - old_choice.encoded + legacy
    if observed != expected:
        raise ValueError("nonzero residual")
    return expected
