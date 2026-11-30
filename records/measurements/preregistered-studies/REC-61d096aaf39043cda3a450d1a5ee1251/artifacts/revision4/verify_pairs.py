"""Compare independent keyed streams in manifest order; all files JSON Lines.
Scores are little-endian IEEE binary32 hex strings or null. No fit or imputation
is performed on scientific outputs. Historical projection alone uses 0.5.

Revision 3 (2026-11-28, Monzia Moodie; from the owner's revision 2): the structural state no_mane_cds_on_contig; the alias
control (00 -> 10 changed cells per split) is a preregistered GATE, so nothing is emitted when the historical control fails;
the interaction is split into its structural part (both selected arms unsupported, where it equals 00 - 10 by algebra) and
its informative part (at least one selected arm bound); within-support substitution is counted per alias setting.

Revision 4 (2026-11-28, Monzia Moodie; the owner's release checks of 2026-11-28): the measured zero support ceiling on literal MT
(GENCODE v50: 0 MANE_Select CDS on chrM) is enforced in BOTH selected arms -- each must carry no_mane_cds_on_contig or an earlier
disposition (outside_snv, assembly_out_of_scope), never a bound row and never a positional or downstream state; the row residual
R = I + m(x10 - x00) is counted (nonzero rows, absolute sum) and must be exactly zero.
"""
import argparse
import hashlib
import json
import re
import struct
from collections import Counter
from itertools import zip_longest
from pathlib import Path

HALF = "0000003f"
ARMS = ("00", "10", "01", "11")
PINS = re.compile(r"[0-9a-f]{64}\Z")
ROW = re.compile(r"[0-9a-f]{64}:[1-9][0-9]*\Z")
OBS = {"split", "ordinal0", "observation_id", "raw_chrom", "stored", "choice_digest"}
ARM = {"split", "ordinal0", "observation_id", "state", "bits", "physical_row", "choice_digest"}
MT_ALLOWED = {"no_mane_cds_on_contig", "outside_snv", "assembly_out_of_scope"}
PRE = {"outside_snv", "assembly_out_of_scope", "contig_out_of_scope", "no_mane_cds_on_contig", "no_mane_cds",
       "ambiguous_mane_cds"}
SELECTED = {"bound", "outside_snv", "assembly_out_of_scope", "contig_out_of_scope", "no_mane_cds_on_contig",
            "no_mane_cds", "ambiguous_mane_cds", "unreachable", "no_source_row",
            "ambiguous_source_rows", "binding_refused", "reference_mismatch", "reference_missing"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quanta(bits):
    require(isinstance(bits, str) and re.fullmatch("[0-9a-f]{8}", bits), "invalid f32 hex")
    value, = struct.unpack("<f", bytes.fromhex(bits))
    require(0 <= value <= 1, "score outside unit interval")
    numerator, denominator = value.as_integer_ratio()
    return numerator * ((1 << 149) // denominator)


def identity(row):
    return row["split"], row["ordinal0"], row["observation_id"]


def check_arm(row, selected, product):
    require(set(row) == ARM, "arm schema mismatch")
    state, bits, receipt, choice = (row[k] for k in ("state", "bits", "physical_row", "choice_digest"))
    if selected:
        require(isinstance(choice, str) and PINS.fullmatch(choice), "choice digest missing")
        require(state in SELECTED, "unknown selection state")
        if state == "bound":
            require(isinstance(receipt, str) and ROW.fullmatch(receipt)
                    and receipt.startswith(product + ":"), "wrong publisher row namespace")
        else:
            require(receipt is None, "unsupported row names a qualified source")
    else:
        require(state in {"observed_max", "default"}, "unknown historical state")
        require(receipt is None and choice is None, "legacy state asserts selected identity")
    if state in {"observed_max", "bound"}:
        return quanta(bits)
    require(bits is None, "unsupported cell carries a score")
    return quanta(HALF)


def audit(population, arms, product, expected_counts, alias_control=None):
    require(isinstance(product,str) and PINS.fullmatch(product), "invalid product")
    require(len(arms) == 4, "four arms required")
    by_split, splits = {}, Counter()
    seen = set()
    for rows in zip_longest(population, *arms):
        require(all(isinstance(r, dict) for r in rows), "stream length mismatch")
        obs, *cells = rows
        require(set(obs) == OBS, "observation schema mismatch")
        split, ordinal, ident = identity(obs)
        require(split in expected_counts and type(ordinal) is int and ordinal == splits[split],
                "ordinal mismatch")
        require(isinstance(ident,str) and ident and (split,ident) not in seen, "duplicate observation")
        seen.add((split,ident))
        for row in cells:
            require(type(row.get("ordinal0")) is int and identity(row) == identity(obs), "row substitution")
        splits[split] += 1
        c = by_split.setdefault(split, Counter())
        x = [check_arm(row, arm in {"01","11"}, product) for arm,row in zip(ARMS,cells)]
        encoded = [row["bits"] or HALF for row in cells]
        require(encoded[0] == obs["stored"], "historical bits differ")
        require(cells[2]["choice_digest"] == cells[3]["choice_digest"] == obs["choice_digest"],
                "alias or adapter changed sealed choice")
        if obs["raw_chrom"] != "MT":
            require(cells[0] == cells[1] and cells[2] == cells[3], "alias spillover")
        for a,b in [(0,2),(1,3)]:
            if cells[b]["state"] == "bound":
                require(cells[a]["state"] == "observed_max" and x[b] <= x[a],
                        "bound row exceeds reachable maximum or reachable set empty")
        if cells[2]["state"] in PRE or cells[3]["state"] in PRE:
            require(cells[2]["state"] == cells[3]["state"], "pre-lookup disposition changed")
        if cells[2]["state"] == "bound":
            require(cells[2] == cells[3], "alias lost or changed a previously bound row")
        if obs["raw_chrom"] == "MT":
            require(cells[0]["state"] == "default" and cells[2]["state"] != "bound",
                    "unexpected historical MT support")
            require(cells[2]["state"] in MT_ALLOWED and cells[3]["state"] in MT_ALLOWED,
                    "literal MT exceeds its zero support ceiling or lost its structural reason")
        for arm,cell in zip(ARMS,cells):
            c[arm+"."+cell["state"]] += 1
        for lo,hi in [(0,1),(0,2),(1,3),(2,3)]:
            pair = ARMS[lo]+"->"+ARMS[hi]
            c[pair+".bytes_changed"] += encoded[lo] != encoded[hi]
            c[pair+"."+cells[lo]["state"]+"->"+cells[hi]["state"]] += 1
        d = x[3]-x[1]-x[2]+x[0]
        residual = d + ((x[1] - x[0]) if obs["raw_chrom"] == "MT" else 0)
        c["residual_nonzero"] += residual != 0
        c["residual_abs_quanta_sum"] += abs(residual)
        require(residual == 0, "nonzero interaction residual")
        c["interaction_quanta_sum"] += d
        c["interaction_abs_quanta_sum"] += abs(d)
        c["interaction_"+("positive" if d>0 else "negative" if d<0 else "zero")] += 1
        # Structural part: neither selected arm is bound, so x01 == x11 == the 0.5 encoding and d == x00 - x10 by algebra;
        # it measures the alias change, not a selection effect. Informative part: at least one selected arm is bound.
        part = "structural" if "bound" not in (cells[2]["state"], cells[3]["state"]) else "informative"
        if part == "structural":
            require(d == x[0] - x[1], "structural interaction is not the negated alias change")
        c["interaction_"+part+"_n"] += 1
        c["interaction_"+part+"_quanta_sum"] += d
        c["interaction_"+part+"_abs_quanta_sum"] += abs(d)
        # Within-support substitution: the historical maximum and the selected row both observed at one alias setting.
        for a, b, tag in ((0, 2, "a0"), (1, 3, "a1")):
            if cells[a]["state"] == "observed_max" and cells[b]["state"] == "bound":
                c["within_support."+tag+".n"] += 1
                c["within_support."+tag+(".equal_bits" if encoded[a] == encoded[b] else ".lower")] += 1
                c["within_support."+tag+".quanta_shortfall_sum"] += x[a] - x[b]
            elif cells[a]["state"] == "observed_max":
                c["support_lost."+tag+"."+cells[b]["state"]] += 1
    require(dict(splits) == expected_counts, "split population drift")
    if alias_control is not None:
        seen_control = {s: by_split.get(s, Counter())["00->10.bytes_changed"] for s in alias_control}
        require(seen_control == alias_control, f"historical alias control failed: {seen_control} != {alias_control}")
    return {s: dict(c) for s,c in by_split.items()}


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read_rows(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            h.update(line)
            yield json.loads(line, object_pairs_hook=unique_fields)
    require(h.hexdigest() == expected, "stream digest mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("manifest_sha256")
    args = p.parse_args()
    data = args.manifest.read_bytes()
    require(hashlib.sha256(data).hexdigest() == args.manifest_sha256, "manifest digest mismatch")
    m = json.loads(data, object_pairs_hook=unique_fields)
    require(set(m) == {"product","streams"} and set(m["streams"]) == {"population",*ARMS},
            "manifest schema mismatch")
    def stream(name):
        item = m["streams"][name]
        return read_rows(args.manifest.parent / item["path"], item["sha256"])
    print(json.dumps(audit(stream("population"), [stream(k) for k in ARMS], m["product"],
                           {"train":1038974,"val":146329,"test":304711},
                           alias_control={"train":618,"val":260,"test":109}), sort_keys=True))


if __name__ == "__main__":
    main()
