"""Optional R3 monthly panel of study GVC-AM-NSR-TRANSFER-2612, run separately from the T1 primary analysis. Author: Monzia
Moodie.

Ruling 49f93bc6 sections 2 and 4 (with 378f3a41: the July to November 2026 editions are NAMED in T1 and acquired only after the
T1 anchor; December is the terminal edition, the sealed T1 archive). The panel never reassigns a stratum and never changes a
primary estimand: it reports, for every eligible December key, when the key is first definitely present in the monthly
variant_summary editions and whether a reappearance is established, possible, or ruled out on the panel.

FROZEN POLICY
  grid       the declared months in order, ending with the terminal December edition; a month absent from the configuration is
             a missing edition.
  month      each present month is the output directory of t1_adapter.py run on that month's archive under the archive's
             own acquisition receipt (a July digest match establishes July identity only). The adapter receipt is pinned by
             SHA-256 in the configuration; alleles.tsv, source_ledger.tsv and discrepancies.tsv must be the bytes it names;
             the adapter publishes nothing unless its scan completed, so a published receipt is the scan-completion record.
  states     per December key and month: '+' the key is an eligible SNV of that month; '?' the month is missing, or the key
             is named by an unresolved representation of that month (a conflicting_representation or
             primary_not_snv_legacy_snv row, by its primary key or by its legacy triple when that is an eligible SNV);
             '-' otherwise (a qualified absence: complete scan under the qualified adapter, the key not named at all).
  outputs    panel.tsv (key, state string, first definite month, feasible first-presence months, reappearance status from
             t1_estimands.observed_history and panel_return_status), panel_ledger.json (per month: basename, archive digest
             and bytes, adapter receipt digest, parser schema and adapter code digest, eligibility accounting).
Usage: python3 -I t1_panel.py CONFIG_JSON OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1_estimands as E  # noqa: E402

SCHEMA = "gvc.transfer.panel/1"
ADAPTER_SCHEMA = "gvc.transfer.adapter/1"
UNRESOLVED = ("conflicting_representation", "primary_not_snv_legacy_snv")
BASES = ("A", "C", "G", "T")


class Refused(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise Refused(msg)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def legacy_key(contig: str, text: str):
    """The legacy triple 'Start|REF|ALT' of a discrepancy row as a key when it is an eligible SNV, else None."""
    pos, ref, alt = text.split("|")
    if not pos.isdigit() or str(int(pos)) != pos or int(pos) < 1 or ref not in BASES or alt not in BASES or ref == alt:
        return None
    return f"GRCh38:{contig}:{pos}:{ref}:{alt}"


def read_month(d: str, receipt_pin: str) -> dict:
    rpath = os.path.join(d, "adapter_receipt.json")
    require(sha_file(rpath) == receipt_pin, f"{rpath} is not the pinned adapter receipt")
    with open(rpath, encoding="ascii") as fh:
        rec = json.load(fh)
    require(rec["schema"] == ADAPTER_SCHEMA, f"{rpath}: parser schema {rec['schema']}")
    for name, digest in rec["outputs"].items():
        require(sha_file(os.path.join(d, name)) == digest, f"{d}/{name} is not the receipted bytes")
    eligible = set()
    with open(os.path.join(d, "alleles.tsv"), encoding="ascii") as fh:
        require(fh.readline() == "assembly\tcontig\tpos\tref\talt\tsource_rows\tsource_ordinals\tflags\n", "alleles header")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            eligible.add(":".join(f[:5]))
    unresolved, contig_of = set(), {}
    with open(os.path.join(d, "source_ledger.tsv"), encoding="ascii") as fh:
        require(fh.readline() == "ordinal\tallele_id\tvariation_id\tassembly\tdisposition\tcomparison\tkey\n", "ledger header")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if f[4] in UNRESOLVED:
                unresolved.add(f[6])
                contig_of[f[0]] = f[6].split(":")[1]
    with open(os.path.join(d, "discrepancies.tsv"), encoding="ascii") as fh:
        require(fh.readline() == "ordinal\tallele_id\tvariation_id\tdisposition\tprimary\tlegacy\n", "discrepancies header")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            require(f[0] in contig_of, f"discrepancy row {f[0]} is not an unresolved row of the source ledger")
            k = legacy_key(contig_of[f[0]], f[5])
            if k is not None:
                unresolved.add(k)
    return {"receipt": rec, "receipt_sha256": receipt_pin, "eligible": eligible, "unresolved": unresolved}


def run(cfg, out_dir):
    final = os.path.abspath(out_dir)
    part = final + ".partial"
    require(not os.path.exists(final) and not os.path.exists(part), "output directory exists")
    months = cfg["months"]
    require(len(months) >= 2 and len(set(months)) == len(months) and months == sorted(months), "month grid")
    require(sha_file(cfg["adapter_py"]) == cfg["pins"]["adapter_py"], "t1_adapter.py is not the pinned parser")
    data = {}
    for m in months:
        entry = cfg["editions"].get(m)
        data[m] = None if entry is None else read_month(entry["adapter_dir"], entry["adapter_receipt_sha256"])
    terminal = data[months[-1]]
    require(terminal is not None, "the terminal December edition is required")
    require(terminal["receipt"]["archive_sha256"] == cfg["pins"]["december_archive"], "terminal edition is not the T1 archive")
    os.makedirs(part)
    try:
        status_counts, first_counts = {}, {}
        with open(os.path.join(part, "panel.tsv"), "x", encoding="ascii", newline="\n") as fh:
            fh.write("key\tstates\tfirst_definite_month\tfeasible_first_months\treappearance\n")
            for k in sorted(terminal["eligible"]):
                states = "".join("?" if data[m] is None or k in data[m]["unresolved"] and k not in data[m]["eligible"]
                                 else "+" if k in data[m]["eligible"] else "-" for m in months)
                first, feasible = E.observed_history(states)
                ret = E.panel_return_status(states, months=len(months))
                status_counts[ret] = status_counts.get(ret, 0) + 1
                first_counts[months[first]] = first_counts.get(months[first], 0) + 1
                fh.write(f"{k}\t{states}\t{months[first]}\t{','.join(months[i] for i in feasible)}\t{ret}\n")
        ledger = {"schema": SCHEMA, "author": "Monzia Moodie", "months": months, "population": len(terminal["eligible"]),
                  "adapter_py": cfg["pins"]["adapter_py"],
                  "editions": {m: None if data[m] is None else {
                      "basename": os.path.basename(cfg["editions"][m]["archive_basename"]),
                      "archive_sha256": data[m]["receipt"]["archive_sha256"],
                      "archive_bytes": data[m]["receipt"]["archive_bytes"],
                      "adapter_receipt_sha256": data[m]["receipt_sha256"], "parser_schema": ADAPTER_SCHEMA,
                      "scan_completed": True, "distinct_eligible_alleles": data[m]["receipt"]["distinct_eligible_alleles"],
                      "grch38_rows_by_disposition": data[m]["receipt"]["grch38_rows_by_disposition"],
                      "unresolved_keys": len(data[m]["unresolved"])} for m in months},
                  "reappearance": dict(sorted(status_counts.items())), "first_definite_month": dict(sorted(first_counts.items())),
                  "outputs": {"panel.tsv": sha_file(os.path.join(part, "panel.tsv"))},
                  "note": "R3 never reassigns a stratum and never changes a primary estimand."}
        with open(os.path.join(part, "panel_ledger.json"), "x", encoding="ascii") as fh:
            fh.write(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    except BaseException:
        shutil.rmtree(part)
        raise
    os.rename(part, final)
    return ledger


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="ascii") as fh:
        config = json.load(fh)
    try:
        print(json.dumps(run(config, sys.argv[2]), indent=1, sort_keys=True))
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
