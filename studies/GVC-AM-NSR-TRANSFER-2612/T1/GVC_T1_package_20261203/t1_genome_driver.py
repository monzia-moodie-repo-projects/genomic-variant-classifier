"""Device-side driver of the T1 genome-base step (study GVC-AM-NSR-TRANSFER-2612). Author: Monzia Moodie.

Runs the PINNED reader gvc_as_genome_bases.py (f09f04e3...) exactly as Stage 2 did -- one FASTA hash, the base extractions,
one FASTA hash -- strictly one after another, and records the driver's own start and end instant of every run (UTC,
microseconds) in instants.json, which t1_selected.audit_genome requires (9262298a section 1: the first hash finished before
any extraction began; the last hash began after every extraction ended; each receipt's completion lies inside its driver
window). Nothing is run in parallel, and nothing is retried: a failing run stops the driver and leaves the partial folder for
inspection, never a published instants.json.
Usage: python3 -I t1_genome_driver.py READER READER_SHA256 FASTA FAI POSITIONS OUT_DIR CONTIG_GROUP [CONTIG_GROUP ...]
       (each CONTIG_GROUP is a comma-separated list such as 1,2,3; together the groups name every contig of POSITIONS once)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def contigs_of(positions):
    with open(positions, encoding="ascii") as fh:
        if fh.readline() != "contig\tpos\n":
            raise SystemExit("REFUSED: positions header")
        return {ln.split("\t", 1)[0] for ln in fh}


def main(reader, reader_sha, fasta, fai, positions, out_dir, groups):
    if sha_file(reader) != reader_sha:
        raise SystemExit("REFUSED: the genome reader is not the pinned script")
    named = [c for g in groups for c in g.split(",")]
    if len(named) != len(set(named)) or set(named) != contigs_of(positions):
        raise SystemExit("REFUSED: the contig groups must name every contig of the positions file exactly once")
    os.makedirs(out_dir)                                   # a fresh folder; the reader creates its outputs exclusively
    inst = {"driver": "t1_genome_driver.py", "driver_sha256": sha_file(os.path.abspath(__file__)), "reader_sha256": reader_sha,
            "extractions": []}

    def step(args):
        start = now()
        r = subprocess.run([sys.executable, "-I", "-B", reader, *args], capture_output=True, text=True)
        end = now()
        if r.returncode != 0:
            raise SystemExit(f"REFUSED: {args[0]} exited {r.returncode}: {r.stderr.strip()[-400:]}")
        return start, end
    s, e = step(["hash", fasta, fai, os.path.join(out_dir, "hash_before.json")])
    inst["hash_before"] = {"receipt": "hash_before.json", "start": s, "end": e}
    for g in groups:
        s, e = step(["bases", fasta, fai, positions, out_dir, g])
        inst["extractions"].append({"receipt": f"receipt_{'_'.join(g.split(','))}.json", "start": s, "end": e})
    s, e = step(["hash", fasta, fai, os.path.join(out_dir, "hash_after.json")])
    inst["hash_after"] = {"receipt": "hash_after.json", "start": s, "end": e}
    for ex in inst["extractions"]:
        if not os.path.exists(os.path.join(out_dir, ex["receipt"])):
            raise SystemExit(f"REFUSED: the reader did not write {ex['receipt']}")
    with open(os.path.join(out_dir, "instants.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(inst, indent=1, sort_keys=True) + "\n")
    print(json.dumps(inst, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 8:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:7], sys.argv[7:]))
