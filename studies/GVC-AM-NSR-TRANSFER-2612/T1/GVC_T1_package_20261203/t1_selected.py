"""T1 molecular decision for every December allele of study GVC-AM-NSR-TRANSFER-2612: the frozen selector, the reference
verdict, score-free legacy allele support and the selected-arm state, decided by the PINNED Stage-2 producer. Author: Monzia
Moodie.

One changed axis (9262298a): the population. The measurement is the published one -- revision-4 locus_plan.py run from its
verified archive bytes (as Stage 1 ran it), and the pinned stage2.py (d7a52d4d...) functions phase_c (product scan; columns 9-10
never decoded), phase_d (the complete canonical crosswalk, every state kept for presence decisions), Binder (the one binding
authority) and selected_cell (the frozen state precedence). The genome-base receipts are checked by a STRONGER audit than the
frozen Stage 2 (9262298a section 1): one FASTA identity and metadata across every receipt, and driver-recorded instants proving
that the first hash finished before any extraction began and the last hash began after every extraction ended.

Flow (9262298a section 4; 403b48c9 section 3): S = alleles with >= 1 product row at the allele (score-free legacy allele
support; MT is out of scope, so the arm-00 and arm-10 row sets coincide); G = S with planner state chosen_target AND genome base
== REF; N = G with selected-arm state no_source_row. C (no_counterpart) is decided by the census implementations. The
all-input flow keeps every allele; the parent-comparable flow is S -> G -> N exactly as Stage 2 ordered it (support before the
reference verdict).
Usage: python3 -I t1_selected.py CONFIG_JSON OUT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone

SCHEMA = "gvc.transfer.selected/1"
DOMAIN = b"gvc.shadow.choice/1\x00"
PLANNER_MEMBER = "GVC_shadow_comparison_v4/locus_plan.py"
NUCLEAR = [str(i) for i in range(1, 23)] + ["X", "Y"]
BASES = ("A", "C", "G", "T")            # a single-character membership test; never a substring test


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


def sha_gz(p):
    """SHA-256 of a gzip file's decompressed bytes."""
    h = hashlib.sha256()
    with gzip.open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def instant(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    require(t.utcoffset() is not None and t.utcoffset().total_seconds() == 0, f"not a UTC instant: {s}")
    return t


def load_stage2(path, pin):
    require(sha_file(path) == pin, "stage2.py is not the pinned producer")
    spec = importlib.util.spec_from_file_location("stage2_pinned_t1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def iter_alleles(path):
    """December keys in the adapter's published order, streamed (about 4.5 million keys); strictly increasing order is
    checked, which also proves the keys distinct."""
    prev = None
    with open(path, encoding="ascii") as fh:
        require(fh.readline() == "assembly\tcontig\tpos\tref\talt\tsource_rows\tsource_ordinals\tflags\n", "alleles header")
        for ln in fh:
            f = ln.split("\t", 5)
            k = (f[0], f[1], int(f[2]), f[3], f[4])
            o = (NUCLEAR.index(k[1]), k[2], k[3], k[4])
            require(prev is None or o > prev, f"alleles.tsv is not strictly increasing at {k}")
            prev = o
            yield k


def read_alleles(path):
    return list(iter_alleles(path))


def write_positions(alleles, path):
    """The positions file the device step reads: header 'contig\\tpos', strictly increasing per contig. ALLELES is any
    iterable of keys; it is consumed once (sorted distinct positions are written without holding the keys)."""
    pos = sorted({(NUCLEAR.index(k[1]), k[2]) for k in alleles})
    with open(path, "x", encoding="ascii", newline="\n") as fh:
        fh.write("contig\tpos\n")
        for c, p in pos:
            fh.write(f"{NUCLEAR[c]}\t{p}\n")
    return sha_file(path)


def audit_genome(gdir, instants_path, pins, alleles):
    """Strengthened genome-base audit (9262298a s1): returns {contig: {pos: base}} or refuses."""
    with open(instants_path, encoding="ascii") as fh:
        inst = json.load(fh)
    hb, ha = inst["hash_before"], inst["hash_after"]
    docs = {}
    for role in ("hash_before", "hash_after"):
        with open(os.path.join(gdir, inst[role]["receipt"]), encoding="ascii") as fh:
            docs[role] = json.load(fh)
        d = docs[role]
        require(d["schema"] == "gvc.as.genome-hash-receipt/1" and d["fasta_sha256"] == pins["fasta"]
                and d["fai_sha256"] == pins["fai"] and d["script_sha256"] == pins["genome_bases_script"], f"{role}: identity")
    stat = docs["hash_before"]["fasta_stat_start"]
    bases, seen = {}, set()
    first_start, last_end = None, None
    for ex in inst["extractions"]:
        with open(os.path.join(gdir, ex["receipt"]), encoding="ascii") as fh:
            r = json.load(fh)
        require(r["schema"] == "gvc.as.genome-bases-receipt/1" and r["script_sha256"] == pins["genome_bases_script"]
                and r["fai_sha256"] == pins["fai"] and r["positions_sha256"] == pins["positions"], f"{ex['receipt']}: inputs")
        require(r["fasta_stat_start"] == r["fasta_stat_end"] == stat, f"{ex['receipt']}: FASTA metadata differs")
        s, e = instant(ex["start"]), instant(ex["end"])
        # the producer truncates utc_end to whole seconds; the driver records microseconds
        require(s.replace(microsecond=0) <= instant(r["utc_end"]) <= e, f"{ex['receipt']}: completion outside its driver window")
        first_start = s if first_start is None or s < first_start else first_start
        last_end = e if last_end is None or e > last_end else last_end
        for c in r["contigs"]:
            require(c["contig"] not in seen, f"contig {c['contig']} in two receipts")
            seen.add(c["contig"])
            with open(os.path.join(gdir, c["output"]), "rb") as fh:
                b = fh.read()
            require(hashlib.sha256(b).hexdigest() == c["output_sha256"], f"bases_{c['contig']} is not the receipted bytes")
            lines = b.decode("ascii").split("\n")
            require(lines[0] == "pos\tbase" and lines[-1] == "", f"bases_{c['contig']} framing")
            bases[c["contig"]] = {int(p): x for p, x in (ln.split("\t") for ln in lines[1:-1])}
            require(len(bases[c["contig"]]) == c["positions"], f"bases_{c['contig']} count")
    for role in ("hash_before", "hash_after"):
        require(docs[role]["fasta_stat_start"] == docs[role]["fasta_stat_end"] == stat, f"{role}: FASTA metadata differs")
        require(instant(inst[role]["start"]).replace(microsecond=0) <= instant(docs[role]["utc_end"]) <= instant(inst[role]["end"]),
                f"{role}: completion outside its driver window")
    require(first_start is not None, "no extraction receipt")
    require(instant(hb["end"]) < first_start, "the first hash did not finish before the first extraction began")
    require(last_end < instant(ha["start"]), "the last hash began before every extraction had ended")
    require(inst["hash_before"]["receipt"] != inst["hash_after"]["receipt"], "the same hash receipt supplied twice")
    for k in alleles:
        require(k[2] in bases.get(k[1], {}), f"no genome base for {k}")
    return bases


def run_planner(cfg, alleles_path, part):
    """The planner from the verified revision-4 archive bytes, exactly as Stage 1 ran it; every plan line is read back and
    checked (canonical form, recomputed choice digest, raw echo of its allele) without being kept."""
    P, Q = cfg["paths"], cfg["pins"]
    require(sha_file(P["revision4_zip"]) == Q["revision4_zip"], "planner archive is not revision 4")
    with zipfile.ZipFile(P["revision4_zip"]) as z:
        planner = z.read(PLANNER_MEMBER)
    require(hashlib.sha256(planner).hexdigest() == Q["planner"], "locus_plan.py differs from its pin")
    require(sha_file(P["gencode_v50_gtf"]) == Q["gencode_v50_gtf"], "annotation is not the pinned GENCODE v50 file")
    tsv = os.path.join(part, "planner_input.tsv")
    n_alleles = 0
    with open(tsv, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("assembly\tchrom\tpos\tref\talt\n")
        for k in iter_alleles(alleles_path):
            fh.write("\t".join(map(str, k)) + "\n")
            n_alleles += 1
    tsv_sha = sha_file(tsv)
    with tempfile.TemporaryDirectory() as d:
        pl = os.path.join(d, "locus_plan.py")
        with open(pl, "wb") as fh:
            fh.write(planner)
        res = subprocess.run([sys.executable, "-I", "-B", pl, P["gencode_v50_gtf"], tsv,
                              os.path.join(part, "choice_plan.jsonl"), tsv_sha], capture_output=True, text=True)
    require(res.returncode == 0, f"the planner failed: {res.stderr.strip()[-400:]}")
    rep = json.loads(res.stdout)
    require(rep["loci_sha256"] == tsv_sha and rep["rows"] == n_alleles, "planner report does not match its input")
    require(sha_file(os.path.join(part, "choice_plan.jsonl")) == rep["plan_sha256"], "plan differs from the planner digest")
    n = -1
    for n, (k, rec, line) in enumerate(plan_stream(alleles_path, os.path.join(part, "choice_plan.jsonl"), raw_lines=True)):
        require(canonical(rec) + b"\n" == line, f"plan line {n} is not canonical")
        body = {x: v for x, v in rec.items() if x != "choice_digest"}
        require(hashlib.sha256(DOMAIN + canonical(body)).hexdigest() == rec["choice_digest"], f"plan line {n} digest")
        require(rec["raw"] == list(k), f"plan line {n} does not echo its allele")
    require(n + 1 == n_alleles, "plan length")
    return rep, n_alleles


def plan_stream(alleles_path, plan_path, raw_lines=False):
    """(allele key, plan record[, raw line]) in lockstep; unequal lengths are refused."""
    with open(plan_path, "rb") as fp:
        for k, line in zip(iter_alleles(alleles_path), fp, strict=True):
            rec = json.loads(line)
            yield (k, rec, line) if raw_lines else (k, rec)


def run(cfg, out_dir):
    P, Q = cfg["paths"], cfg["pins"]
    final = os.path.abspath(out_dir)
    part = final + ".partial"
    require(not os.path.exists(final) and not os.path.exists(part), "output directory exists")
    require(sha_file(P["alleles"]) == Q["alleles"], "alleles.tsv is not the adapter output named in the configuration")
    require(sha_file(P["positions"]) == Q["positions"], "positions file is not the pinned bytes")
    os.makedirs(part)
    try:
        return _run(cfg, P["alleles"], part, final)
    except BaseException:
        for x in os.listdir(part):
            os.remove(os.path.join(part, x))
        os.rmdir(part)
        raise


def _run(cfg, alleles_path, part, final):
    P, Q = cfg["paths"], cfg["pins"]
    planner_report, n_alleles = run_planner(cfg, alleles_path, part)
    plan_path = os.path.join(part, "choice_plan.jsonl")
    bases = audit_genome(P["genome_bases_dir"], P["genome_instants"], Q, iter_alleles(alleles_path))
    s2 = load_stage2(P["stage2_py"], Q["stage2_py"])
    s2cfg = {"paths": {k: P[k] for k in ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations",
                                          "canonical_segments", "canonical_witness_json", "canonical_witness_rows",
                                          "aj_package_dir", "adjudication")},
             "pins": {k: Q[k] for k in ("alphamissense", "am_data_rows", "crosswalk", "v32_gtf", "v32_pc_transcripts",
                                         "v32_translations", "canonical_segments", "canonical_witness_json",
                                         "canonical_witness_rows", "aj_modules", "adjudication", "fasta")}}
    for k in ("alphamissense", "crosswalk"):
        require(sha_file(P[k]) == Q[k], f"{k} is not the pinned bytes")
    M, module_pins = s2.load_modules(s2cfg)

    def observations():
        """The Stage-2 observation tuple per December allele, rebuilt from the allele table and the plan on every pass
        (nothing about 4.5 million alleles is held)."""
        for i, (k, rec) in enumerate(plan_stream(alleles_path, plan_path)):
            target = tuple(rec["candidates"][0]) if rec["state"] == "chosen_target" else None
            yield ("D", i, ":".join(map(str, k)), k[1], k[2], k[3], k[4], rec["state"], target, rec["choice_digest"]), rec
    rows, am_census = s2.phase_c(s2cfg, (o for o, _ in observations()), M)
    p2, rev = s2.phase_d(s2cfg)
    for v in rows.values():
        for r in v:
            require(r[1][6] in p2, f"product transcript {r[1][6]} is not in the canonical crosswalk")
    binder = s2.Binder(s2cfg, M, {r[1][6] for v in rows.values() for r in v})
    release = Q["alphamissense"]
    flow = Counter()
    states = Counter()
    # the ledger is gzip-compressed (deterministic: mtime 0, level 6): at about 4.5 million alleles the plain text is about
    # 4 GB (measured 3.78 GB in the rehearsal), more than the workspace can spare beside the census
    raw_out = open(os.path.join(part, "decisions.jsonl.gz"), "xb")
    gz_out = gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_out, mtime=0)
    with io.TextIOWrapper(gz_out, encoding="ascii", newline="\n") as fh:
        for o, sel in observations():
            _, i, key, chrom, pos, ref, alt, state, target, digest = o
            allrows = rows.get(b"\t".join((s2.COHORT_TO_AM[chrom].encode(), str(pos).encode(), ref.encode(),
                                           alt.encode())), []) if state not in s2.NOT_SNV else []
            base = bases[chrom][pos]
            st, prow, reason, detail = s2.selected_cell("11", o, base, allrows, p2, rev, binder, release)
            require(st in s2.PRECEDENCE, f"state {st} outside the frozen precedence")
            support = bool(allrows)
            g = support and state == "chosen_target" and base == ref
            n = g and st == "no_source_row"
            flow["all"] += 1
            flow["S"] += support
            flow["G"] += g
            flow["N"] += n
            states[f"{st}|{reason}"] += 1
            fh.write(json.dumps({"key": key, "ordinal": i, "planner_state": state, "target": list(target) if target else None,
                                 "selection": {"annotation_sha256": sel["annotation_sha256"], "policy": sel["policy"],
                                               "candidates": sel["candidates"]},
                                 "choice_digest": digest, "genome_base": base, "reference": (
                                     "match" if base == ref else "missing" if base not in BASES else "mismatch"),
                                 "rows_at_allele": len(allrows),
                                 "allele_rows": [[f"{release}:{r[0] + 1}", r[1][6]] for r in allrows],
                                 "support": support, "in_G": g, "in_N": n, "state": st, "physical_row": prow,
                                 "reason": reason, "detail": detail}, sort_keys=True, separators=(",", ":")) + "\n")
    raw_out.close()
    require(flow["all"] == n_alleles, "decisions do not cover every allele")
    plan_plain_sha = sha_file(plan_path)
    with open(plan_path, "rb") as src, open(plan_path + ".gz", "xb") as dst:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=dst, mtime=0) as gz:
            for b in iter(lambda: src.read(1 << 22), b""):
                gz.write(b)
    require(sha_gz(plan_path + ".gz") == plan_plain_sha == planner_report["plan_sha256"], "compressed plan differs")
    os.remove(plan_path)
    receipt = {"schema": SCHEMA, "author": "Monzia Moodie", "alleles": n_alleles, "flow": dict(flow),
               "states": dict(sorted(states.items())), "planner": planner_report, "am": am_census,
               "binder": {"products_sealed": len(binder.products), "seal_refusals": len(binder.seal_refusals)},
               "aj_modules_measured": module_pins, "stage2_py": Q["stage2_py"],
               "outputs": {x: sha_file(os.path.join(part, x)) for x in ("planner_input.tsv", "choice_plan.jsonl.gz",
                                                                        "decisions.jsonl.gz")},
               "decompressed": {"choice_plan.jsonl": plan_plain_sha,
                                "decisions.jsonl": sha_gz(os.path.join(part, "decisions.jsonl.gz"))},
               "score_bearing_reads": {"am_columns_9_10_decoded": False}}
    require(flow["all"] >= flow["S"] >= flow["G"] >= flow["N"], "flow is not nested")
    with open(os.path.join(part, "selected_receipt.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    os.rename(part, final)
    return receipt


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="ascii") as fh:
        config = json.load(fh)
    try:
        print(json.dumps(run(config, sys.argv[2]), indent=1, sort_keys=True, default=str))
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
