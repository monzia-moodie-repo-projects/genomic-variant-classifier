"""Score pass of study GVC-SHADOW-RUN15-0606 (the Run 15 feature shadow comparison). Author: Monzia Moodie. Delivery as.

The ONLY component of the study that opens score-bearing values. It refuses to open any of them until F1 verifies:
  1. F1 manifest bytes equal the digest given on the command line; F1 names THIS script's SHA-256, its configuration's SHA-256 and
     the Stage-2 receipt's SHA-256;
  2. the RFC 3161 (Request for Comments 3161) reply verifies against the nonce-bearing request AND against the F1 bytes under the
     pinned root, by the pinned freeze_anchor.py (OpenSSL ts -verify, twice).
Then, in this order, with every access logged in attempts.jsonl (append-only, one line per event, written before the access):
  3. the stored Run 15 column: only variant_id and alphamissense_score of each pinned metadata split (Arrow projection); native
     type double; every value finite in [0, 1] and exactly representable in binary32 (widening back reproduces the native bits),
     otherwise the adapter is withheld (refusal); joined to the sealed population by split, ordinal and variant_id;
  4. publisher values: the AM product is streamed and hashed; column 9 is parsed ONLY for the custody ordinals Stage 2 named
     (historical candidate rows and bound rows), after the row's 8 score-free fields are checked equal to the sealed extract;
     value = float64 parse rounded to binary32 (the historical parser's rule);
  5. bits filled into the sealed pre-score streams (observed_max = maximum over the arm's candidate rows; bound = its row);
     revision 4's verify_pairs.py is then run as a separate process on the manifest; sensitivity (A2) and the A4 retention report
     are computed; outputs and a receipt are written. Any failure leaves a failure record; nothing is deleted.
Usage: python3 -I score_pass.py CONFIG_JSON F1_MANIFEST F1_SHA256 F1_TSQ F1_TSQ_SHA256 F1_TSR F1_TSR_SHA256 DATA_ROOT OUT_PARENT
The configuration names every input by a path RELATIVE to DATA_ROOT and by its SHA-256, so F1's pins hold wherever it runs.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import os
import platform
import struct
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

STUDY = "GVC-SHADOW-RUN15-0606"
SPLITS = ("train", "val", "test")
ARMS = ("00", "10", "01", "11")
HALF = "0000003f"
F0_POPULATION = {"train": 1038974, "val": 146329, "test": 304711}
F0_ALIAS_CONTROL = {"train": 618, "val": 260, "test": 109}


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


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load(path, pin, name):
    require(sha_file(path) == pin, f"{name} is not the pinned bytes")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jline(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"


def f32_hex(v):
    return struct.pack("<f", v).hex()


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def exact(bits):
    return Fraction(struct.unpack("<f", bytes.fromhex(bits))[0])


class Log:
    def __init__(self, path):
        self.path = path

    def event(self, **kw):
        with open(self.path, "ab") as fh:
            fh.write(jline({"utc": now(), **kw}))
            fh.flush()
            os.fsync(fh.fileno())


def gz_jsonl(path):
    with gzip.open(path, "rb") as fh:
        for line in fh:
            yield json.loads(line)


def verify_f1(cfg, f1, f1_sha, tsq, tsq_sha, tsr, tsr_sha, me, cfg_sha):
    data = open(f1, "rb").read()
    require(hashlib.sha256(data).hexdigest() == f1_sha.lower() and len(f1_sha) == 64, "F1 bytes differ from the given digest")
    m = json.loads(data)
    require(m.get("study") == STUDY and m.get("freeze") == "F1", "not this study's F1")
    sr = m["score_reader"]
    require(sr["script_sha256"] == me, "F1 does not name this score reader")
    require(sr["config_sha256"] == cfg_sha, "F1 does not name this configuration")
    require(m["stage2"]["receipt_sha256"] == cfg["pins"]["stage2_receipt"], "F1 does not name this Stage-2 receipt")
    require(m["f0"]["manifest_sha256"] == cfg["pins"]["f0_manifest"] and m["f0"]["tsr_sha256"] == cfg["pins"]["f0_tsr"],
            "F1 does not commit to the verified F0 reply")
    require(sha_file(tsr) == tsr_sha.lower(), "F1 reply differs from the given digest")
    fa = load(cfg["paths"]["freeze_anchor"], cfg["pins"]["freeze_anchor"], "freeze_anchor")
    out = fa.verify(cfg["openssl"], Path(f1), f1_sha.lower(), Path(tsq), tsq_sha.lower(), Path(tsr),
                    Path(cfg["paths"]["tsa_root"]), cfg["pins"]["tsa_root"])
    return m, out


def run(cfg_path, f1, f1_sha, tsq, tsq_sha, tsr, tsr_sha, data_root, out_parent):
    t0 = time.time()
    me = sha_file(os.path.abspath(__file__))
    cfg_sha = sha_file(cfg_path)
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    Q = cfg["pins"]
    for v in cfg["layout"].values():
        require(not os.path.isabs(v) and ".." not in v.split("/"), f"layout path {v!r} must be relative and inside DATA_ROOT")
    P = {k: os.path.join(data_root, *v.split("/")) for k, v in cfg["layout"].items()}
    cfg["paths"] = P
    start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    os.makedirs(out_parent, exist_ok=True)
    log = Log(os.path.join(out_parent, "attempts.jsonl"))
    final = os.path.join(out_parent, f"score_pass_{start}")
    out = final + ".partial"
    os.makedirs(out)
    log.event(event="start", run=os.path.basename(final), script_sha256=me, config_sha256=cfg_sha, f1_sha256=f1_sha.lower(),
              data_root=os.path.abspath(data_root),
              python=platform.python_version())
    try:
        f1m, f1v = verify_f1(cfg, f1, f1_sha, tsq, tsq_sha, tsr, tsr_sha, me, cfg_sha)
        log.event(event="f1_verified", f1_sha256=f1_sha.lower(), f1_tsr_sha256=tsr_sha.lower())
        s2 = P["stage2_dir"]
        rp = os.path.join(s2, "stage2_receipt.json")
        require(sha_file(rp) == Q["stage2_receipt"], "Stage-2 receipt is not the pinned bytes")
        with open(rp, encoding="ascii") as fh:
            rec = json.load(fh)
        for k, v in rec["outputs"].items():
            require(sha_file(os.path.join(s2, v["file"])) == v["gz_sha256"], f"Stage-2 output {k} differs from its receipt")
        release = Q["alphamissense"]
        require(rec["config"]["pins"]["alphamissense"] == release, "AM product differs from Stage 2's")
        vp = load(P["verify_pairs"], Q["verify_pairs"], "verify_pairs")
        sens = load(P["sensitivity"], Q["sensitivity"], "sensitivity")
        # ---- named rows (score-free, from the sealed Stage-2 streams)
        need = {}
        for x in gz_jsonl(os.path.join(s2, "candidates.jsonl.gz")):
            for r in x["rows_10"]:
                need[int(r.split(":")[1]) - 1] = None
        for x in gz_jsonl(os.path.join(s2, "arm_01_prescore.jsonl.gz")):
            if x["physical_row"]:
                require(int(x["physical_row"].split(":")[1]) - 1 in need, "a bound row is not a historical candidate row")
        sealed = {}
        with gzip.open(os.path.join(s2, "am_extract.tsv.gz"), "rt", encoding="ascii") as fh:
            next(fh)
            for ln in fh:
                f = ln.rstrip("\n").split("\t")
                sealed[int(f[0])] = f[1:9]
        require(set(need) <= set(sealed), "a named row is missing from the sealed extract")
        # ---- 3. stored Run 15 column
        import pyarrow.parquet as pq
        stored = {}
        log.event(event="first_score_bearing_access", what="run15 metadata alphamissense_score",
                  files=[P[f"meta_{s}"] for s in SPLITS])
        for s in SPLITS:
            require(sha_file(P[f"meta_{s}"]) == Q[f"meta_{s}"], f"meta_{s} is not the pinned bytes")
            pf = pq.ParquetFile(P[f"meta_{s}"])
            typ = pf.schema_arrow.field("alphamissense_score").type
            require(str(typ) == "double", f"native type of the stored column is {typ}, not double")
            vals = []
            for b in pf.iter_batches(batch_size=131072, columns=["variant_id", "alphamissense_score"]):
                vals.extend(zip(b.column(0).to_pylist(), b.column(1).to_pylist()))
            stored[s] = vals
        widen = Counter()
        # ---- 4. publisher values for named rows only
        log.event(event="publisher_value_access", rows=len(need))
        hr = hashlib.sha256()
        n = 0
        with open(P["alphamissense"], "rb") as raw:
            class R:
                def read(self, k=-1):
                    b = raw.read(k)
                    hr.update(b)
                    return b
            with gzip.GzipFile(fileobj=R(), mode="rb") as gz:
                for line in gz:
                    if line[:1] == b"#":
                        continue
                    if n in need:
                        f = line.rstrip(b"\n").split(b"\t")
                        require(len(f) == 10 and [x.decode("ascii") for x in f[:8]] == sealed[n],
                                f"row {n}: score-free fields differ from the sealed extract")
                        v = float(f[8])
                        require(math.isfinite(v) and 0 <= v <= 1, f"row {n}: publisher value outside [0, 1]")
                        need[n] = f32_hex(f32(v))
                    n += 1
            for b in iter(lambda: raw.read(1 << 22), b""):
                hr.update(b)
        require(hr.hexdigest() == release and n == Q["am_data_rows"], "AM product differs from its pin")
        require(all(v is not None for v in need.values()), "a named row was not reached")
        rowbits = {f"{release}:{k + 1}": v for k, v in need.items()}
        # ---- 5. fill bits and write the five streams
        cand = {(x["split"], x["observation_id"]): x for x in gz_jsonl(os.path.join(s2, "candidates.jsonl.gz"))}
        names = ["population", *ARMS]
        fh = {k: open(os.path.join(out, f"{k}.jsonl"), "xb") for k in names}
        hs = {k: hashlib.sha256() for k in names}
        src = {"population": gz_jsonl(os.path.join(s2, "population_prescore.jsonl.gz"))}
        for a in ARMS:
            src[a] = gz_jsonl(os.path.join(s2, f"arm_{a}_prescore.jsonl.gz"))
        pairs = []
        identity = Counter()
        idx = {s: 0 for s in SPLITS}
        for o in src["population"]:
            cells = {a: next(src[a]) for a in ARMS}
            s = o["split"]
            vid, value = stored[s][idx[s]]
            require(o["ordinal0"] == idx[s] and vid == o["observation_id"], f"stored column does not join at {s}:{idx[s]}")
            idx[s] += 1
            require(value is not None and math.isfinite(value) and 0 <= value <= 1, f"stored value at {vid} outside [0, 1]")
            narrow = f32(value)
            require(struct.pack("<d", narrow) == struct.pack("<d", value), f"stored value at {vid} is not binary32-exact")
            widen["binary32_exact"] += 1
            o["stored"] = f32_hex(narrow)
            k = (s, o["observation_id"])
            for a in ARMS:
                c = cells[a]
                if c["state"] == "observed_max":
                    vals = [rowbits[r] for r in cand[k]["rows_" + ("00" if a == "00" else "10")]] if a in ("00", "10") else None
                    c["bits"] = max(vals, key=lambda b: struct.unpack("<f", bytes.fromhex(b))[0])
                elif c["state"] == "bound":
                    c["bits"] = rowbits[c["physical_row"]]
            if cells["01"]["state"] == "bound" and cells["00"]["state"] == "observed_max":
                rows00 = cand[k]["rows_00"]
                mx = max(exact(rowbits[r]) for r in rows00)
                maxers = [r for r in rows00 if exact(rowbits[r]) == mx]
                br = cells["01"]["physical_row"]
                identity["unique_maximizer" if maxers == [br] else "one_of_tied_maximizers" if br in maxers else
                         "lower_scoring_row"] += 1
            if o["raw_chrom"] != "MT":
                h = exact(cells["00"]["bits"]) if cells["00"]["state"] == "observed_max" else None
                sel = exact(cells["01"]["bits"]) if cells["01"]["state"] == "bound" else None
                pairs.append(sens.NuclearPair(h, sel, cells["01"]["state"]))
            for k2, obj in (("population", o), *((a, cells[a]) for a in ARMS)):
                b = jline(obj)
                fh[k2].write(b)
                hs[k2].update(b)
        for f in fh.values():
            f.close()
        require(idx == {s: len(stored[s]) for s in SPLITS}, "stored column has rows beyond the population")
        manifest = {"product": release, "streams": {k: {"path": f"{k}.jsonl", "sha256": hs[k].hexdigest()} for k in names}}
        mb = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("ascii")
        with open(os.path.join(out, "manifest.json"), "xb") as f:
            f.write(mb)
        # revision 4's verifier, in process with the pinned population and alias control, re-reading the written streams
        try:
            verifier = vp.audit(vp.read_rows(Path(out, "population.jsonl"), hs["population"].hexdigest()),
                                [vp.read_rows(Path(out, f"{a}.jsonl"), hs[a].hexdigest()) for a in ARMS], release,
                                Q["observations"], alias_control=Q["alias_control"])
        except ValueError as exc:
            raise Refused(f"revision 4's verifier refused: {exc}")
        frozen = Q["observations"] == F0_POPULATION and Q["alias_control"] == F0_ALIAS_CONTROL
        cli = None
        if frozen:                                        # the frozen runner exactly as shipped, as its own process
            r = subprocess.run([sys.executable, "-I", P["verify_pairs"], os.path.join(out, "manifest.json"),
                                hashlib.sha256(mb).hexdigest()], capture_output=True, text=True)
            require(r.returncode == 0, "revision 4's verifier (command line) refused: " + r.stderr.strip()[-600:])
            cli = json.loads(r.stdout)
            require(cli == verifier, "the verifier's command line and in-process results differ")
        log.event(event="verify_pairs", frozen_controls=frozen, command_line_run=cli is not None)
        summary = sens.summarize_nuclear(pairs)
        dominance = sens.paired_ecdf_dominates(pairs)
        require(dominance, "paired ECDF dominance failed")
        with open(os.path.join(s2, "censuses.json"), encoding="ascii") as fcen:
            a4 = json.load(fcen)["adjudication_a4"]

        def js(x):
            if isinstance(x, Fraction):
                return f"{x.numerator}/{x.denominator}"
            if isinstance(x, tuple):
                return [js(v) for v in x]
            if isinstance(x, dict):
                return {k: js(v) for k, v in x.items()}
            return x
        result = {"schema": "gvc.shadow.score-pass-results/1", "study": STUDY, "author": "Monzia Moodie",
                  "report_order": ["A4 nuclear evidence retention", "physical identity changes", "within-support substitution",
                                   "historical default-encoding effects (A1, A2)"],
                  "a4_retention": a4, "physical_identity_of_bound_rows_vs_historical_maximizers": dict(identity),
                  "verify_pairs": verifier, "a2_sensitivity": js(summary), "a2_paired_ecdf_dominance": dominance,
                  "stored_column": dict(widen), "frozen_controls": frozen}
        with open(os.path.join(out, "results.json"), "x", encoding="ascii") as f:
            f.write(json.dumps(result, indent=1, sort_keys=True) + "\n")
        receipt = {"schema": "gvc.shadow.score-pass-receipt/1", "study": STUDY, "author": "Monzia Moodie",
                   "f1_manifest_sha256": f1_sha.lower(), "f1_tsr_sha256": tsr_sha.lower(), "f1_verification": f1v,
                   "run_start_utc": start, "run_end_utc": now(), "seconds": round(time.time() - t0, 3),
                   "producer": {"script_sha256": me, "config_sha256": cfg_sha, "python": platform.python_version(),
                                "platform": platform.platform()},
                   "manifest_sha256": hashlib.sha256(mb).hexdigest(), "results_sha256": sha_file(os.path.join(out, "results.json")),
                   "streams": manifest["streams"], "status": "completed"}
        with open(os.path.join(out, "score_pass_receipt.json"), "x", encoding="ascii") as f:
            f.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        os.rename(out, final)
        log.event(event="completed", run=os.path.basename(final), receipt_sha256=sha_file(os.path.join(final,
                                                                                                         "score_pass_receipt.json")))
        return final, receipt, result
    except BaseException as exc:
        log.event(event="failed", run=os.path.basename(final), error=f"{type(exc).__name__}: {exc}"[:2000])
        raise


if __name__ == "__main__":
    if len(sys.argv) != 10:
        raise SystemExit(__doc__)
    try:
        d, rec, res = run(*sys.argv[1:])
    except Refused as e:
        raise SystemExit(f"REFUSED: {e}")
    print(json.dumps({"out": d, "seconds": rec["seconds"], "status": rec["status"]}, indent=1))
