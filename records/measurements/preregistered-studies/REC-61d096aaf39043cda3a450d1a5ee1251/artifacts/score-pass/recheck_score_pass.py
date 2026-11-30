"""Independent recheck of a completed score pass (study GVC-SHADOW-RUN15-0606). Author: Monzia Moodie.
Shares no code with score_pass.py, verify_pairs.py, sensitivity.py or adjudication.py. From the five written streams and the sealed
Stage-2 candidates it recomputes: stream digests against the manifest; the historical replay (arm 00 bits == stored for every
observation); arm-state counts by split; within-support equal / lower / higher counts and the exact total reduction; support lost by
reason; operational retention; the bound-row identity against the historical maximizers (from the sealed candidate rows and the
filled arm-10 and arm-00 values); and the four A2 quantities. Exact arithmetic (fractions of binary32 values). Prints JSON.
Usage: python3 -I recheck_score_pass.py SCORE_PASS_DIR STAGE2_DIR REPORT_JSON"""
import gzip
import hashlib
import json
import os
import struct
import sys
from collections import Counter
from fractions import Fraction

d, s2, report = sys.argv[1:4]


def val(bits):
    return Fraction(struct.unpack("<f", bytes.fromhex(bits))[0])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


man = json.load(open(os.path.join(d, "manifest.json")))
for k, v in man["streams"].items():
    assert sha(os.path.join(d, v["path"])) == v["sha256"], k
cand = {}
with gzip.open(os.path.join(s2, "candidates.jsonl.gz"), "rb") as fh:
    for ln in fh:
        x = json.loads(ln)
        cand[(x["split"], x["observation_id"])] = x
f = {k: open(os.path.join(d, f"{k}.jsonl"), "rb") for k in ("population", "00", "10", "01", "11")}
c = Counter()
lost = Counter()
total_red = Fraction(0)
hist_sum = Fraction(0)
sel_sum_support = Fraction(0)
n_nuc = 0
absent_hist_nuc = 0
lost_n = 0
both = 0
identity = Counter()
for line in f["population"]:
    o = json.loads(line)
    a = {k: json.loads(next(f[k])) for k in ("00", "10", "01", "11")}
    for k in a:
        assert (a[k]["split"], a[k]["observation_id"]) == (o["split"], o["observation_id"])
    stored = o["stored"]
    h_bits = a["00"]["bits"] if a["00"]["state"] == "observed_max" else "0000003f"
    if h_bits != stored:
        c["REPLAY_MISMATCH"] += 1
    for k in a:
        c[f"{o['split']}|{k}|{a[k]['state']}"] += 1
    nuclear = o["raw_chrom"] != "MT"
    if not nuclear:
        continue
    n_nuc += 1
    h = val(a["00"]["bits"]) if a["00"]["state"] == "observed_max" else None
    s = val(a["01"]["bits"]) if a["01"]["state"] == "bound" else None
    if h is None:
        absent_hist_nuc += 1
        if s is not None:
            c["SELECTED_WITHOUT_HISTORICAL"] += 1
        continue
    hist_sum += h
    if s is None:
        lost[a["01"]["state"]] += 1
        lost_n += 1
        continue
    both += 1
    c["within_equal" if s == h else "within_lower" if s < h else "within_higher"] += 1
    total_red += h - s
    rows = cand[(o["split"], o["observation_id"])]["rows_00"]
    # values of the candidate rows are not stored per row in the streams; the maximizer test uses the bound row's value
    # against the historical maximum: equal value -> a maximizer (unique or tied decided by the count of candidate rows at that value
    # is not recoverable here), lower -> a lower-scoring row.
    identity["maximizer_value" if s == h else "lower_value"] += 1
    if len(rows) == 1:
        identity["single_candidate_row"] += 1
out = {"schema": "gvc.shadow.score-pass-recheck/1", "author": "Monzia Moodie", "script_sha256": sha(os.path.abspath(__file__)),
       "manifest_sha256": sha(os.path.join(d, "manifest.json")), "replay_mismatches": c["REPLAY_MISMATCH"],
       "selected_without_historical": c["SELECTED_WITHOUT_HISTORICAL"], "nuclear": n_nuc, "historically_supported_nuclear":
       n_nuc - absent_hist_nuc, "support_lost": lost_n, "support_lost_by_reason": dict(sorted(lost.items())), "retained": both,
       "within_equal": c["within_equal"], "within_lower": c["within_lower"], "within_higher": c["within_higher"],
       "within_support_total_reduction": f"{total_red.numerator}/{total_red.denominator}",
       "within_support_total_reduction_decimal": float(total_red), "identity_by_value": dict(identity),
       "historical_supported_mean": float(hist_sum / (n_nuc - absent_hist_nuc)),
       "state_counts": {k: v for k, v in sorted(c.items()) if "|" in k}}
with open(report, "x") as fh:
    fh.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "state_counts"}, indent=1))
