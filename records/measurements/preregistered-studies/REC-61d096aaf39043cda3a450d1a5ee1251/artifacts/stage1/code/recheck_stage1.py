"""Independent re-read of the Stage-1 files from disk (not stage1.py's memory): ledger <-> plan <-> manifest <-> TSV agree row by row,
and the state totals recompute. Usage: recheck_stage1.py OUT_DIR. Author: Monzia Moodie."""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
O = Path(sys.argv[1]); D = b"gvc.shadow.choice/1\x00"
plan = [json.loads(l) for l in open(O / "choice_plan.jsonl", "rb")]
tsv = open(O / "planner_input.tsv", encoding="utf-8").read().split("\n")
assert tsv[0] == "assembly\tchrom\tpos\tref\talt" and tsv[-1] == "" and len(tsv) - 2 == len(plan)
states = Counter(); seen = set(); n = 0
with open(O / "observation_manifest.jsonl", "rb") as fm, open(O / "choice_ledger.jsonl", "rb") as fl:
    for lm, ll in zip(fm, fl):
        m = json.loads(lm); l = json.loads(ll); n += 1
        assert (m["split"], m["ordinal0"], m["observation_id"]) == (l["split"], l["ordinal0"], l["observation_id"])
        p = plan[l["plan_line"]]
        assert p["raw"] == ["GRCh38", m["chrom"], m["pos"], m["ref"], m["alt"]]
        assert tsv[l["plan_line"] + 1] == "\t".join(["GRCh38", m["chrom"], str(m["pos"]), m["ref"], m["alt"]])
        assert l["state"] == p["state"] and l["choice_digest"] == p["choice_digest"]
        body = {k: v for k, v in p.items() if k != "choice_digest"}
        assert hashlib.sha256(D + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest() == p["choice_digest"]
        assert l["plan_line"] not in seen; seen.add(l["plan_line"]); states[l["state"]] += 1
    assert fm.read(1) == b"" and fl.read(1) == b""
cen = json.loads(open(O / "censuses.json").read())
assert dict(states) == cen["dispositions_total"], (dict(states), cen["dispositions_total"])
assert n == 1490014 and len(seen) == len(plan)
print(json.dumps({"recheck": "PASSED", "observations": n, "states": dict(sorted(states.items()))}))
