"""End-to-end T1 report on the synthetic world: selected -> census A/B -> pinned reconcile -> report, with the published
Stage-2 run over the same world as the historical replay witness. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import t1_census_a as CA  # noqa: E402
import t1_census_b as CB  # noqa: E402
import t1_report as R  # noqa: E402
import t1_selected as T  # noqa: E402
from test_t1_census import MULTISET, RECONCILE_D1, census_cfg  # noqa: E402
from test_t1_selected import STAGE2, pytestmark, world  # noqa: E402,F401


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gz(src, dst):
    data = Path(src).read_bytes()
    with gzip.GzipFile(dst, "wb", mtime=0) as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def test_report_end_to_end(tmp_path):
    sel_cfg, w, keys = world(tmp_path)
    T.run(sel_cfg, str(tmp_path / "sel"))
    cfg = census_cfg(sel_cfg, tmp_path / "sel" / "decisions.jsonl.gz")
    (tmp_path / "census.json").write_text(json.dumps(cfg))
    CA.run(cfg, str(tmp_path / "A"))
    assert CB.main(str(tmp_path / "census.json"), str(tmp_path / "B")) == 0
    rdir = tmp_path / "rec"; rdir.mkdir()
    shutil.copy(RECONCILE_D1, rdir / "reconcile.py"); shutil.copy(MULTISET, rdir / "record_multiset.py")
    subprocess.run([sys.executable, "-I", "-B", str(rdir / "reconcile.py"), str(tmp_path / "A" / "records_A.jsonl"),
                    str(tmp_path / "B" / "records_B.jsonl"), str(tmp_path / "result.json")], check=True, capture_output=True)
    # historical witness: the published Stage 2 run on the same world
    spec = importlib.util.spec_from_file_location("s2_hist", STAGE2)
    s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
    s2cfg = json.loads((w / "config.json").read_text())
    out, _, _ = s2.run(s2cfg, str(tmp_path / "s2"))
    ev_raw = gzip.open(Path(out) / "evidence.jsonl.gz").read()
    (tmp_path / "evidence.jsonl").write_bytes(ev_raw)
    ev_pin = gz(tmp_path / "evidence.jsonl", tmp_path / "evidence.jsonl.gz")
    plan_pin = gz(w / "choice_plan.jsonl", tmp_path / "plan.jsonl.gz")
    man_pin = gz(w / "observation_manifest.jsonl", tmp_path / "manifest.jsonl.gz")
    led_pin = gz(w / "choice_ledger.jsonl", tmp_path / "ledger.jsonl.gz")
    # a minimal November census on Run 15 chosen targets of the world (both have crosswalk counterparts)
    c0 = [{"population": "POP", "target_transcript": "ENST00000000001.1", "disposition": "site_absent_on_transcript"},
          {"population": "POP", "target_transcript": "ENST00000000003.2", "disposition": "allele_absent_at_site"},
          {"population": "PC", "target_transcript": "ENST00000000001.1", "disposition": "exact_row_present"}]
    (tmp_path / "c0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in c0))
    c0_pin = gz(tmp_path / "c0.jsonl", tmp_path / "c0.jsonl.gz")
    # membership: put every synthetic allele in a stratum (the replay stratum for keys that Run 15 observed)
    man = [json.loads(l) for l in (w / "observation_manifest.jsonl").read_text().splitlines()]
    hist_keys = {f"GRCh38:{m['chrom']}:{m['pos']}:{m['ref']}:{m['alt']}" for m in man}
    dec = [json.loads(l) for l in gzip.open(tmp_path / "sel" / "decisions.jsonl.gz", "rt").read().splitlines()]
    with open(tmp_path / "membership.tsv", "w", newline="\n") as fh:
        fh.write("assembly\tcontig\tpos\tref\talt\tin_B\tin_S\tstratum\tsplit_observations\tsplits\tpossible_member\n")
        for d in dec:
            a, c, p, r, x = d["key"].split(":")
            st = "split_replay" if d["key"] in hist_keys else "absent_from_both"
            fh.write(f"{a}\t{c}\t{p}\t{r}\t{x}\t1\t{int(st == 'split_replay')}\t{st}\t0\t-\t0\n")
    rc = {"paths": {"membership": str(tmp_path / "membership.tsv"), "decisions": str(tmp_path / "sel" / "decisions.jsonl.gz"),
                    "records": str(tmp_path / "A" / "records_A.jsonl"), "reconcile_result": str(tmp_path / "result.json"),
                    "crosswalk": sel_cfg["paths"]["crosswalk"], "c0_records": str(tmp_path / "c0.jsonl.gz"),
                    "stage1_plan": str(tmp_path / "plan.jsonl.gz"), "stage1_manifest": str(tmp_path / "manifest.jsonl.gz"),
                    "stage1_ledger": str(tmp_path / "ledger.jsonl.gz"),
                    "stage2_evidence": str(tmp_path / "evidence.jsonl.gz")},
          "pins": {"membership": sha(tmp_path / "membership.tsv"), "decisions": sha(tmp_path / "sel" / "decisions.jsonl.gz"),
                   "records": sha(tmp_path / "A" / "records_A.jsonl"), "reconcile_result": sha(tmp_path / "result.json"),
                   "crosswalk": sel_cfg["pins"]["crosswalk"], "c0_records": c0_pin, "stage1_plan": plan_pin,
                   "stage1_manifest": man_pin, "stage1_ledger": led_pin, "stage2_evidence": ev_pin,
                   "stage1_observations": len(man),
                   "stage1_plan_lines": len((w / "choice_plan.jsonl").read_text().splitlines())}}
    doc = R.build(rc)
    assert doc["findings_issued"] and doc["reconciliation_status"] == "closed"
    f = doc["flow"]["all"]["parent_comparable"]
    assert (f["N"], f["C"]) == (1, 0) and f["endpoints"]["no_counterpart_given_no_source"] == {
        "events": 0, "population": 1, "rate": "0/1"}
    assert f["endpoints"]["no_counterpart_given_support"]["population"] == f["S"]
    rp = doc["replay"]["counts"]
    # alleles Run 15 observed are compared; the synthetic v50 planner differs from Stage 1's by-fiat states for some,
    # and the replay reports those as witnessed selection disagreements rather than hiding them
    assert rp["selection_compared"] >= 1 and "stage2_compared" in rp
    bound = [x for x in doc["replay"]["disagreements"] if x["field"] == "stage2"]
    assert all(x["key"] != "GRCh38:1:104:A:C" for x in bound)                 # the bound allele replays exactly
    cw = doc["crosswalk"]["all"]
    assert cw["census_vs_reverse_crosswalk_disagreements"] == [] and cw["decomposition"]["passes"]
    assert doc["hypotheses"]["all"]["H1_exact_row_present"] == 0
    assert doc["sensitivity"]["all"]["equal_target_exact_range"]["range"] == ["0/1", "0/1"]


def stage1_trio(tmp):
    """A Stage-1 plan with one line per DISTINCT planner row and a ledger and manifest with one line per observation: two
    observations share plan line 0, the 'chr1' spelling of the same allele has its own line 1, one observation is excluded."""
    import pytest  # noqa: F401
    raws = [["GRCh38", "1", 104, "A", "C"], ["GRCh38", "chr1", 104, "A", "C"], ["GRCh38", "2", 7, "G", "T"]]
    plan = []
    for raw in raws:
        body = {"annotation_sha256": "a" * 64, "candidates": [["ENSG1.1", "ENST1.1", "+"]], "policy": "p", "raw": raw,
                "state": "chosen_target"}
        plan.append({**body, "choice_digest": hashlib.sha256(R.DOMAIN + R.canonical(body)).hexdigest()})
    obs = [("train", 0, "o1", "1", 104, "A", "C", 0), ("val", 0, "o2", "1", 104, "A", "C", 0),
           ("test", 0, "o3", "chr1", 104, "a", "c", None), ("test", 1, "o4", "chr1", 104, "A", "C", 1),
           ("train", 1, "o5", "2", 7, "G", "T", 2)]
    man, led = [], []
    for s, i, vid, c, p, r, a, line in obs:
        man.append({"split": s, "ordinal0": i, "observation_id": vid, "chrom": c, "pos": p, "ref": r if line is not None else None,
                    "alt": a})
        led.append({"split": s, "ordinal0": i, "observation_id": vid, "state": "excluded"} if line is None else
                   {"split": s, "ordinal0": i, "observation_id": vid, "plan_line": line, "state": plan[line]["state"],
                    "choice_digest": plan[line]["choice_digest"]})
    return plan, led, man


def lines(objs):
    return [(json.dumps(o, sort_keys=True, separators=(",", ":")) + "\n").encode() for o in objs]


def test_historical_index_joins_observations_to_plan_lines_through_the_ledger():
    plan, led, man = stage1_trio(None)
    targets, hist, counts = R.historical_index(lines(plan), lines(led), lines(man), {"GRCh38:1:104:A:C"})
    assert counts == {"observations": 5, "excluded": 1, "plan_lines": 3} and targets == {"ENST1.1"}
    got = sorted(o for o, _ in hist["GRCh38:1:104:A:C"])
    assert got == [("test", 1), ("train", 0), ("val", 0)]
    assert all(sel == ("a" * 64, "p", "chosen_target", (("ENSG1.1", "ENST1.1", "+"),)) for _, sel in hist["GRCh38:1:104:A:C"])


def test_historical_index_refuses_every_broken_join():
    import pytest
    plan, led, man = stage1_trio(None)
    with pytest.raises(ValueError):                                                   # unequal ledger and manifest
        R.historical_index(lines(plan), lines(led), lines(man + [man[0]]), {"GRCh38:1:104:A:C"})
    bad = [dict(x) for x in led]; bad[1]["observation_id"] = "other"
    with pytest.raises(R.Refused, match="name different observations"):
        R.historical_index(lines(plan), lines(bad), lines(man), {"GRCh38:1:104:A:C"})
    bad = [dict(x) for x in led]; bad[3]["plan_line"] = 0                              # o4 pointed at the '1' spelling
    with pytest.raises(R.Refused, match="does not echo the observation"):
        R.historical_index(lines(plan), lines(bad), lines(man), {"GRCh38:1:104:A:C"})
    bad = [dict(x) for x in led]; bad[0]["choice_digest"] = "0" * 64
    with pytest.raises(R.Refused, match="ledger and plan line 0 disagree"):
        R.historical_index(lines(plan), lines(bad), lines(man), {"GRCh38:1:104:A:C"})
    badp = [dict(x) for x in plan]; badp[0]["state"] = "no_mane_cds"
    with pytest.raises(R.Refused, match="plan line 0 digest"):
        R.historical_index(lines(badp), lines(led), lines(man), {"GRCh38:1:104:A:C"})


def test_the_manifest_pin_is_checked_even_though_the_plan_is_shorter(tmp_path):
    import pytest
    plan, led, man = stage1_trio(None)
    for name, objs in (("plan", plan), ("ledger", led), ("manifest", man)):
        (tmp_path / f"{name}.jsonl").write_bytes(b"".join(lines(objs)))
    pins = {n: sha(tmp_path / f"{n}.jsonl") for n in ("plan", "ledger", "manifest")}
    R.historical_index(R.gz_lines(str(tmp_path / "plan.jsonl"), pins["plan"]),
                       R.gz_lines(str(tmp_path / "ledger.jsonl"), pins["ledger"]),
                       R.gz_lines(str(tmp_path / "manifest.jsonl"), pins["manifest"]), set())
    for wrong in ("plan", "ledger", "manifest"):
        bad = dict(pins); bad[wrong] = "0" * 64
        with pytest.raises(R.Refused, match=f"{wrong}.jsonl is not the pinned"):
            R.historical_index(R.gz_lines(str(tmp_path / "plan.jsonl"), bad["plan"]),
                               R.gz_lines(str(tmp_path / "ledger.jsonl"), bad["ledger"]),
                               R.gz_lines(str(tmp_path / "manifest.jsonl"), bad["manifest"]), set())


def test_replay_compares_the_whole_selection_tuple_including_ambiguous_candidate_sets():
    amb = [["ENSG1.1", "ENST1.1", "+"], ["ENSG2.1", "ENST2.1", "-"]]
    one = [["ENSG1.1", "ENST1.1", "+"]]

    def plan(state, cands, ann="a" * 64):
        return {"annotation_sha256": ann, "policy": "p", "state": state, "candidates": cands}

    def decision(state, cands, ann="a" * 64):
        return {"planner_state": state, "target": cands[0] if state == "chosen_target" else None,
                "selection": {"annotation_sha256": ann, "policy": "p", "candidates": cands},
                "genome_base": "A", "support": True, "state": state, "reason": state, "physical_row": None}
    mem = {k: ("split_replay", False) for k in ("k_amb", "k_one", "k_ann", "k_set")}
    dec = {"k_amb": decision("ambiguous_mane_cds", amb), "k_one": decision("chosen_target", one),
           "k_ann": decision("chosen_target", one, ann="b" * 64), "k_set": decision("ambiguous_mane_cds", amb[:1] + amb[:1])}
    S = R.selection_tuple
    hist = {"k_amb": [(("train", 0), S(plan("ambiguous_mane_cds", amb)))], "k_one": [(("train", 1), S(plan("chosen_target", one)))],
            "k_ann": [(("train", 2), S(plan("chosen_target", one)))], "k_set": [(("train", 3), S(plan("ambiguous_mane_cds", amb)))]}
    rep = R.replay_section(mem, dec, hist, {})
    assert rep["counts"]["selection_compared"] == 4 and rep["counts"]["selection_disagrees"] == 2
    assert sorted(x["key"] for x in rep["disagreements"]) == ["k_ann", "k_set"]       # ambiguous agreement is not a disagreement
    assert rep["counts"]["no_stage2_witness"] == 4


def test_the_ledgers_are_read_together_and_must_name_the_same_allele_on_every_line(tmp_path):
    import pytest
    head = "assembly\tcontig\tpos\tref\talt\tin_B\tin_S\tstratum\tsplit_observations\tsplits\tpossible_member\n"
    d = [{"key": f"GRCh38:1:{p}:A:C", "ordinal": i, "planner_state": "no_mane_cds", "reference": "match", "state": "no_mane_cds",
          "support": False, "in_G": False, "in_N": False, "target": None, "genome_base": "A", "reason": "no_mane_cds",
          "physical_row": None, "selection": {"annotation_sha256": "a", "policy": "p", "candidates": []}}
         for i, p in enumerate((5, 9))]
    (tmp_path / "dec.jsonl").write_text("".join(json.dumps(x) + "\n" for x in d))
    for name, rows in (("ok", (5, 9)), ("swapped", (9, 5)), ("short", (5,))):
        (tmp_path / f"{name}.tsv").write_text(head + "".join(f"GRCh38\t1\t{p}\tA\tC\t0\t0\tabsent_from_both\t0\t-\t0\n" for p in rows))
    mem, dec, n_keys, replay = R.load_ledgers(str(tmp_path / "ok.tsv"), str(tmp_path / "dec.jsonl"))
    assert len(mem) == len(dec) == 2 and mem[1] == ("absent_from_both", False) and dec[1]["target"] is None
    assert dec[0]["planner_state"] == "no_mane_cds" and dec[0]["support"] is False and n_keys == {} and replay == {}
    with pytest.raises(R.Refused, match="line 0: membership names"):
        R.load_ledgers(str(tmp_path / "swapped.tsv"), str(tmp_path / "dec.jsonl"))
    with pytest.raises(ValueError):
        R.load_ledgers(str(tmp_path / "short.tsv"), str(tmp_path / "dec.jsonl"))
