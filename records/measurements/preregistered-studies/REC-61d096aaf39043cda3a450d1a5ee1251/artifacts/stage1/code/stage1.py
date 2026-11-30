"""Stage 1 of study GVC-SHADOW-RUN15-0606 (the Run 15 feature shadow comparison): the score-free locus plan, exactly as F0 prescribes.

F0 (SHA-256 f38420b2..., anchored 2026-11-29T05:46:54Z by FreeTSA, issue #88) fixes Stage 1:
  reads        only variant_id, chrom, pos, ref, alt of meta_{train,val,test}.parquet (Arrow column projection; nothing else decoded)
  row identity split + ordinal0 (0-based row order within the split file) + observation_id = variant_id
  planner      UTF-8 TSV, header assembly, chrom, pos, ref, alt; raw strings preserved; pos the canonical decimal of the int64;
               assembly the constant GRCh38; run by revision 4's locus_plan.py from the verified archive bytes
  joins        observation -> planner record by the five fields, multiplicity checked in both directions; each observation exactly once
  censuses     raw chrom spellings by split; dispositions by split and contig; observations and distinct normalized alleles;
               the ambiguous candidate sets (atlas)
  sealed in F1 observation manifest, planner TSV, choice ledger, censuses, exclusions
Nothing here opens a score-bearing column. Any departure from F0 stops the run with a message (nothing fails silently); a value that
cannot be represented in the planner's TSV (a null, or a TAB, CR or LF inside a field) is an exclusion with its reason; a nonpositive
position stops the run, because the planner's own rule for it is to refuse, and deciding otherwise needs a ruling.

Usage: python -I -B stage1.py F0_JSON SPLITS_DIR GTF REV4_ZIP OUT_DIR
Author: Monzia Moodie."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

F0_SHA256 = "f38420b2f78d443f2bb994525128bcc27cac18240c6c35d59dee1131010adb0d"
REV4_SHA256 = "4d7ada93b940878521710a821841f9a6cc65c5ebb013afe88979d4955600f484"
SPLITS = ("train", "val", "test")
FIVE = ["variant_id", "chrom", "pos", "ref", "alt"]
FIELDS = ["assembly", "chrom", "pos", "ref", "alt"]
ASSEMBLY = "GRCh38"
DOMAIN = b"gvc.shadow.choice/1\x00"
PLANNER_STATES = {"assembly_out_of_scope", "contig_out_of_scope", "outside_snv", "no_mane_cds_on_contig", "no_mane_cds",
                  "ambiguous_mane_cds", "chosen_target"}
EXPECTED_ROWS = {"train": 1038974, "val": 146329, "test": 304711}
EXPECTED_LITERAL_MT = {"train": 1171, "val": 363, "test": 198}
NUCLEAR = [str(i) for i in range(1, 23)] + ["X", "Y"]


def stop(msg):
    raise SystemExit(f"STAGE 1 STOPPED: {msg}")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    def check(x):
        if isinstance(x, float):
            stop("a float reached a canonical record")
        if isinstance(x, dict):
            for k, v in x.items():
                if not isinstance(k, str):
                    stop("a non-string key reached a canonical record")
                check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                check(v)
    check(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def main(f0_path, splits_dir, gtf, rev4_zip, out_dir):
    t_all = time.perf_counter()
    phases = {}
    run_start = now()
    out = Path(out_dir)
    out.mkdir(parents=False, exist_ok=False)          # a new folder per run; an earlier run is never overwritten

    # 0. Pins: F0 bytes, then every input F0 names, then the revision-4 archive and the planner's bytes inside it.
    t = time.perf_counter()
    f0_bytes = Path(f0_path).read_bytes()
    if hashlib.sha256(f0_bytes).hexdigest() != F0_SHA256 or len(f0_bytes) != 8753:
        stop("F0 is not the anchored manifest")
    f0 = json.loads(f0_bytes)
    meta_pins = f0["inputs"]["run15_june6_metadata"]
    gtf_pin = f0["inputs"]["gencode_v50_annotation_chr"]["sha256"]
    inputs = {}
    for s in SPLITS:
        p = Path(splits_dir) / f"meta_{s}.parquet"
        d = sha_file(p)
        if d != meta_pins[f"meta_{s}.parquet"]["sha256"]:
            stop(f"meta_{s}.parquet is not the pinned file")
        inputs[f"meta_{s}.parquet"] = {"sha256": d, "bytes": p.stat().st_size}
    if sha_file(gtf) != gtf_pin:
        stop("the annotation is not the pinned GENCODE v50 file")
    inputs["gencode.v50.annotation.gtf.gz"] = {"sha256": gtf_pin, "bytes": Path(gtf).stat().st_size}
    if sha_file(rev4_zip) != REV4_SHA256 or f0["candidate"]["archive_sha256"] != REV4_SHA256:
        stop("the planner archive is not revision 4")
    member = "GVC_shadow_comparison_v4/locus_plan.py"
    with zipfile.ZipFile(rev4_zip) as z:
        planner_bytes = z.read(member)
    if hashlib.sha256(planner_bytes).hexdigest() != f0["candidate"]["members"][member]:
        stop("locus_plan.py in the archive differs from F0's pin")
    inputs["revision4_archive"] = {"sha256": REV4_SHA256, "planner_member": member,
                                   "planner_sha256": f0["candidate"]["members"][member]}
    phases["0_pins_seconds"] = round(time.perf_counter() - t, 3)

    # 1. Arrow column projection: exactly the five columns, nothing else decoded.
    t = time.perf_counter()
    import pyarrow
    import pyarrow.parquet as pq
    obs = []                      # (split, ordinal0, variant_id, chrom, pos, ref, alt)
    for s in SPLITS:
        table = pq.read_table(Path(splits_dir) / f"meta_{s}.parquet", columns=FIVE, use_threads=False)
        if table.column_names != FIVE:
            stop(f"projection of {s} returned {table.column_names}")
        if table.num_rows != EXPECTED_ROWS[s] or table.num_rows != meta_pins[f"meta_{s}.parquet"]["rows"]:
            stop(f"{s} has {table.num_rows} rows")
        cols = {c: table.column(c).to_pylist() for c in FIVE}
        for i in range(table.num_rows):
            obs.append((s, i, cols["variant_id"][i], cols["chrom"][i], cols["pos"][i], cols["ref"][i], cols["alt"][i]))
        del table, cols
    phases["1_projection_seconds"] = round(time.perf_counter() - t, 3)

    # 2. Observation manifest (canonical JSON lines; nulls stay null), exclusions, and the planner TSV of distinct five-field rows.
    t = time.perf_counter()
    exclusions = []
    keys_in_order = {}            # five-field TSV row (as a tuple of strings) -> planner line number (0-based)
    obs_key = []                  # per observation: the TSV tuple or None (excluded)
    nonpositive = []
    for s, i, vid, chrom, pos, ref, alt in obs:
        reasons = [f"null_{n}" for n, v in zip(FIVE, (vid, chrom, pos, ref, alt)) if v is None]
        for n, v in (("chrom", chrom), ("ref", ref), ("alt", alt)):
            if isinstance(v, str) and any(c in v for c in "\t\r\n"):
                reasons.append(f"control_character_in_{n}")
        if pos is not None and pos < 1:
            nonpositive.append((s, i))
        if reasons:
            exclusions.append({"split": s, "ordinal0": i, "observation_id": vid, "reasons": reasons})
            obs_key.append(None)
            continue
        key = (ASSEMBLY, chrom, str(pos), ref, alt)
        if key not in keys_in_order:
            keys_in_order[key] = len(keys_in_order)
        obs_key.append(key)
    if nonpositive:
        stop(f"{len(nonpositive)} observation(s) have a nonpositive position (first {nonpositive[:3]}); a ruling is needed")
    with open(out / "observation_manifest.jsonl", "wb") as f:
        for s, i, vid, chrom, pos, ref, alt in obs:
            f.write(canonical({"split": s, "ordinal0": i, "observation_id": vid, "chrom": chrom, "pos": pos,
                               "ref": ref, "alt": alt}) + b"\n")
    with open(out / "planner_input.tsv", "wb") as f:
        f.write(("\t".join(FIELDS) + "\n").encode("utf-8"))
        for key in keys_in_order:
            f.write(("\t".join(key) + "\n").encode("utf-8"))
    (out / "exclusions.json").write_bytes(canonical({"exclusions": exclusions, "count": len(exclusions)}) + b"\n")
    phases["2_manifest_tsv_seconds"] = round(time.perf_counter() - t, 3)

    # 3. The planner, run from the archive's verified bytes in a fresh folder (isolated interpreter, no bytecode written).
    t = time.perf_counter()
    tsv_sha = sha_file(out / "planner_input.tsv")
    with tempfile.TemporaryDirectory() as d:
        planner = Path(d) / "locus_plan.py"
        planner.write_bytes(planner_bytes)
        res = subprocess.run([sys.executable, "-I", "-B", str(planner), str(gtf), str(out / "planner_input.tsv"),
                              str(out / "choice_plan.jsonl"), tsv_sha], capture_output=True, text=True)
    if res.returncode != 0:
        stop(f"the planner failed: {res.stderr.strip()[-500:]}")
    planner_report = json.loads(res.stdout)
    if planner_report["loci_sha256"] != tsv_sha or planner_report["rows"] != len(keys_in_order):
        stop("the planner's report does not match its input")
    if sha_file(out / "choice_plan.jsonl") != planner_report["plan_sha256"]:
        stop("the plan file differs from the planner's own digest")
    phases["3_planner_seconds"] = round(time.perf_counter() - t, 3)

    # 4. Read the plan back: one record per TSV row, in order; raw fields equal the TSV; every choice digest recomputed here.
    t = time.perf_counter()
    plan = []
    with open(out / "choice_plan.jsonl", "rb") as f:
        for n, line in enumerate(f):
            rec = json.loads(line)
            if canonical(rec) + b"\n" != line:
                stop(f"plan line {n} is not canonical JSON")
            body = {k: v for k, v in rec.items() if k != "choice_digest"}
            if hashlib.sha256(DOMAIN + canonical(body)).hexdigest() != rec["choice_digest"]:
                stop(f"plan line {n}: choice digest does not recompute")
            if rec["state"] not in PLANNER_STATES:
                stop(f"plan line {n}: state {rec['state']!r} outside the planner's vocabulary")
            plan.append(rec)
    if len(plan) != len(keys_in_order):
        stop("plan length differs from the TSV")
    for key, n in keys_in_order.items():
        raw = plan[n]["raw"]
        if [raw[0], raw[1], str(raw[2]), raw[3], raw[4]] != list(key) or type(raw[2]) is not int:
            stop(f"plan line {n} does not echo its TSV row")
    phases["4_plan_readback_seconds"] = round(time.perf_counter() - t, 3)

    # 5. Join both ways and write the choice ledger (one line per observation, in manifest order).
    t = time.perf_counter()
    if len(set(keys_in_order)) != len(keys_in_order):
        stop("planner keys are not unique")
    hits_per_key = Counter()
    with open(out / "choice_ledger.jsonl", "wb") as f:
        for (s, i, vid, *_), key in zip(obs, obs_key):
            if key is None:
                f.write(canonical({"split": s, "ordinal0": i, "observation_id": vid, "state": "excluded"}) + b"\n")
                continue
            n = keys_in_order[key]
            hits_per_key[n] += 1
            f.write(canonical({"split": s, "ordinal0": i, "observation_id": vid, "plan_line": n,
                               "state": plan[n]["state"], "choice_digest": plan[n]["choice_digest"]}) + b"\n")
    joined = sum(hits_per_key.values())
    if joined + len(exclusions) != len(obs):
        stop("an observation did not join exactly once")
    if len(hits_per_key) != len(plan):
        stop(f"{len(plan) - len(hits_per_key)} planner record(s) joined no observation")
    multiplicity = Counter(hits_per_key.values())
    phases["5_join_ledger_seconds"] = round(time.perf_counter() - t, 3)

    # 6. Censuses.
    t = time.perf_counter()
    spell = {s: Counter() for s in SPLITS}
    disp = {s: defaultdict(Counter) for s in SPLITS}
    alleles = {s: set() for s in SPLITS}
    alleles_all = set()
    ids = {s: Counter() for s in SPLITS}
    atlas = defaultdict(lambda: {"observations": Counter(), "alleles": set(), "positions": set()})
    from_planner = {raw: c for c in NUCLEAR for raw in (c, "chr" + c)}
    from_planner.update({"M": "MT", "chrM": "MT", "MT": "MT"})
    for (s, i, vid, chrom, pos, ref, alt), key in zip(obs, obs_key):
        spell[s][chrom if chrom is not None else "(null)"] += 1
        ids[s][vid] += 1
        if key is None:
            disp[s]["(excluded)"]["excluded"] += 1
            continue
        rec = plan[keys_in_order[key]]
        ctg = from_planner.get(chrom, f"unresolved:{chrom}")
        disp[s][ctg][rec["state"]] += 1
        norm = (ctg, pos, ref.upper() if ref.isascii() else ref, alt.upper() if alt.isascii() else alt)
        alleles[s].add(norm)
        alleles_all.add(norm)
        if rec["state"] == "ambiguous_mane_cds":
            cs = tuple(tuple(c) for c in rec["candidates"])
            atlas[cs]["observations"][s] += 1
            atlas[cs]["alleles"].add(norm)
            atlas[cs]["positions"].add((ctg, pos))
    literal_mt = {s: spell[s].get("MT", 0) for s in SPLITS}
    if literal_mt != EXPECTED_LITERAL_MT:
        stop(f"literal-MT exposure {literal_mt} differs from F0's control {EXPECTED_LITERAL_MT}")
    resolving_nuclear = {s: sum(n for sp, n in spell[s].items() if from_planner.get(sp) in NUCLEAR) for s in SPLITS}
    other = {s: {sp: n for sp, n in spell[s].items() if sp != "MT" and from_planner.get(sp) not in NUCLEAR} for s in SPLITS}
    nuclear_total = sum(resolving_nuclear.values())
    nuclear_denominator_holds = all(not v for v in other.values()) and nuclear_total == 1490014 - 1732
    dup_within = {s: sum(1 for v, n in ids[s].items() if n > 1) for s in SPLITS}
    all_ids = Counter()
    for s in SPLITS:
        all_ids.update(set(ids[s]))
    dup_across = sum(1 for v, n in all_ids.items() if n > 1)
    atlas_list = sorted(({"candidates": [list(c) for c in cs], "observations": dict(sorted(v["observations"].items())),
                          "observations_total": sum(v["observations"].values()), "distinct_alleles": len(v["alleles"]),
                          "distinct_positions": len(v["positions"])} for cs, v in atlas.items()),
                        key=lambda r: (-r["observations_total"], r["candidates"]))
    censuses = {
        "raw_chrom_spellings_by_split": {s: dict(sorted(spell[s].items())) for s in SPLITS},
        "literal_MT_by_split": literal_mt, "literal_MT_expected_F0": EXPECTED_LITERAL_MT,
        "resolving_to_1_22_X_Y_by_split": resolving_nuclear, "other_spellings_by_split": other,
        "nuclear_denominator": {"value": nuclear_total, "F0_expected": 1490014 - 1732, "holds": nuclear_denominator_holds},
        "dispositions_by_split_and_contig": {s: {c: dict(sorted(v.items())) for c, v in sorted(disp[s].items())} for s in SPLITS},
        "dispositions_total": dict(sorted(sum((Counter({st: n for st, n in v.items()}) for s in SPLITS for v in disp[s].values()),
                                              Counter()).items())),
        "observations_by_split": {s: EXPECTED_ROWS[s] for s in SPLITS}, "observations_total": len(obs),
        "distinct_normalized_alleles_by_split": {s: len(alleles[s]) for s in SPLITS},
        "distinct_normalized_alleles_total": len(alleles_all),
        "distinct_planner_rows": len(plan), "observations_per_planner_row": {str(k): v for k, v in sorted(multiplicity.items())},
        "observation_id_repeats_within_split": dup_within, "observation_ids_in_more_than_one_split": dup_across,
        "atlas": {"distinct_candidate_sets": len(atlas_list),
                  "observations": sum(r["observations_total"] for r in atlas_list), "sets": atlas_list},
    }
    (out / "censuses.json").write_bytes(canonical(censuses) + b"\n")
    phases["6_census_seconds"] = round(time.perf_counter() - t, 3)

    outputs = {n: {"sha256": sha_file(out / n), "bytes": (out / n).stat().st_size}
               for n in ("observation_manifest.jsonl", "planner_input.tsv", "choice_plan.jsonl", "choice_ledger.jsonl",
                         "censuses.json", "exclusions.json")}
    receipt = {"receipt": "gvc.shadow.stage1-receipt/1", "study": "GVC-SHADOW-RUN15-0606", "f0_manifest_sha256": F0_SHA256,
               "run_start_utc": run_start, "run_end_utc": now(), "phases": phases,
               "total_seconds": round(time.perf_counter() - t_all, 3),
               "producer": {"python": sys.version.split()[0], "pyarrow": pyarrow.__version__, "platform": platform.platform(),
                            "script_sha256": sha_file(__file__)},
               "reads": {"columns": FIVE, "files": [f"meta_{s}.parquet" for s in SPLITS],
                         "score_bearing_columns_opened": 0},
               "inputs": inputs, "planner_report": planner_report, "outputs": outputs,
               "counts": {"observations": len(obs), "exclusions": len(exclusions), "planner_rows": len(plan),
                          "joined_observations": joined},
               "controls": {"literal_MT_exposure_equals_F0": True, "rows_equal_F0": True,
                            "nuclear_denominator_holds": nuclear_denominator_holds},
               "result": "PASSED"}
    (out / "stage1_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "receipt_sha256": sha_file(out / "stage1_receipt.json"), "total_seconds": receipt["total_seconds"],
                      "counts": receipt["counts"], "nuclear_denominator_holds": nuclear_denominator_holds}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 6:
        stop("usage: stage1.py F0_JSON SPLITS_DIR GTF REV4_ZIP OUT_DIR")
    main(*sys.argv[1:])
