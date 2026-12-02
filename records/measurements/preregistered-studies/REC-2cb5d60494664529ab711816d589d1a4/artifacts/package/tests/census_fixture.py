"""A synthetic world for the no_source_row census: Stage 2's own fixture (published with the study record), extended with
observations, product rows and crosswalk rows that reach every disposition of the frozen question order; Stage 2 is then
run on it so the census reads real Stage-2 outputs. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.dirname(HERE)
RECORD = "/tmp/claude-0/s1x/main764/records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251"
S2DIR = os.path.join(RECORD, "artifacts", "stage2")
sys.path.insert(0, os.path.join(S2DIR, "tests"))
import fixture  # noqa: E402  (Stage 2's published fixture)

P1, P7 = fixture.P1, fixture.P7
P10 = "ENST00000000010.1"


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def gz_raw_sha(p):
    with gzip.open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# (split, tag, chrom, pos, ref, alt, state, hits) -- the census cases; tags start with "x"
EXTRA = [
    ("train", "x1", "1", 104, "A", "C", "chosen_target", [("ENSG00000000099.1", "ENST00000000099.1", "+")]),  # no counterpart, other gene
    ("train", "x2", "1", 104, "A", "C", "chosen_target", [("ENSG00000000001.1", "ENST00000000098.1", "+")]),  # no counterpart, same gene
    ("val", "x3", "1", 106, "A", "G", "chosen_target", [("ENSG00000000001.1", P1, "+")]),       # allele absent at site, synonymous
    ("val", "x4", "1", 110, "T", "C", "chosen_target", [("ENSG00000000001.1", P1, "+")]),       # site absent, stop codon
    ("test", "x5", "1", 104, "A", "C", "chosen_target", [("ENSG00000000010.1", "ENST00000000010.1", "+")]),  # not in product
    ("test", "x6", "1", 104, "A", "T", "chosen_target", [("ENSG00000000001.1", P1, "+")]),      # allele absent, stop gained
    ("test", "x7", "1", 102, "T", "C", "chosen_target", [("ENSG00000000001.1", P1, "+")]),      # site absent, initiation codon
    ("test", "x8", "1", 254, "T", "A", "chosen_target", [("ENSG00000000005.1", fixture.P5, "+")]),  # unsealable counterpart
    ("test", "x9", "1", 20, None, "A", "chosen_target", [("ENSG00000000099.1", "ENST00000000099.1", "+")]),  # gene unresolved
]
EXTRA_ROWS = [("chr1", 106, "A", "G", P7, "K2R"), ("chr1", 110, "T", "C", P7, "M3R"), ("chr1", 104, "A", "T", P7, "K2N"),
              ("chr1", 102, "T", "C", P7, "M1T"), ("chr1", 254, "T", "A", P7, "F2I")]
EXPECT_POP = {"o5": ("site_absent_on_transcript", "missense"), "x1": ("no_counterpart", "other_gene_only"),
              "x2": ("no_counterpart", "same_gene_other_transcript"), "x3": ("allele_absent_at_site", "synonymous"),
              "x4": ("site_absent_on_transcript", "stop_codon"),
              "x5": ("transcript_absent_from_product", "-"), "x6": ("allele_absent_at_site", "stop_gained"),
              "x7": ("site_absent_on_transcript", "initiation_codon"), "x8": ("allele_absent_at_site", "unsealable"),
              "x9": ("no_counterpart", "gene_unresolved")}


def build(d, mutate_census_config=None):
    w = os.path.join(d, "w")
    cfg, obs, rows = fixture.build(w, extra=EXTRA)
    # extend the product (scores in columns 9-10 as in the publisher's layout) and the crosswalk, then re-pin
    am = cfg["paths"]["alphamissense"]
    with gzip.open(am, "rb") as fh:
        data = fh.read()
    add = "".join(f"{c}\t{p}\t{r}\t{a}\thg38\tP12345\t{t}\t{pv}\t0.5\tambiguous\n" for c, p, r, a, t, pv in EXTRA_ROWS)
    with gzip.GzipFile(am, "wb", mtime=0) as fh:
        fh.write(data + add.encode())
    cw = cfg["paths"]["crosswalk"]
    with open(cw, "a", newline="\n") as fh:
        fh.write(f"canonical\t{P10}\tENST00000000010.1\tAM_VERSION_EXACT\t-\t\n")
    cfg["pins"]["alphamissense"] = sha(am)
    cfg["pins"]["am_data_rows"] += len(EXTRA_ROWS)
    cfg["pins"]["crosswalk"] = sha(cw)
    s2cfg = os.path.join(w, "config.json")
    with open(s2cfg, "w") as fh:
        json.dump(cfg, fh, indent=1, sort_keys=True)
    os.makedirs(os.path.join(d, "s2"))
    r = subprocess.run([sys.executable, "-I", os.path.join(S2DIR, "stage2.py"), s2cfg, os.path.join(d, "s2")],
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stdout + r.stderr)
    out = json.loads(r.stdout)["out"]
    man = os.path.join(d, "observation_manifest.jsonl.gz")
    with open(cfg["paths"]["observation_manifest"], "rb") as src, gzip.GzipFile(man, "wb", mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    counts = {"POP": 0, "PC": 0, "NC": 0}
    adjudicated = {}
    with gzip.open(os.path.join(out, "adjudication.jsonl.gz"), "rb") as fh:
        for x in fh:
            a = json.loads(x)
            adjudicated[(a["split"], a["observation_id"])] = (a["disposition"], a["reason"])
            if (a["disposition"], a["reason"]) == ("conclusive_abstention", "no_source_row"):
                counts["POP"] += 1
            elif a["disposition"] == "bound":
                counts["PC"] += 1
    with gzip.open(os.path.join(out, "evidence.jsonl.gz"), "rb") as fh:
        for x in fh:
            e = json.loads(x)
            if (e["split"], e["observation_id"]) not in adjudicated and e["cells"]["01"]["state"] == "no_source_row" \
                    and e["rows_at_allele"] == 0:
                counts["NC"] += 1
    P = cfg["paths"]
    paths = {"stage2_py": os.path.join(S2DIR, "stage2.py"), "stage2_config": s2cfg,
             "stage2_receipt": os.path.join(out, "stage2_receipt.json"), "stage2_out": out, "observation_manifest": man,
             "adjudication_module": P["adjudication"],
             **{k: P[k] for k in ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations",
                                  "canonical_segments", "canonical_witness_json", "canonical_witness_rows", "aj_package_dir")}}
    pins = {"stage2_py": sha(paths["stage2_py"]), "stage2_config": sha(s2cfg), "stage2_receipt": sha(paths["stage2_receipt"]),
            "observation_manifest_gz": sha(man), "observation_manifest": gz_raw_sha(man),
            "am_data_rows": cfg["pins"]["am_data_rows"], "expected": counts,
            **{k: cfg["pins"][k] for k in ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations")}}
    for k in ("adjudication", "evidence"):
        p = os.path.join(out, f"{k}.jsonl.gz")
        pins[f"{k}_gz"], pins[k] = sha(p), gz_raw_sha(p)
    ccfg = {"paths": paths, "pins": pins}
    if mutate_census_config:
        mutate_census_config(ccfg)
    cpath = os.path.join(d, "census_config.json")
    with open(cpath, "w") as fh:
        json.dump(ccfg, fh, indent=1, sort_keys=True)
    return cpath, ccfg, counts


def run(script, cpath, out):
    return subprocess.run([sys.executable, "-I", os.path.join(CENSUS, script), cpath, out], capture_output=True, text=True)
