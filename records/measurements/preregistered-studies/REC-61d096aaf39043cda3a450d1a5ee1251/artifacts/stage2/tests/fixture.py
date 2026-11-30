"""Synthetic world for stage2.py: a small genome, GENCODE v32 records, a genome witness, an AlphaMissense product, a crosswalk and a
Stage-1 plan built with revision 4's own locus_plan.choice_record. Every case of the F0 state precedence is represented.
Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV4 = "/tmp/claude-0/s1x/aq/rev4/GVC_shadow_comparison_v4"
GENOME_SCRIPT = os.path.join(HERE, "..", "..", "genome", "gvc_as_genome_bases.py")
STAGE2 = os.path.join(HERE, "..", "stage2.py")
sys.path.insert(0, REV4)
import locus_plan  # noqa: E402  (revision 4's planner: the producer of the choice records)

COMP = str.maketrans("ACGT", "TGCA")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_path(p):
    with open(p, "rb") as fh:
        return sha(fh.read())


def revcomp(s):
    return s.translate(COMP)[::-1]


# transcript models: id, chrom, strand, cds (genomic, ascending), sense, peptide, stop interval
P1, P2, P3, P5, P6, P7, P8, P9 = (f"ENST0000000000{i}.1" for i in (1, 2, 3, 5, 6, 7, 8, 9))
T2 = "ENST00000000002.3"
T3 = "ENST00000000003.2"


def build(d, extra=()):
    os.makedirs(d, exist_ok=True)
    g1 = list(("ACGT" * 100)[:400])
    g2 = list(("TTGCA" * 80)[:400])
    gm = list(("GATC" * 25)[:100])
    g1[100:109] = list("ATGAAACCC")          # P1 CDS 101-109
    g1[109:112] = list("TGA")                # P1 stop 110-112
    g1[250:259] = list("ATGTTTGGG")          # P5 CDS 251-259
    g1[259:262] = list("TAA")
    g1[49] = "N"                             # reference_missing probe at chr1:50
    g2[200:209] = list(revcomp("ATGAAACCC"))  # P2 CDS 201-209 on the minus strand
    g2[197:200] = list(revcomp("TGA"))       # P2 stop 198-200
    gm[9] = "A"
    genome = {"1": "".join(g1), "2": "".join(g2), "MT": "".join(gm)}
    fa = os.path.join(d, "genome.fa")
    with open(fa, "w", newline="\n") as fh:
        for n, s in genome.items():
            fh.write(f">{n} dna:chromosome synthetic\n")
            for i in range(0, len(s), 60):
                fh.write(s[i:i + 60] + "\n")
    # an independent .fai (CRLF, as measured on the owner's device)
    fai = fa + ".fai"
    off = 0
    lines = []
    with open(fa, "rb") as fh:
        data = fh.read()
    for n, s in genome.items():
        h = data.index(f">{n} ".encode(), off)
        start = data.index(b"\n", h) + 1
        lines.append(f"{n}\t{len(s)}\t{start}\t60\t61\r\n")
        off = start
    with open(fai, "w", newline="") as fh:
        fh.write("".join(lines))

    # observations: (split, id, chrom, pos, ref, alt, state, hits)
    def tgt(tx, strand="+"):
        return [("ENSG" + tx[4:], tx, strand)]
    O = [
        ("train", "o1", "1", 104, "A", "C", "chosen_target", tgt(P1)),          # bound (P7 row also at the allele)
        ("train", "o2", "1", 105, "C", "G", "chosen_target", tgt(P1)),          # reference_mismatch (genome A)
        ("train", "o3", "1", 50, "A", "G", "chosen_target", tgt(P1)),           # reference_missing (genome N)
        ("train", "o4", "1", 107, "C", "T", "chosen_target", tgt(P1)),          # no_source_row, historical default
        ("train", "o5", "1", 108, "C", "G", "chosen_target", tgt(P1)),          # no_source_row, historical observed_max (P7)
        ("train", "o6", "1", 106, "A", "T", "chosen_target", tgt(P1)),          # ambiguous_source_rows (two P1 rows)
        ("train", "o7", "1", 154, None, "A", "chosen_target", tgt(T3)),         # binding_refused crosswalk DIFFERS
        ("train", "o8", "1", 104, "A", "G", "chosen_target", tgt(P1)),          # bind RESIDUE_OFFSET
        ("train", "o9", "1", 109, "C", "A", "chosen_target", tgt(P1)),          # bind NOT_MISSENSE
        ("train", "o10", "1", 101, "A", "G", "chosen_target", tgt(P1)),         # bind INITIATION_CODON
        ("val", "o11", "2", 205, "T", "C", "chosen_target", tgt(T2, "-")),      # bound, minus strand, equivalent
        ("val", "o12", "MT", 10, "A", "G", "no_mane_cds_on_contig", []),         # literal MT: alias reaches chrM
        ("val", "o13", "1", 120, "AT", "A", "outside_snv", []),
        ("val", "o14", "1", 20, None, "A", "no_mane_cds", []),
        ("test", "o15", "1", 104, "A", "T", "ambiguous_mane_cds", tgt(P1) + tgt(P7)),
        ("test", "o16", "1", 254, "T", "C", "chosen_target", tgt(P5)),          # seal refusal (no translation)
        ("test", "o17", "1", 363, None, "C", "chosen_target", tgt("ENST00000000006.4")),  # crosswalk PROVENANCE_UNRESOLVED
        ("test", "o18", "1", 105, "A", "C", "chosen_target", tgt(P1)),          # row refusal (genome hg19)
        ("test", "o20", "1", 330, None, "T", "chosen_target", tgt(P9)),         # seal refusal (no v32 model)
    ]
    O = O + list(extra)
    obs = []
    for split, oid, c, p, ref, alt, st, hits in O:
        if ref is None:
            ref = genome[c][p - 1]
            if ref == alt:
                alt = "C" if ref != "C" else "G"
        obs.append((split, f"clinvar:{c}:{p}:{ref}:{alt}:{oid}", c, p, ref, alt, st, sorted(hits)))
    plan, ledger, manifest = [], [], []
    per = {}
    for i, (split, oid, c, p, ref, alt, st, hits) in enumerate(obs):
        rec = locus_plan.choice_record(["GRCh38", c, p, ref, alt], st, hits)
        plan.append(locus_plan.canonical(rec) + b"\n")
        k = per.get(split, 0)
        per[split] = k + 1
        ledger.append(json.dumps({"choice_digest": rec["choice_digest"], "observation_id": oid, "ordinal0": k,
                                  "plan_line": i, "split": split, "state": st}, sort_keys=True).encode() + b"\n")
        manifest.append(json.dumps({"alt": alt, "chrom": c, "observation_id": oid, "ordinal0": k, "pos": p, "ref": ref,
                                    "split": split}, sort_keys=True).encode() + b"\n")
    for name, lines in (("choice_plan.jsonl", plan), ("choice_ledger.jsonl", ledger),
                        ("observation_manifest.jsonl", manifest)):
        with open(os.path.join(d, name), "wb") as fh:
            fh.write(b"".join(lines))
    # positions + genome bases through the real producer
    pos = sorted({(c, p) for _, _, c, p, ref, alt, st, _ in obs if st not in ("outside_snv",)},
                 key=lambda x: (x[0], x[1]))
    with open(os.path.join(d, "positions.tsv"), "w", newline="\n") as fh:
        fh.write("contig\tpos\n" + "".join(f"{c}\t{p}\n" for c, p in pos))
    gb = os.path.join(d, "gbases")
    os.makedirs(gb)
    for tag in ("hash_start.json", "hash_end.json"):
        subprocess.run([sys.executable, "-I", GENOME_SCRIPT, "hash", fa, fai, os.path.join(gb, tag)], check=True,
                       capture_output=True)
    subprocess.run([sys.executable, "-I", GENOME_SCRIPT, "bases", fa, fai, os.path.join(d, "positions.tsv"),
                    os.path.join(gb, "out"), "1,2,MT"], check=True, capture_output=True)
    for f in os.listdir(os.path.join(gb, "out")):
        os.rename(os.path.join(gb, "out", f), os.path.join(gb, f))
    os.rmdir(os.path.join(gb, "out"))

    # AlphaMissense canonical product (scores in columns 9-10)
    def am(c, p, ref, alt, tx, pv, score, genome_tag="hg38", uni="P12345"):
        return f"{c}\t{p}\t{ref}\t{alt}\t{genome_tag}\t{uni}\t{tx}\t{pv}\t{score}\tlikely_benign\n"
    rows = [am("chr1", 5, "A", "C", P7, "K2Q", "0.1"),              # filler, no cohort allele
            am("chr1", 104, "A", "C", P1, "K2Q", "0.7"),            # o1 bound
            am("chr1", 104, "A", "C", P7, "K2Q", "0.9"),            # o1 historical maximum (another transcript)
            am("chr1", 108, "C", "G", P7, "P3A", "0.33"),           # o5
            am("chr1", 106, "A", "T", P1, "K2N", "0.5"),            # o6 duplicate 1 (a genuine 0.5)
            am("chr1", 106, "A", "T", P1, "K2N", "0.25"),           # o6 duplicate 2
            am("chr1", 154, genome["1"][153], [o for o in obs if o[1].endswith(":o7")][0][5], P3, "A5V", "0.6"),
            am("chr1", 104, "A", "G", P1, "K3E", "0.8"),            # o8 offset
            am("chr1", 109, "C", "A", P1, "P3H", "0.2"),            # o9 synonymous in truth
            am("chr1", 101, "A", "G", P1, "M1V", "0.95"),           # o10 initiation
            am("chr2", 205, "T", "C", P2, "K2R", "0.45"),           # o11 bound minus strand
            am("chrM", 10, "A", "G", P8, "T4A", "0.123"),           # o12 alias reachable
            am("chr1", 20, genome["1"][19], [o for o in obs if o[1].endswith(":o14")][0][5], P6, "A1C", "0.3"),
            am("chr1", 254, "T", "C", P5, "F2L", "0.66"),           # o16 seal refusal
            am("chr1", 363, genome["1"][362], [o for o in obs if o[1].endswith(":o17")][0][5], P6, "A9C", "0.4"),
            am("chr1", 105, "A", "C", P1, "K2T", "0.55", genome_tag="hg19"),  # o18 row refusal
            am("chr2", 1, "T", "G", P2, "K2R", "0.05"),             # filler
            am("chr1", 330, genome["1"][329], [o for o in obs if o[1].endswith(":o20")][0][5], P9, "A7T", "0.77")]
    with gzip.GzipFile(os.path.join(d, "AlphaMissense_hg38.tsv.gz"), "wb", mtime=0) as fh:
        fh.write(b"# Copyright synthetic\n#\n# Licensed for tests\n")
        fh.write(b"#CHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tam_pathogenicity\tam_class\n")
        fh.write("".join(rows).encode())
    # crosswalk
    cw = ["file\tpublisher_transcript\tgencode50_transcript\tstate\tannotation_quality\treasons\n",
          f"canonical\t{P1}\t{P1}\tAM_VERSION_EXACT\t-\t\n",
          f"canonical\t{P2}\t{T2}\tAM_SEQUENCE_CERTIFIED_EQUIVALENT\t-\t\n",
          f"canonical\t{P3}\t{T3}\tAM_VERSION_DIFFERS_NOT_EQUIVALENT\t-\t\n",
          f"canonical\t{P5}\t{P5}\tAM_VERSION_EXACT\t-\t\n",
          f"canonical\t{P6}\tENST00000000006.4\tAM_PROVENANCE_UNRESOLVED\t-\t\n",
          f"canonical\t{P7}\tENST00000000007.1\tAM_VERSION_EXACT\t-\t\n",
          f"canonical\t{P8}\t-\tAM_PROVENANCE_UNRESOLVED\t-\t\n",
          f"canonical\t{P9}\t{P9}\tAM_VERSION_EXACT\t-\t\n",
          f"isoform\t{P1}\t{P1}\tAM_VERSION_EXACT\t-\t\n"]
    with open(os.path.join(d, "partition.tsv"), "w", newline="\n") as fh:
        fh.write("".join(cw))
    # GENCODE v32 records
    def attrs(tx, extra=""):
        return f'gene_id "ENSG{tx[4:]}"; transcript_id "{tx}"; transcript_type "protein_coding";{extra}'
    gtf = []
    def model(chrom, strand, tx, cds, stop, start=None):
        lo = min(cds[0], stop[0]); hi = max(cds[1], stop[1])
        gtf.append(f"{chrom}\tT\ttranscript\t{lo}\t{hi}\t.\t{strand}\t.\t{attrs(tx)}\n")
        gtf.append(f"{chrom}\tT\tCDS\t{cds[0]}\t{cds[1]}\t.\t{strand}\t0\t{attrs(tx)}\n")
        gtf.append(f"{chrom}\tT\tstop_codon\t{stop[0]}\t{stop[1]}\t.\t{strand}\t0\t{attrs(tx)}\n")
        if start:
            gtf.append(f"{chrom}\tT\tstart_codon\t{start[0]}\t{start[1]}\t.\t{strand}\t0\t{attrs(tx)}\n")
    model("chr1", "+", P1, (101, 109), (110, 112), (101, 103))
    model("chr2", "-", P2, (201, 209), (198, 200), (207, 209))
    model("chr1", "+", P5, (251, 259), (260, 262), (251, 253))
    model("chr1", "+", P7, (101, 109), (110, 112))
    with gzip.open(os.path.join(d, "v32.gtf.gz"), "wt", newline="\n") as fh:
        fh.write("##synthetic\n" + "".join(gtf))
    with gzip.open(os.path.join(d, "v32_pc.fa.gz"), "wt", newline="\n") as fh:
        for tx, seq in ((P1, "ATGAAACCCTGA"), (P2, "ATGAAACCCTGA"), (P5, "ATGTTTGGGTAA"), (P7, "ATGAAACCCTGA")):
            fh.write(f">{tx}|ENSG{tx[4:]}|-|-|X|X|12|CDS:1-12|\n{seq}\n")
    with gzip.open(os.path.join(d, "v32_tr.fa.gz"), "wt", newline="\n") as fh:
        for tx, pep in ((P1, "MKP"), (P2, "MKP"), (P7, "MKP")):          # P5 has no translation
            fh.write(f">ENSP{tx[4:]}|{tx}|ENSG{tx[4:]}|-|-|X|X|3\n{pep}\n")
    with open(os.path.join(d, "segments.tsv"), "w", newline="\n") as fh:
        fh.write("release\ttranscript\tcds_segments\tsense_cds_sha256\nsynthetic\n")
    fasta_sha = sha_path(fa)
    wrows = "release\ttranscript\tchrom\tstrand\tsegments_sha256\textracted_sense_sha256\textracted_len\n"
    for tx, chrom, strand, segs, sense in ((P1, "chr1", "+", "101-109", "ATGAAACCC"), (P2, "chr2", "-", "201-209", "ATGAAACCC"),
                                            (P5, "chr1", "+", "251-259", "ATGTTTGGG"), (P7, "chr1", "+", "101-109", "ATGAAACCC")):
        wrows += f"v32\t{tx}\t{chrom}\t{strand}\t{sha(segs.encode())}\t{sha(sense.encode())}\t9\n"
    with open(os.path.join(d, "wit.tsv"), "w", newline="\n") as fh:
        fh.write(wrows)
    man = {"schema": "gvc.ah.genome-witness-rows/1", "compares_expected_digest": False, "genome_sha256": fasta_sha,
           "segments_tsv_sha256": sha_path(os.path.join(d, "segments.tsv")), "rows_tsv_sha256": sha(wrows.encode()), "rows": 4}
    with open(os.path.join(d, "wit.json"), "w") as fh:
        json.dump(man, fh)
    import importlib.util
    spec = importlib.util.spec_from_file_location("stage2_for_pins", STAGE2)
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    paths = {"choice_plan": "choice_plan.jsonl", "choice_ledger": "choice_ledger.jsonl",
             "observation_manifest": "observation_manifest.jsonl", "positions": "positions.tsv", "genome_bases_dir": "gbases",
             "alphamissense": "AlphaMissense_hg38.tsv.gz", "crosswalk": "partition.tsv", "v32_gtf": "v32.gtf.gz",
             "v32_pc_transcripts": "v32_pc.fa.gz", "v32_translations": "v32_tr.fa.gz", "canonical_segments": "segments.tsv",
             "canonical_witness_json": "wit.json", "canonical_witness_rows": "wit.tsv"}
    paths = {k: os.path.join(d, v) for k, v in paths.items()}
    paths["aj_package_dir"] = "/tmp/claude-0/s1x/aj/pkg"
    paths["adjudication"] = "/tmp/claude-0/s1x/an/a4/adjudication.py"
    pins = dict(s2.PRODUCTION_PINS)
    for k in ("choice_plan", "choice_ledger", "observation_manifest", "positions", "alphamissense", "crosswalk", "v32_gtf",
              "v32_pc_transcripts", "v32_translations", "canonical_segments", "canonical_witness_json",
              "canonical_witness_rows"):
        pins[k] = sha_path(paths[k])
    pins["fasta"] = fasta_sha
    pins["fai"] = sha_path(fai)
    pins["genome_bases_script"] = sha_path(GENOME_SCRIPT)
    pins["am_data_rows"] = len(rows)
    pins["observations"] = dict(per)
    cfg = {"paths": paths, "pins": pins, "f0_manifest_sha256": "0" * 64, "f0_tsr_sha256": "1" * 64,
           "stage1_receipt_sha256": "2" * 64}
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1, sort_keys=True)
    return cfg, obs, rows
