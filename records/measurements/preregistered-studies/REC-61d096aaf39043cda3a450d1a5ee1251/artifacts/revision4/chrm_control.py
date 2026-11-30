"""Independent chrM control for the pinned GENCODE v50 annotation (revision 4, 2026-11-28, Monzia Moodie).
Imports nothing from the planner: its own gzip reader, its own attribute split. Positive control: the distinct chrM CDS transcripts
(13 expected: the 13 mitochondrially encoded proteins). Negative control: chrM CDS records whose tag list contains MANE_Select (0).
Usage: python chrm_control.py GTF.gz SHA256  -> JSON on stdout; exit 1 unless both controls hold."""
import gzip
import hashlib
import json
import sys


def attributes(field):
    out = []
    for part in field.strip().rstrip(";").split(";"):
        part = part.strip()
        if part:
            key, _, value = part.partition(" ")
            out.append((key, value.strip().strip('"')))
    return out


def census(path):
    tx, select, genes = set(), set(), set()
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if cols[0] != "chrM" or cols[2] != "CDS":
                continue
            attrs = attributes(cols[8])
            t = [v for k, v in attrs if k == "transcript_id"]
            g = [v for k, v in attrs if k == "gene_name"]
            if len(t) != 1 or len(g) != 1:
                raise ValueError("a chrM CDS record without exactly one transcript_id and gene_name")
            tx.add(t[0]); genes.add(g[0])
            if ("tag", "MANE_Select") in attrs:
                select.add(t[0])
    return {"chrM_cds_transcripts": len(tx), "chrM_cds_genes": sorted(genes), "chrM_mane_select_cds_transcripts": len(select)}


if __name__ == "__main__":
    path, pin = sys.argv[1], sys.argv[2]
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            sys.exit("annotation digest mismatch")
    result = census(path)
    result["annotation_sha256"] = pin
    result["controls_hold"] = result["chrM_cds_transcripts"] == 13 and result["chrM_mane_select_cds_transcripts"] == 0
    print(json.dumps(result, indent=1, sort_keys=True))
    sys.exit(0 if result["controls_hold"] else 1)
