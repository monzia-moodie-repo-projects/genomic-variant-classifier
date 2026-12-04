"""Synthetic qualification of the T1 variant_summary adapter. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t1_adapter as A  # noqa: E402

COLS = ["#AlleleID", "Type", "Name", "GeneID", "GeneSymbol", "ClinicalSignificance", "Assembly", "ChromosomeAccession",
        "Chromosome", "Start", "Stop", "ReferenceAllele", "AlternateAllele", "ReviewStatus", "VariationID", "PositionVCF",
        "ReferenceAlleleVCF", "AlternateAlleleVCF"]


def row(aid, vid, asm="GRCh38", chrom="1", acc=None, start="100", ref="A", alt="G", pvcf=None, rv=None, av=None,
        name="NM_000.1(GENE):c.1A>G", sig="Pathogenic"):
    acc = A.ACCESSION.get(chrom, "na") if acc is None else acc
    pvcf = start if pvcf is None else pvcf
    rv = ref if rv is None else rv
    av = alt if av is None else av
    d = {"#AlleleID": aid, "Type": "single nucleotide variant", "Name": name, "GeneID": "1", "GeneSymbol": "G",
         "ClinicalSignificance": sig, "Assembly": asm, "ChromosomeAccession": acc, "Chromosome": chrom, "Start": start,
         "Stop": start, "ReferenceAllele": ref, "AlternateAllele": alt, "ReviewStatus": "x", "VariationID": vid,
         "PositionVCF": pvcf, "ReferenceAlleleVCF": rv, "AlternateAlleleVCF": av}
    return d


def write_archive(path, rows, cols=COLS, extra=b""):
    body = ("\t".join(cols) + "\n").encode()
    for r in rows:
        body += ("\t".join(r[c] for c in cols) + "\n").encode("utf-8")
    body += extra
    with gzip.GzipFile(path, "wb", mtime=0) as gz:
        gz.write(body)
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def run(tmp_path, rows, **kw):
    arc = tmp_path / "vs.txt.gz"
    sha, n = write_archive(arc, rows, **kw)
    return A.run(str(arc), sha, n, str(tmp_path / "out")), tmp_path / "out"


def alleles(out):
    lines = (out / "alleles.tsv").read_text().splitlines()[1:]
    return {tuple(l.split("\t")[:5]): l.split("\t")[5:] for l in lines}


def test_acceptance_cases_from_rulings(tmp_path):
    rows = [
        row("1", "10"),                                            # base allele
        row("2", "99"),                                            # same allele, new VariationID -> one allele, two rows
        row("3", "11", alt="T"),                                   # second ALT at the same coordinate -> its own allele
        row("1", "10"),                                            # duplicate source record -> denominator fixed
        row("4", "12", start="200", ref="C", alt="T", pvcf="200", rv="C", av="A"),   # conflicting complete triples
        row("5", "13", start="300", ref="G", alt="A", pvcf="-1", rv="na", av="na"),  # primary missing, legacy SNV
        row("6", "14", start="400", ref="na", alt="na", rv="A", av="G"),  # legacy na, primary SNV -> legacy_not_snv
        row("7", "15", chrom="MT", acc="NC_012920.1"),
        row("8", "16", chrom="Un", acc="na"),
        row("9", "17", acc="NC_000002.12"),                        # accession of another chromosome
        row("10", "18", acc="na", start="500"),                    # missing accession allowed and counted
        row("11", "19", asm="GRCh37"),
        row("12", "20", start="600", ref="AT", alt="A", rv="AT", av="A"),            # deletion: not an SNV
        row("13", "21", start="700", pvcf="na", ref="na", alt="na", rv="na", av="na"),  # missing placement
        row("14", "22", start="800", ref="A", alt="A", rv="A", av="A"),               # REF == ALT
        row("15", "23", start="900", name="non-ASCII é name"),               # clinical text never decoded
    ]
    rec, out = run(tmp_path, rows)
    d = rec["grch38_rows_by_disposition"]
    assert d == {"eligible_snv": 7, "conflicting_representation": 1, "primary_not_snv_legacy_snv": 1,
                 "missing_placement": 1, "not_snv": 2, "contig_mt_out_of_scope": 1, "contig_out_of_scope": 1,
                 "accession_incompatible": 1}
    assert rec["rows_by_assembly"] == {"GRCh37": 1, "GRCh38": 15}
    al = alleles(out)
    assert al[("GRCh38", "1", "100", "A", "G")][0] == "3"            # three rows (two IDs + a duplicate), one allele
    assert ("GRCh38", "1", "100", "A", "T") in al
    assert ("GRCh38", "1", "200", "C", "A") not in al               # the conflicting row leaves D
    assert ("GRCh38", "1", "300", "G", "A") not in al               # primary missing: not in D, in discrepancies
    assert rec["eligible_row_comparison"] == {"agree": 6, "legacy_not_snv": 1, "conflict": 1}
    assert rec["nuclear_rows_with_missing_accession"] == 1 and rec["distinct_eligible_alleles"] == 5
    disc = (out / "discrepancies.tsv").read_text().splitlines()
    assert len(disc) == 3 and any("200|C|A\t200|C|T" in l for l in disc)
    ledger = (out / "source_ledger.tsv").read_text().splitlines()
    assert len(ledger) == 1 + 15                                       # every GRCh38 row accounted, in order


def test_column_order_is_not_assumed(tmp_path):
    cols = list(reversed(COLS))
    cols.remove("#AlleleID")
    cols = ["#AlleleID"] + cols
    rec, out = run(tmp_path, [row("1", "10")], cols=cols)
    assert rec["distinct_eligible_alleles"] == 1


@pytest.mark.parametrize("mutate", ["missing", "duplicate"])
def test_header_contract_refuses_and_publishes_nothing(tmp_path, mutate):
    cols = [c for c in COLS if c != "PositionVCF"] if mutate == "missing" else COLS + ["VariationID"]
    rows = [dict(row("1", "10"), **({"VariationID": "10"} if mutate == "duplicate" else {}))]
    arc = tmp_path / "vs.txt.gz"
    sha, n = write_archive(arc, rows, cols=cols)
    with pytest.raises(A.Refused):
        A.run(str(arc), sha, n, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_field_count_mismatch_refuses(tmp_path):
    arc = tmp_path / "vs.txt.gz"
    sha, n = write_archive(arc, [row("1", "10")], extra=b"only\tthree\tfields\n")
    with pytest.raises(A.Refused, match="fields"):
        A.run(str(arc), sha, n, str(tmp_path / "out"))
    assert not (tmp_path / "out.partial").exists()


def test_pin_mismatch_refuses_before_publication(tmp_path):
    arc = tmp_path / "vs.txt.gz"
    sha, n = write_archive(arc, [row("1", "10")])
    with pytest.raises(A.Refused, match="not the T1-pinned edition"):
        A.run(str(arc), "0" * 64, n, str(tmp_path / "out"))
    with pytest.raises(A.Refused, match="not the T1-pinned edition"):
        A.run(str(arc), sha, n + 1, str(tmp_path / "out2"))
    assert not any(p.name.startswith("out") for p in tmp_path.iterdir())


def test_existing_output_is_refused(tmp_path):
    (tmp_path / "out").mkdir()
    arc = tmp_path / "vs.txt.gz"
    sha, n = write_archive(arc, [row("1", "10")])
    with pytest.raises(A.Refused, match="exists"):
        A.run(str(arc), sha, n, str(tmp_path / "out"))


def test_noncanonical_positions_are_not_snvs(tmp_path):
    rows = [row("1", "10", start="0100", pvcf="0100"), row("2", "11", start="0", pvcf="0"),
            row("3", "12", start="+5", pvcf="+5"), row("4", "13", ref="a", alt="g", rv="a", av="g")]
    rec, _ = run(tmp_path, rows)
    assert rec["distinct_eligible_alleles"] == 0 and rec["grch38_rows_by_disposition"]["not_snv"] == 4


MANE = os.environ.get("GVC_MANE_SUMMARY")


@pytest.mark.skipif(not MANE or not Path(MANE).is_file(), reason="pinned MANE v1.5 summary not available here")
def test_accession_table_equals_the_pinned_mane_summary():
    h = hashlib.sha256(Path(MANE).read_bytes()).hexdigest()
    assert h == "d10ace2720681a3b2e0eefd9da4f551274a6b4141ac9bfd6a2565dfb6e9ad55c"
    seen = set()
    with gzip.open(MANE, "rt", encoding="ascii") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        i = head.index("GRCh38_chr")
        for line in fh:
            acc = line.rstrip("\n").split("\t")[i]
            if acc.startswith("NC_0000"):
                seen.add(acc)
    assert seen == set(A.ACCESSION.values())


def test_packed_keys_round_trip_and_keep_the_published_order():
    import random
    rnd = random.Random(7)
    keys = {("GRCh38", rnd.choice(A.NUCLEAR), rnd.choice([1, 2, 9, 10, 99, 248_956_422, (1 << 40) - 1]),
             *rnd.sample("ACGT", 2)) for _ in range(5000)}
    assert all(A.unpack(A.pack(k)) == k for k in keys)
    assert sorted(keys, key=lambda k: (A.NUCLEAR.index(k[1]), k[2], k[3], k[4])) == [A.unpack(x) for x in sorted(map(A.pack, keys))]
    with pytest.raises(A.Refused, match="outside the packed key range"):
        A.pack(("GRCh38", "1", 1 << 40, "A", "C"))
