import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import locus_plan as lp


def seg(tx="ENST123.2", start=4, end=7, chrom="chr1", tag="MANE_Select"):
    return f'{chrom}\tx\tCDS\t{start}\t{end}\t.\t-\t0\tgene_id "ENSG1.2"; transcript_id "{tx}"; tag "{tag}";\n'


class Selection(unittest.TestCase):
    def choice(self, rows, pos=4, chrom="1"):
        return lp.decide(lp.build_index(rows), "GRCh38", chrom, pos, "C", "T")

    def test_boundaries_and_versions(self):
        for pos in (4, 7):
            self.assertEqual(self.choice([seg(), seg()], pos), ("chosen_target", [("ENSG1.2", "ENST123.2", "-")]))
        for pos in (3, 8):
            self.assertEqual(self.choice([seg()], pos), ("no_mane_cds", []))
        with self.assertRaises(ValueError):
            self.choice([seg("ENST123")])

    def test_ambiguous_order_invariant(self):
        rows = [seg(), seg("ENST456.3")]
        self.assertEqual(self.choice(rows), self.choice(rows[::-1]))
        self.assertEqual(self.choice(rows)[0], "ambiguous_mane_cds")

    def test_scope(self):
        rows = [seg(chrom="chrM"), seg(tag="MANE_Plus_Clinical")]
        for chrom in ("MT", "chrM", "M"):
            self.assertEqual(self.choice(rows, chrom=chrom)[0], "chosen_target")
        self.assertEqual(self.choice(rows, chrom="hchrM")[0], "contig_out_of_scope")
        # Revision 3: chr1 carries no MANE_Select CDS in this index, so the abstention is structural, not positional.
        self.assertEqual(self.choice(rows)[0], "no_mane_cds_on_contig")
        self.assertEqual(self.choice([seg(), seg(chrom="chrM")], pos=40)[0], "no_mane_cds")
        index = lp.build_index(rows)
        self.assertEqual(lp.decide(index, "GRCh37", "MT", 4, "A", "C")[0], "assembly_out_of_scope")
        self.assertEqual(lp.decide(index, "GRCh38", "MT", 4, "AA", "C")[0], "outside_snv")

    def test_publication(self):
        with tempfile.TemporaryDirectory() as root:
            gtf, src, out = (Path(root) / x for x in ("gtf.gz", "src.tsv", "plan"))
            gtf.write_bytes(gzip.compress(seg().encode()))
            header = "\t".join(lp.FIELDS)
            def run(body):
                src.write_text(body, encoding="utf-8")
                return lp.make_plan(gtf, src, out, hashlib.sha256(src.read_bytes()).hexdigest())
            with patch.object(lp, "V50", hashlib.sha256(gtf.read_bytes()).hexdigest()):
                for bad in (header+"\tscore\n", header+"\n", header+"\nGRCh38\t1\t4\tC\tT\nbad\n"):
                    with self.assertRaises(ValueError):
                        run(bad)
                    self.assertFalse(out.exists())
                good = header+"\nGRCh38\t1\t4\tC\tT\n"
                self.assertEqual(run(good)["plan_sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
                with self.assertRaises(FileExistsError):
                    run(good)
