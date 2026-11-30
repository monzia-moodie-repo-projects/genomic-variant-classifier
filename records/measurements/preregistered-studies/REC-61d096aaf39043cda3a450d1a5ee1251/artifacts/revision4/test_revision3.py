"""Tests of revision 3 (2026-11-28, Monzia Moodie): structural abstention, raw TSV preservation, the domain-separated choice
digest, the alias-control gate, the structural/informative interaction split and the within-support counts."""
import copy
import gzip
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import locus_plan as lp
from test_locus_plan import seg
from test_verifier import fixture, P
from verify_pairs import audit, HALF, quanta

REAL_GTF = Path(os.environ.get("GVC_V50_GTF", "/mnt/user-data/uploads/external/gencode/gencode.v50.annotation.gtf.gz"))


class Planner(unittest.TestCase):
    def plan(self, body, rows=None):
        root = Path(tempfile.mkdtemp())
        gtf, src, out = root / "a.gtf.gz", root / "loci.tsv", root / "plan"
        gtf.write_bytes(gzip.compress("".join(rows or [seg()]).encode()))
        src.write_bytes(body.encode("utf-8"))
        with patch.object(lp, "V50", hashlib.sha256(gtf.read_bytes()).hexdigest()):
            info = lp.make_plan(gtf, src, out, hashlib.sha256(src.read_bytes()).hexdigest())
        return info, [json.loads(l) for l in out.read_text().splitlines()]

    def test_raw_fields_never_rewritten_by_csv_quoting(self):
        head = "\t".join(lp.FIELDS) + "\n"
        info, recs = self.plan(head + 'GRCh38\t"1"\t4\tC\tT\n')
        self.assertEqual(recs[0]["raw"][1], '"1"')            # the quote characters survive ...
        self.assertEqual(recs[0]["state"], "contig_out_of_scope")  # ... and the spelling is refused, never unquoted

    def test_short_or_long_rows_refused(self):
        head = "\t".join(lp.FIELDS) + "\n"
        for bad in ("GRCh38\t1\t4\tC\n", "GRCh38\t1\t4\tC\tT\tx\n"):
            with self.assertRaises(ValueError):
                self.plan(head + bad)

    def test_choice_digest_is_domain_separated_and_complete(self):
        r1 = lp.choice_record(["GRCh38", "1", 4, "C", "T"], "chosen_target", [("ENSG1.2", "ENST123.2", "-")])
        body = {k: v for k, v in r1.items() if k != "choice_digest"}
        self.assertEqual(r1["choice_digest"], hashlib.sha256(lp.DOMAIN + lp.canonical(body)).hexdigest())
        self.assertNotEqual(r1["choice_digest"], hashlib.sha256(lp.canonical(body)).hexdigest())
        for field, value in (("raw", ["GRCh38", "chr1", 4, "C", "T"]), ("state", "no_mane_cds"),
                             ("candidates", []), ("policy", "x"), ("annotation_sha256", "0" * 64)):
            other = dict(body, **{field: value})
            self.assertNotEqual(hashlib.sha256(lp.DOMAIN + lp.canonical(other)).hexdigest(), r1["choice_digest"], field)
        with self.assertRaises(ValueError):
            lp.canonical({"a": 0.5})

    def test_structural_and_positional_abstention_differ(self):
        index = lp.build_index([seg()])
        self.assertEqual(lp.decide(index, "GRCh38", "MT", 4, "A", "G")[0], "no_mane_cds_on_contig")
        self.assertEqual(lp.decide(index, "GRCh38", "1", 40, "A", "G")[0], "no_mane_cds")

    @unittest.skipUnless(REAL_GTF.is_file(), "the pinned GENCODE v50 annotation is not present here")
    def test_pinned_v50_has_no_mitochondrial_mane_select_cds(self):
        with REAL_GTF.open("rb") as f:
            self.assertEqual(lp.digest(f), lp.V50)
        with gzip.open(REAL_GTF, "rt", encoding="utf-8") as lines:
            index = lp.build_index(lines)
        self.assertNotIn("MT", index)
        self.assertEqual(sorted(index, key=lambda c: (len(c), c)), [str(i) for i in range(1, 10)] + ["X", "Y"] + [str(i) for i in range(10, 23)])
        for raw in ("MT", "chrM", "M"):   # MT-ND1 CDS position 3307 (GRCh38 chrM 3307-4262)
            self.assertEqual(lp.decide(index, "GRCh38", raw, 3307, "A", "G")[0], "no_mane_cds_on_contig")


class Verifier(unittest.TestCase):
    def test_alias_control_gate(self):
        pop, arms = fixture()
        self.assertIn("test", audit(pop, arms, P, {"test": 1}, alias_control={"test": 1}))
        with self.assertRaises(ValueError):
            audit(*fixture(), P, {"test": 1}, alias_control={"test": 0})

    def test_structural_interaction_is_negated_alias_change(self):
        pop, arms = fixture()
        arms[3][0].update(state="no_mane_cds_on_contig", bits=None, physical_row=None)
        arms[2][0].update(state="no_mane_cds_on_contig")
        c = audit(pop, arms, P, {"test": 1})["test"]
        self.assertEqual(c["interaction_structural_n"], 1)
        self.assertEqual(c["interaction_structural_quanta_sum"], quanta(HALF) - quanta("0000403f"))
        self.assertNotIn("interaction_informative_n", c)

    def test_within_support_counts(self):
        pop, arms = fixture("1")
        c = audit(pop, arms, P, {"test": 1})["test"]
        self.assertEqual(c["within_support.a0.n"], 1)
        self.assertEqual(c["within_support.a0.lower"], 1)
        self.assertEqual(c["within_support.a0.quanta_shortfall_sum"], quanta("0000403f") - quanta("0000803e"))
        pop, arms = fixture("1")
        for k in (2, 3):
            arms[k][0]["bits"] = "0000403f"   # the selected row carries the maximum itself: equal bits, no shortfall
        c = audit(pop, arms, P, {"test": 1})["test"]
        self.assertEqual((c["within_support.a0.equal_bits"], c.get("within_support.a0.lower", 0)), (1, 0))
        self.assertEqual(c["within_support.a0.quanta_shortfall_sum"], 0)
        pop, arms = fixture("1")
        for k in (2, 3):
            arms[k][0].update(state="no_source_row", bits=None, physical_row=None)
        c = audit(pop, arms, P, {"test": 1})["test"]
        self.assertEqual(c["support_lost.a0.no_source_row"], 1)

    def test_structural_state_cannot_change_with_alias(self):
        pop, arms = fixture()
        arms[3][0]["state"] = "outside_snv"   # revision 4: both are allowed MT states, but they must agree
        with self.assertRaises(ValueError):
            audit(pop, arms, P, {"test": 1})


if __name__ == "__main__":
    unittest.main()
