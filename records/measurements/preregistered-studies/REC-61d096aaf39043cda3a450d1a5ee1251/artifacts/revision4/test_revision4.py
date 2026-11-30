"""Revision 4 (2026-11-28, Monzia Moodie): the owner's release checks run through the actual verifier, a golden choice body and
digest, and the independent interaction oracle cross-checked against the verifier on every allowed MT and nuclear case."""
import copy
import hashlib
import unittest
import locus_plan as lp
from interaction_oracle import Selected, check_row
from test_verifier import fixture, P, HIGH, LOW
from verify_pairs import audit, HALF, quanta

GOLDEN_BODY = (b'{"annotation_sha256":"83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453","candidates":'
               b'[["ENSG1.2","ENST123.2","-"]],"policy":"gvc.shadow.locus-mane-select-cds/3","raw":["GRCh38","chr1",4,"c","t"],'
               b'"state":"chosen_target"}')
GOLDEN_DIGEST = "1916d81d87fd4e10b6adba2dcd33ca20f807f58edefa38c5363d49de20db219a"   # computed independently with printf | sha256sum


def run(pop, arms):
    return audit(pop, arms, P, {"test": 1})["test"]


class ReleaseChecks(unittest.TestCase):
    def test_equal_but_wrong_bound_mt_rows_refused(self):
        pop, arms = fixture()
        for k in (2, 3):
            arms[k][0].update(state="bound", bits=HALF, physical_row=P + ":7")
        with self.assertRaises(ValueError):
            run(pop, arms)

    def test_bound_mt_in_arm_11_only_refused(self):
        pop, arms = fixture()
        arms[3][0].update(state="bound", bits=LOW, physical_row=P + ":7")
        arms[2][0]["state"] = "unreachable"
        with self.assertRaises(ValueError):
            run(pop, arms)

    def test_in_scope_mt_mislabeled_positional_refused(self):
        for state in ("no_mane_cds", "ambiguous_mane_cds", "unreachable", "no_source_row", "contig_out_of_scope"):
            pop, arms = fixture()
            for k in (2, 3):
                arms[k][0]["state"] = state
            with self.assertRaises(ValueError, msg=state):
                run(pop, arms)

    def test_malformed_mt_refused_earlier_is_accepted(self):
        pop, arms = fixture()
        for k in (2, 3):
            arms[k][0]["state"] = "outside_snv"
        arms[1][0].update(state="default", bits=None)   # the malformed allele never reached the publisher either
        c = run(pop, arms)
        self.assertEqual((c["residual_nonzero"], c["residual_abs_quanta_sum"]), (0, 0))

    def test_residual_counters_zero_on_valid_rows(self):
        for chrom in ("MT", "1"):
            c = run(*fixture(chrom))
            self.assertEqual((c["residual_nonzero"], c["residual_abs_quanta_sum"]), (0, 0), chrom)

    def test_off_mt_equal_bits_different_row_refused(self):
        pop, arms = fixture("1")
        arms[3][0]["physical_row"] = P + ":8"
        with self.assertRaises(ValueError):
            run(pop, arms)

    def test_golden_choice_digest(self):
        rec = lp.choice_record(["GRCh38", "chr1", 4, "c", "t"], "chosen_target", [("ENSG1.2", "ENST123.2", "-")])
        body = {k: v for k, v in rec.items() if k != "choice_digest"}
        self.assertEqual(lp.canonical(body), GOLDEN_BODY)
        self.assertEqual(rec["choice_digest"], GOLDEN_DIGEST)
        self.assertEqual(hashlib.sha256(lp.DOMAIN + GOLDEN_BODY).hexdigest(), GOLDEN_DIGEST)

    def test_oracle_agrees_with_verifier(self):
        half = quanta(HALF)
        # MT: structural abstention in both selected arms, alias recovered 0.75
        pop, arms = fixture()
        c = run(pop, arms)
        s = Selected("no_mane_cds_on_contig", half, None)
        self.assertEqual(check_row("MT", half, quanta(HIGH), s, s, historical_half=half, mt_locus_eligible=True),
                         c["interaction_quanta_sum"])
        # nuclear: both selected arms bound to one row
        c = run(*fixture("1"))
        b = Selected("bound", quanta(LOW), P + ":7")
        self.assertEqual(check_row("1", quanta(HIGH), quanta(HIGH), b, b, historical_half=half, mt_locus_eligible=False),
                         c["interaction_quanta_sum"])


if __name__ == "__main__":
    unittest.main()
