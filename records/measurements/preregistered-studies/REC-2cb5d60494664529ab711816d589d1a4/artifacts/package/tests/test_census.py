"""Tests of the no_source_row census (study GVC-AM-NSR-CENSUS-1130) on a synthetic world built and processed by the published
Stage-2 producer. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import census_fixture as F  # noqa: E402


def records(path):
    with open(path) as fh:
        return {r["observation_id"].rsplit(":", 1)[1]: r for r in map(json.loads, fh)}


class Census(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(dir=HERE)
        cls.addClassCleanup(shutil.rmtree, cls.d)            # runs even when this set-up fails part-way
        cls.cpath, cls.cfg, cls.counts = F.build(cls.d)
        cls.ra = F.run("census_stream.py", cls.cpath, os.path.join(cls.d, "A"))
        cls.rb = F.run("census_sql.py", cls.cpath, os.path.join(cls.d, "B"))
        if cls.ra.returncode or cls.rb.returncode:
            raise AssertionError(cls.ra.stdout + cls.ra.stderr + cls.rb.stdout + cls.rb.stderr)
        cls.A = records(os.path.join(cls.d, "A", "records_A.jsonl"))
        cls.B = records(os.path.join(cls.d, "B", "records_B.jsonl"))
        cls.result = os.path.join(cls.d, "result.json")
        cls.rr = subprocess.run([sys.executable, "-I", os.path.join(F.CENSUS, "reconcile.py"),
                                 os.path.join(cls.d, "A", "records_A.jsonl"), os.path.join(cls.d, "B", "records_B.jsonl"),
                                 cls.result], capture_output=True, text=True)

    def test_every_frozen_disposition_is_reached_by_both_implementations(self):
        for tag, (disp, reason) in F.EXPECT_POP.items():
            for name, R in (("A", self.A), ("B", self.B)):
                self.assertEqual(R[tag]["population"], "POP", (name, tag))
                self.assertEqual((R[tag]["disposition"], R[tag]["reason"]), (disp, reason), (name, tag))

    def test_implementations_agree_record_for_record(self):
        self.assertEqual(self.A, self.B)
        with open(os.path.join(self.d, "A", "records_A.jsonl"), "rb") as a, \
                open(os.path.join(self.d, "B", "records_B.jsonl"), "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_positive_controls_find_the_adjudicated_row_and_a_missense_consequence(self):
        for tag in ("o1", "o11"):
            for R in (self.A, self.B):
                r = R[tag]
                self.assertEqual((r["population"], r["disposition"]), ("PC", "exact_row_present"))
                self.assertEqual(r["exact_rows"], [r["adjudicated_row"]])
                self.assertEqual(list(r["consequence"].values()), ["missense"])

    def test_stable_identifier_fact(self):
        self.assertIs(self.A["x5"]["stable_id_in_crosswalk"], True)
        self.assertIs(self.A["x1"]["stable_id_in_crosswalk"], False)

    def test_negative_control(self):
        self.assertEqual((self.A["o4"]["population"], self.A["o4"]["disposition"]), ("NC", "no_rows_at_allele"))

    def test_reconciliation_closes(self):
        self.assertEqual(self.rr.returncode, 0, self.rr.stdout + self.rr.stderr)
        with open(self.result) as fh:
            doc = json.load(fh)
        self.assertEqual(doc["status"], "closed")
        self.assertEqual(doc["reconciliation"]["records_differing"], 0)
        self.assertTrue(doc["reconciliation"]["screen_equal"])
        self.assertEqual(doc["population"]["hypotheses"]["H3_missense_absent"], 1)       # o5: a missense absent on P1
        flow = doc["population"]["flow"]
        self.assertEqual([f["entrants"] for f in flow], [10, 7, 6, 3, 0])
        self.assertEqual(doc["population"]["units_of_analysis"]["allele"]["units"], 8)   # x1, x2 and x5 share chr1:104 A>C
        self.assertEqual(doc["population"]["units_of_analysis"]["allele"]["units_with_mixed_classes"], 1)

    def test_product_columns_8_to_10_are_never_decoded(self):
        for side in ("A", "B"):
            with open(os.path.join(self.d, side, f"receipt_{side}.json")) as fh:
                self.assertIs(json.load(fh)["am_columns_8_10_decoded"], False)


class Reconcile(unittest.TestCase):
    """The reconciliation sees exchanged reasons whose totals are equal, a changed disposition and a missing record."""

    def setUp(self):
        self.d = tempfile.mkdtemp(dir=HERE)
        base = {"schema": "gvc.census.nsr-record/1", "ordinal0": 0, "population": "POP", "allele": ["chr1", 1, "A", "C"],
                "counterparts": [], "consequence": {}, "exact_rows": [], "n_at_site": 0, "n_in_product": 0,
                "rows_at_allele": 1, "stable_id_in_crosswalk": False, "target_gene": "G", "target_transcript": "T"}
        self.a = [dict(base, split="train", observation_id="u1", disposition="allele_absent_at_site", reason="synonymous"),
                  dict(base, split="train", observation_id="u2", disposition="allele_absent_at_site", reason="stop_gained")]

    def tearDown(self):
        shutil.rmtree(self.d)

    def run_pair(self, b):
        pa, pb = os.path.join(self.d, "a.jsonl"), os.path.join(self.d, "b.jsonl")
        for p, recs in ((pa, self.a), (pb, b)):
            with open(p, "w") as fh:
                for r in recs:
                    fh.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
        out = os.path.join(self.d, f"r{len(os.listdir(self.d))}.json")
        subprocess.run([sys.executable, "-I", os.path.join(F.CENSUS, "reconcile.py"), pa, pb, out], capture_output=True)
        with open(out) as fh:
            return json.load(fh)["reconciliation"]

    def test_exchanged_reasons_with_equal_totals(self):
        b = [dict(self.a[0], reason="stop_gained"), dict(self.a[1], reason="synonymous")]
        rec = self.run_pair(b)
        self.assertEqual(rec["records_differing"], 2)
        self.assertFalse(rec["screen_equal"])
        self.assertTrue(rec["primary_reconciled"])          # the dispositions agree; the reasons are listed, never merged

    def test_changed_disposition_breaks_primary_reconciliation(self):
        rec = self.run_pair([self.a[0], dict(self.a[1], disposition="site_absent_on_transcript")])
        self.assertFalse(rec["primary_reconciled"])
        self.assertEqual(rec["sql_anti_joins"]["primary_A_not_B"], 1)

    def test_extra_record_in_B(self):
        rec = self.run_pair(self.a + [dict(self.a[0], observation_id="u3")])
        self.assertEqual((rec["sql_anti_joins"]["primary_A_not_B"], rec["sql_anti_joins"]["primary_B_not_A"]), (0, 1))
        self.assertFalse(rec["primary_reconciled"])

    def test_positive_control_naming_another_row_fails_the_controls(self):
        pc = dict(self.a[0], population="PC", disposition="exact_row_present", reason="-", exact_rows=["x:2"],
                  adjudicated_row="x:3", consequence={"T": "missense"})
        self.a = [pc]
        pa, pb = os.path.join(self.d, "a.jsonl"), os.path.join(self.d, "b.jsonl")
        for p in (pa, pb):
            with open(p, "w") as fh:
                fh.write(json.dumps(pc, sort_keys=True, separators=(",", ":")) + "\n")
        out = os.path.join(self.d, "pc.json")
        r = subprocess.run([sys.executable, "-I", os.path.join(F.CENSUS, "reconcile.py"), pa, pb, out], capture_output=True)
        self.assertEqual(r.returncode, 1)
        with open(out) as fh:
            doc = json.load(fh)
        self.assertEqual(doc["controls"]["PC_exact_rows_not_the_adjudicated_row"], 1)
        self.assertEqual(doc["status"], "not_closed")

    def test_missing_record(self):
        rec = self.run_pair([self.a[0]])
        self.assertEqual(rec["sql_anti_joins"]["full_A_not_B"], 1)
        self.assertFalse(rec["primary_reconciled"])


class NegativeControl(unittest.TestCase):
    def test_a_product_row_at_a_negative_control_allele_fails_the_census(self):
        # Stage 2 is made wrong after its run: x3 (rows at its allele on P7) loses its adjudication record and its evidence
        # says zero rows, so it enters the negative control; the census must find the product row there.
        d = tempfile.mkdtemp(dir=HERE)
        try:
            def tamper(c):
                out = c["paths"]["stage2_out"]
                for name, edit in (("adjudication", lambda r: None if r["observation_id"].endswith(":x3") else r),
                                   ("evidence", lambda r: dict(r, rows_at_allele=0) if r["observation_id"].endswith(":x3") else r)):
                    p = os.path.join(out, f"{name}.jsonl.gz")
                    with gzip.open(p, "rb") as fh:
                        rows = [edit(json.loads(x)) for x in fh]
                    with gzip.GzipFile(p, "wb", mtime=0) as fh:
                        fh.write(b"".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n"
                                          for r in rows if r is not None))
                    c["pins"][f"{name}_gz"], c["pins"][name] = F.sha(p), F.gz_raw_sha(p)
                rp = c["paths"]["stage2_receipt"]
                with open(rp) as fh:
                    rec = json.load(fh)
                for name in ("adjudication", "evidence"):
                    rec["outputs"][name].update({"gz_sha256": c["pins"][f"{name}_gz"], "decompressed_sha256": c["pins"][name]})
                with open(rp, "w") as fh:
                    json.dump(rec, fh)
                c["pins"]["stage2_receipt"] = F.sha(rp)
                c["pins"]["expected"]["POP"] -= 1
                c["pins"]["expected"]["NC"] += 1
            cpath, cfg, counts = F.build(d, mutate_census_config=tamper)
            for script, side in (("census_stream.py", "A"), ("census_sql.py", "B")):
                r = F.run(script, cpath, os.path.join(d, side))
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                R = records(os.path.join(d, side, f"records_{side}.jsonl"))
                self.assertEqual((R["x3"]["population"], R["x3"]["disposition"], R["x3"]["rows_at_allele"]),
                                 ("NC", "rows_at_allele_present", 1))
            out = os.path.join(d, "res.json")
            r = subprocess.run([sys.executable, "-I", os.path.join(F.CENSUS, "reconcile.py"), os.path.join(d, "A", "records_A.jsonl"),
                                os.path.join(d, "B", "records_B.jsonl"), out], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            with open(out) as fh:
                doc = json.load(fh)
            self.assertEqual(doc["controls"]["NC_rows_at_allele_present"], 1)
            self.assertEqual(doc["status"], "not_closed")
        finally:
            shutil.rmtree(d)


class Refusals(unittest.TestCase):
    def test_stage2_output_not_matching_its_receipt_refuses_in_both(self):
        d = tempfile.mkdtemp(dir=HERE)
        try:
            def tamper(c):
                p = os.path.join(c["paths"]["stage2_out"], "evidence.jsonl.gz")
                with gzip.open(p, "rb") as fh:
                    data = fh.read()
                with gzip.GzipFile(p, "wb", mtime=0) as fh:
                    fh.write(data.replace(b'"rows_at_allele":2', b'"rows_at_allele":3', 1))
                c["pins"]["evidence_gz"], c["pins"]["evidence"] = F.sha(p), F.gz_raw_sha(p)
            cpath, cfg, counts = F.build(d, mutate_census_config=tamper)
            for script, side in (("census_stream.py", "A"), ("census_sql.py", "B")):
                r = F.run(script, cpath, os.path.join(d, side))
                self.assertNotEqual(r.returncode, 0, script)
                self.assertIn("the pin is not Stage 2's receipt", r.stdout + r.stderr, script)
        finally:
            shutil.rmtree(d)

    def test_wrong_expected_population_refuses_in_both(self):
        d = tempfile.mkdtemp(dir=HERE)
        try:
            cpath, cfg, counts = F.build(d, mutate_census_config=lambda c: c["pins"]["expected"].update(
                POP=c["pins"]["expected"]["POP"] + 1))
            for script, side in (("census_stream.py", "A"), ("census_sql.py", "B")):
                r = F.run(script, cpath, os.path.join(d, side))
                self.assertNotEqual(r.returncode, 0, script)
                self.assertIn("unit counts", r.stdout + r.stderr, script)
                self.assertFalse(os.path.exists(os.path.join(d, side, f"records_{side}.jsonl")), script)
        finally:
            shutil.rmtree(d)

    def test_a_product_other_than_stage2s_refuses_in_both(self):
        d = tempfile.mkdtemp(dir=HERE)
        try:
            def other_product(c):
                am = c["paths"]["alphamissense"]
                with gzip.open(am, "rb") as fh:
                    data = fh.read()
                with gzip.GzipFile(am, "wb", mtime=0) as fh:
                    fh.write(data + b"chr2\t3\tT\tG\thg38\tP12345\tENST00000000002.1\tK2R\t0.5\tambiguous\n")
                c["pins"]["alphamissense"] = F.sha(am)
                c["pins"]["am_data_rows"] += 1
            cpath, cfg, counts = F.build(d, mutate_census_config=other_product)
            for script, side in (("census_stream.py", "A"), ("census_sql.py", "B")):
                r = F.run(script, cpath, os.path.join(d, side))
                self.assertNotEqual(r.returncode, 0, script)
                self.assertIn("the census and Stage 2 name different products", r.stdout + r.stderr, script)
        finally:
            shutil.rmtree(d)

    def test_tampered_product_refuses_in_both(self):
        d = tempfile.mkdtemp(dir=HERE)
        try:
            cpath, cfg, counts = F.build(d)
            am = cfg["paths"]["alphamissense"]
            with gzip.open(am, "rb") as fh:
                data = fh.read()
            with gzip.GzipFile(am, "wb", mtime=1) as fh:
                fh.write(data)
            for script, side in (("census_stream.py", "A"), ("census_sql.py", "B")):
                r = F.run(script, cpath, os.path.join(d, side))
                self.assertNotEqual(r.returncode, 0, script)
                self.assertFalse(os.path.exists(os.path.join(d, side, f"records_{side}.jsonl")), script)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
