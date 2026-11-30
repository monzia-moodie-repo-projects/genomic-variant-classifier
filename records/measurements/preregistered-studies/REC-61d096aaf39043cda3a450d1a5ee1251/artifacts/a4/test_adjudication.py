"""Tests for A4 (adjudication.py). Run: python -W error -m unittest -v test_adjudication. Author: Monzia Moodie."""
import json
import unittest
from fractions import Fraction

from adjudication import (WITNESS, Adjudication, ExecutionFailure, classify, retention_report)

ALL = {"locus_census_complete": True, "reachability_check_complete": True, "source_search_complete": True,
       "contradiction_demonstrated": True, "reference_check_complete": True}


class Classify(unittest.TestCase):
    def test_conclusive_only_with_literal_true(self):
        for state, field in WITNESS.items():
            self.assertEqual(classify(("train", "o"), state, "e", None, {field: True}).disposition, "conclusive_abstention")
            for value in (False, None, "true", 1, "yes"):
                self.assertEqual(classify(("train", "o"), state, "e", None, {field: value}).disposition, "unresolved",
                                 (state, value))
            self.assertEqual(classify(("train", "o"), state, "e", None, {}).disposition, "unresolved")

    def test_witness_of_another_state_does_not_count(self):
        self.assertEqual(classify(("val", "o"), "binding_refused", "e", None,
                                  {"source_search_complete": True}).disposition, "unresolved")
        self.assertEqual(classify(("val", "o"), "no_source_row", "e", None,
                                  {"contradiction_demonstrated": True}).disposition, "unresolved")

    def test_reference_missing_never_conclusive(self):
        self.assertEqual(classify(("test", "o"), "reference_missing", "e", None, ALL).disposition, "unresolved")

    def test_impossible_states_are_execution_failures(self):
        for state in ("contig_out_of_scope", "no_mane_cds_on_contig", "assembly_out_of_scope", "observed_max", "default", ""):
            with self.assertRaises(ExecutionFailure):
                classify(("train", "o"), state, "e", None, ALL)

    def test_unknown_witness_field_and_abstention_with_row(self):
        with self.assertRaises(ExecutionFailure):
            classify(("train", "o"), "no_source_row", "e", None, {"source_search_completed": True})
        with self.assertRaises(ExecutionFailure):
            classify(("train", "o"), "no_source_row", "e", "p:1", ALL)

    def test_bound(self):
        d = classify(("train", "o"), "bound", "e", "p:1", {})
        self.assertEqual((d.disposition, d.physical_row_id), ("bound", "p:1"))


class Report(unittest.TestCase):
    def cohort(self, b, a, u):
        keys, out = set(), []
        for i in range(b + a + u):
            k = (("train", "val", "test")[i % 3], f"o{i}")
            keys.add(k)
            disp = "bound" if i < b else "conclusive_abstention" if i < b + a else "unresolved"
            out.append(Adjudication(k, disp, "bound" if disp == "bound" else "no_source_row", f"e{i}",
                                    f"p:{i + 1}" if disp == "bound" else None))
        return keys, out

    def test_owner_worked_example(self):
        keys, ds = self.cohort(900, 60, 40)
        r = retention_report(keys, ds)
        self.assertEqual((r["bound"], r["conclusive_abstentions"], r["unresolved"]), (900, 60, 40))
        self.assertEqual(Fraction(r["retention_lower"]), Fraction(9, 10))
        self.assertEqual(Fraction(r["retention_upper"]), Fraction(94, 100))
        self.assertEqual(Fraction(r["unresolved_fraction"]), Fraction(1, 25))
        self.assertEqual(sum(s["n"] for s in r["by_split"].values()), 1000)
        json.dumps(r)   # JSON-safe

    def test_bounds_ordered_and_width_is_unresolved(self):
        for b, a, u in [(0, 0, 1), (1, 0, 0), (0, 1, 0), (3, 2, 5), (7, 0, 2)]:
            keys, ds = self.cohort(b, a, u)
            r = retention_report(keys, ds)
            lo, hi = Fraction(r["retention_lower"]), Fraction(r["retention_upper"])
            self.assertTrue(0 <= lo <= hi <= 1)
            self.assertEqual(hi - lo, Fraction(r["unresolved_fraction"]))

    def test_empty_population(self):
        r = retention_report(set(), [])
        self.assertIsNone(r["operational_retention"])

    def test_membership_failures(self):
        keys, ds = self.cohort(2, 1, 1)
        with self.assertRaises(ValueError):
            retention_report(keys, ds[:-1])                       # missing
        with self.assertRaisesRegex(ValueError, "Duplicate observation"):
            retention_report(keys, ds + [ds[0]])                  # duplicate (named; the reconcile check is a second guard)
        with self.assertRaises(ValueError):
            retention_report(keys - {ds[0].key}, ds)              # unexpected
        with self.assertRaises(ValueError):
            retention_report({("dev", "x")}, [Adjudication(("dev", "x"), "unresolved", "r", "e", None)])

    def test_row_rules(self):
        k = {("train", "x")}
        with self.assertRaises(ValueError):
            retention_report(k, [Adjudication(("train", "x"), "bound", "bound", "e", None)])
        with self.assertRaises(ValueError):
            retention_report(k, [Adjudication(("train", "x"), "unresolved", "r", "e", "p:1")])
        with self.assertRaises(ValueError):
            retention_report(k, [Adjudication(("train", "x"), "unresolved", "", "e", None)])
        with self.assertRaises(ExecutionFailure):
            retention_report(k, [Adjudication(("train", "x"), "bound", "bound", "e", "p:9")], physical_rows={"p:1"})
        with self.assertRaises(ExecutionFailure):
            retention_report(k, [Adjudication(("train", "x"), "execution_failure", "r", "e", None)])
        with self.assertRaises(ValueError):
            retention_report(k, [Adjudication(("train", "x"), "abstain", "r", "e", None)])

    def test_classify_feeds_report(self):
        keys = {("train", "a"), ("val", "b"), ("test", "c"), ("test", "d")}
        ds = [classify(("train", "a"), "bound", "e1", "p:1", {}),
              classify(("val", "b"), "ambiguous_mane_cds", "e2", None, {"locus_census_complete": True}),
              classify(("test", "c"), "binding_refused", "e3", None, {}),
              classify(("test", "d"), "reference_missing", "e4", None, ALL)]
        r = retention_report(keys, ds, physical_rows={"p:1"})
        self.assertEqual(r["counts_by_disposition_and_reason"],
                         {"bound": {"bound": 1}, "conclusive_abstention": {"ambiguous_mane_cds": 1},
                          "unresolved": {"binding_refused": 1, "reference_missing": 1}})
        self.assertEqual((r["retention_lower"], r["retention_upper"]), ("1/4", "3/4"))


if __name__ == "__main__":
    unittest.main()
