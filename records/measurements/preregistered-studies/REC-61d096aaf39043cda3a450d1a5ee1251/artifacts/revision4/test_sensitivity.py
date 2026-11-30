"""Tests of the derived sensitivity analysis (revision 4, 2026-11-28, Monzia Moodie)."""
import itertools
import unittest
from fractions import Fraction as F
from sensitivity import NuclearPair as P, summarize_nuclear, paired_ecdf_dominates


class Sensitivity(unittest.TestCase):
    def test_owner_worked_example(self):
        r = summarize_nuclear([P(F(8, 10), F(6, 10), "bound"), P(F(2, 10), None, "no_source_row")])
        self.assertEqual(r["historical_encoded_mean_change"] * 2, F(1, 10))     # +0.10 in total
        self.assertEqual(r["within_support_total_reduction"], F(2, 10))         # the only substitution: -0.20
        self.assertEqual(r["zero_crossing_on_score_scale"], F(4, 10))           # 0.40

    def test_affine_identity_exhaustive(self):
        grid = [F(k, 4) for k in range(5)]
        n = 0
        for h1, s1, h2 in itertools.product(grid, grid, grid):
            if s1 > h1:
                continue
            pairs = [P(h1, s1, "bound"), P(h2, None, "ambiguous_mane_cds"), P(None, None, "no_mane_cds")]
            r = summarize_nuclear(pairs)
            for c in grid:
                d = (s1 - h1) + (c - h2) + (c - c)
                self.assertEqual(d / 3, r["encoded_mean_range"][0] + r["mean_sensitivity_to_absence_encoding"] * c)
                n += 1
        self.assertGreater(n, 300)

    def test_refusals(self):
        for bad in ([P(F(1, 2), F(3, 4), "bound")], [P(None, F(1, 4), "bound")], [P(F(1, 2), None, "bound")],
                    [P(F(1, 2), F(1, 4), "unreachable")], [P(0.5, None, "no_source_row")], []):
            with self.assertRaises(ValueError):
                summarize_nuclear(bad)

    def test_genuine_half_is_support_not_absence(self):
        r = summarize_nuclear([P(F(1, 2), F(1, 2), "bound")])
        self.assertEqual((r["support_retained"], r["support_lost"], r["mean_sensitivity_to_absence_encoding"]), (1, 0, 0))

    def test_paired_ecdf(self):
        ok = [P(F(8, 10), F(6, 10), "bound"), P(F(3, 10), F(3, 10), "bound"), P(F(2, 10), None, "x")]
        self.assertTrue(paired_ecdf_dominates(ok))
        self.assertFalse(paired_ecdf_dominates([P(F(3, 10), F(6, 10), "bound")]))


if __name__ == "__main__":
    unittest.main()
