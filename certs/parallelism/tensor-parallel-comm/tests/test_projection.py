"""Verify hidden-axis coverage, exact contraction and the faulty projections."""

import sys
import unittest
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fixed
import projection as tp


class ProjectionTests(unittest.TestCase):
    def test_all_ordered_cuts(self):
        # A separate four-index contraction, independent of both GEMMs.
        x = [[2, -1, 3], [1, 4, -2]]
        a = [[-1, 2, 4, 6, 3], [0, -1, 1, 2, 3], [5, 2, 1, 1, 0]]
        b = [[1, 2], [-4, 3], [2, 0], [3, 1], [5, 2]]
        dense = [[sum(row[i] * a[i][j] * b[j][k] for i in range(3) for j in range(5))
                  for k in range(2)] for row in x]
        count = 0
        for order in permutations(range(5)):
            for n in range(5):
                for interior in combinations(range(1, 5), n):
                    cuts = (0, *interior, 5)
                    groups = [order[i:j] for i, j in zip(cuts, cuts[1:])]
                    parts = tp.partials(x, a, b, groups)
                    self.assertEqual(tp.sum_partials(parts), dense)
                    count += 1
        self.assertEqual(count, 1920)

    def test_consecutive_widths(self):
        self.assertEqual(tp.partition([1, 3, 2]), [[0], [1, 2, 3], [4, 5]])
        for widths in ([], [0], [True], [1, -1], [1, Fraction(2)]):
            with self.assertRaises(ValueError):
                tp.partition(widths)

    def test_partition_rejections(self):
        for groups in ([], [[]], [[0]], [[1], [1]], [[0], [2]], [[True, 0]],
                       [[-1, 0]], [[0, 1], []], [[0, Fraction(1)]]):
            with self.assertRaises(ValueError):
                tp.partials([[1]], [[1, 2]], [[1], [3]], groups)

    def test_shape_rejections(self):
        for matrix in ([], [[]], [[0, 1], [2]]):
            with self.assertRaises(ValueError):
                tp.shape(matrix)
        for entry in (True, 1.0, "2"):
            with self.assertRaises(TypeError):
                tp.multiply([[1]], [[entry]])
        with self.assertRaises(ValueError):
            tp.multiply([[1]], [[1], [1]])
        with self.assertRaises(ValueError):
            tp.partials([[1]], [[1]], [[1], [2]], [[0]])
        with self.assertRaises(ValueError):
            tp.add_bias([[1, 2]], [1])

    def test_reject_partial_truncation(self):
        for parts in ([], [[[1]], [[1, 2]]], [[[1]], [[1], [2]]]):
            with self.assertRaises(ValueError):
                tp.sum_partials(parts)

    def test_obstructions(self):
        repeated, stale = tp.obstructions()
        self.assertEqual(repeated["correct"], [[3, 4]])
        self.assertEqual(repeated["faulty"], [[5, 1]])
        self.assertEqual(stale["correct"], [[1, 7]])
        self.assertEqual(stale["faulty"], [[5, 2]])

    def test_rational_layout_invariance(self):
        rows = [r for r in tp.records() if r["kind"] == "projection"]
        self.assertEqual(len(rows), 13)
        self.assertEqual({r["p"] for r in rows}, {1, 2, 3, 4, 8})
        for row in rows:
            self.assertEqual(row["output"], rows[0]["output"])
            self.assertEqual(row["residual"], "0")
            self.assertTrue(any(Fraction(z).denominator > 1 for z in tp.flatten(row["output"])))

    def test_fixed_point_covers_wide_accumulators(self):
        cases = list(fixed.records())
        self.assertEqual(sum(len(c["widths"]) for c in cases), 44)
        for case in cases:
            self.assertEqual({len(w) for w in case["widths"]}, set(tp.RANKS))
        wide = cases[-1]
        hidden = tp.multiply(wide["x"], wide["w1"])
        self.assertGreater(max(map(abs, tp.flatten(hidden))), 1 << 32)
        self.assertGreater(max(map(abs, tp.flatten(wide["output"]))), 1 << 53)


if __name__ == "__main__":
    unittest.main()
