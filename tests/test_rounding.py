"""Arithmetic boundary cases, strict token flips and rank-order coverage."""

import sys
import unittest
from fractions import Fraction
from math import factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rounding


class RoundingTests(unittest.TestCase):
    def test_midpoints_in_every_normal_interval(self):
        for fmt, precision in (("binary32", 24), ("bf16", 8)):
            for exponent in range(-126, 128):
                first = Fraction(2) ** exponent
                gap = first / (1 << (precision - 1))
                for sign in (-1, 1):
                    even = sign * first
                    step = sign * gap
                    self.assertEqual(rounding.round_finite(even + step / 2, fmt), even)
                    self.assertEqual(rounding.round_finite(even + 2 * step / 3, fmt), even + step)
                    self.assertEqual(rounding.round_finite(even + 3 * step / 2, fmt), even + 2 * step)

    def test_gradual_underflow(self):
        for fmt, k in (("binary32", 149), ("bf16", 133)):
            tiny = Fraction(1, 1 << k)
            normal = Fraction(1, 1 << 126)
            self.assertEqual(rounding.round_finite(-tiny / 2, fmt), 0)
            self.assertEqual(rounding.round_finite(-3 * tiny / 4, fmt), -tiny)
            self.assertEqual(rounding.round_finite(3 * tiny / 2, fmt), 2 * tiny)
            self.assertEqual(rounding.round_finite(normal - tiny / 2, fmt), normal)
            self.assertEqual(rounding.round_finite(normal - tiny, fmt), normal - tiny)

    def test_overflow_threshold(self):
        for fmt, gap in (("binary32", 1 << 104), ("bf16", 1 << 120)):
            last = (1 << 128) - gap
            for sign in (-1, 1):
                x = sign * (last + gap // 2)
                self.assertEqual(rounding.round_finite(x - sign, fmt), sign * last)
                with self.assertRaises(OverflowError):
                    rounding.round_finite(x, fmt)
                with self.assertRaises(OverflowError):
                    rounding.rounded_sum([sign * last] * 2, fmt, 2, "flat")

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            rounding.round_finite(True, "bf16")
        with self.assertRaises(ValueError):
            rounding.round_finite(0, "unknown")
        for ranks in (0, -1, True, 3):
            with self.assertRaises(ValueError):
                rounding.rounded_sum([1, 2], "binary32", ranks, "tree")
        with self.assertRaises(ValueError):
            rounding.rounded_sum([1, 2], "bf16", 2, "unknown")

    def test_odd_tree_and_ring_rotation(self):
        for fmt, a in (("binary32", 1 << 24), ("bf16", 256)):
            terms = [1, a, -a]
            self.assertEqual(rounding.rounded_sum(terms, fmt, 3, "tree"), 0)
            self.assertEqual(rounding.rounded_sum(terms, fmt, 3, "ring"), 1)
            self.assertEqual(rounding.rounded_sum([a + 1, -a], fmt, 2, "flat"), 0)

    def test_fixed_point_guard(self):
        with self.assertRaises(ValueError):
            rounding.fixed_partials([Fraction(1, 3)], 1, 16, 64)
        with self.assertRaises(OverflowError):
            rounding.fixed_partials([1 << 62, -(1 << 62)], 2, 0, 64)
        self.assertEqual(rounding.fixed_partials([(1 << 63) - 1], 1, 0, 64), [(1 << 63) - 1])
        self.assertEqual(rounding.fixed_partials([Fraction(1, 16)] * 8, 3, 4, 64), [2, 3, 3])
        self.assertEqual(rounding.fixed_partials([Fraction(1, 1 << 149)], 1, 149), [1])

    def test_all_witnesses(self):
        expected = {1: (-2, -2, -2), 2: (0, 0, 0), 4: (1, 2, 1), 8: (-2, 2, 1)}
        cases = list(rounding.records())
        self.assertEqual(len(cases), 34)
        for fmt in ("binary32", "bf16"):
            rows = [r for r in cases if r["format"] == fmt]
            for ranks, scores in expected.items():
                group = [r for r in rows if r["kind"] == "rounding" and r["ranks"] == ranks]
                self.assertEqual([r["schedule"] for r in group], ["flat", "tree", "ring"])
                for row, score in zip(group, scores):
                    self.assertEqual(row["scores"], [str(score), "1/2"])
                    self.assertEqual(row["winner"], int(score <= 0))
                    self.assertEqual(row["exact_winner"], 0)
            stable = [r for r in rows if r["kind"] == "reproducible"]
            self.assertEqual([r["ranks"] for r in stable], [1, 2, 3, 4, 8])
            for row in stable:
                self.assertEqual(row["scores"], ["1", "1/2"])
                self.assertEqual(row["winner"], 0)
                self.assertEqual(row["orders"], factorial(row["ranks"]))
                self.assertEqual(row["bit_difference"], 0)


if __name__ == "__main__":
    unittest.main()
