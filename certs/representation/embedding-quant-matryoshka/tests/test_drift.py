"""Check the rounding boundaries and both directions of each cosine ranking."""

from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import drift


class RoundingTests(unittest.TestCase):
    def test_ties_and_neighbors(self):
        for p in (8, 24):
            step = Fraction(1, 2 ** (p - 1))
            for exponent in (-21, -1, 0, 8):
                scale = Fraction(2) ** exponent
                for i in (0, 1, 2 ** (p - 1) - 1):
                    lower = scale * (1 + i * step)
                    upper = lower + scale * step
                    middle = (lower + upper) / 2
                    even = upper if i % 2 else lower
                    for root in (False, True):
                        boundary = middle**2 if root else middle
                        epsilon = boundary / 2**100
                        self.assertEqual(drift._rn(boundary, p, root=root), even)
                        self.assertEqual(drift._rn(boundary - epsilon, p, root=root), lower)
                        self.assertEqual(drift._rn(boundary + epsilon, p, root=root), upper)

    def test_normal_range(self):
        for p in (8, 24):
            smallest = Fraction(1, 2**126)
            largest = Fraction(2**128 - 2 ** (128 - p))
            for end in (smallest, largest):
                self.assertEqual(drift._rn(end, p), end)
                self.assertEqual(drift._rn(end**2, p, root=True), end)
            for out in (smallest / 2, largest + 2 ** (127 - p), 2 * largest):
                with self.assertRaises(OverflowError):
                    drift._rn(out, p)

    def test_reject_unsupported_operands(self):
        for value, p in ((0, 24), (-1, 8), (1, 0), (2, 53)):
            with self.assertRaises(ValueError):
                drift._rn(Fraction(value), p)
        with self.assertRaises(ValueError):
            drift._cos2([Fraction(1)], [Fraction(-1)])
        with self.assertRaises(ValueError):
            drift._tree_dot([Fraction(1)] * 3, [Fraction(1)] * 3, 24)


class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = drift.witnesses()

    def test_json_lines(self):
        records = [json.loads(line) for line in drift.render().splitlines()]
        self.assertEqual(records, self.records)
        self.assertEqual([r["format"] for r in records], ["binary32", "bf16"])

    def test_pair_formula(self):
        # With q = ones the number of repeated pairs cancels from cos².
        # Round each [1,2) coordinate by integer division on a fixed grid.
        for r, p in zip(self.records, (24, 8), strict=True):
            self.assertEqual(r["dimension"], 256)
            self.assertEqual(r["q_pair"], ["1", "1"])
            grid = 2 ** (p - 1)
            for i, field in enumerate(("x_pair", "y_pair")):
                a, b = map(Fraction, r[field])
                self.assertTrue(1 < b < a < 2)
                raw = (a + b) ** 2 / (2 * (a * a + b * b))
                self.assertEqual(raw, Fraction(r["exact_cos2"][i]))
                a, b = round(a * grid), round(b * grid)
                stored = Fraction((a + b) ** 2, 2 * (a * a + b * b))
                self.assertEqual(stored, Fraction(r["stored_cos2"][i]))

    def test_strict_inversions(self):
        for r, p in zip(self.records, (24, 8), strict=True):
            high = "1"
            low = str(1 - Fraction(1, 2**p))
            midpoint = 1 - Fraction(1, 2 ** (p + 1))
            x, y = map(Fraction, r["exact_cos2"])
            self.assertTrue(1 > x > midpoint**2 > y > Fraction(low) ** 2)
            x, y = map(Fraction, r["stored_cos2"])
            self.assertTrue(1 > y > midpoint**2 > x > Fraction(low) ** 2)
            self.assertEqual(r["exact_rounded"], [high, low])
            self.assertEqual(r["stored_rounded"], [low, high])
            self.assertEqual(r["tree_rounded"], [low, high])


if __name__ == "__main__":
    unittest.main()
