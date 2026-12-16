"""Q14 oracle tests, SIMD cross-checks and fail-closed buffer validation."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fixed
import native


class FixedTests(unittest.TestCase):
    def test_nearest(self):
        for d in (1, 2, 7, 16, 16384):
            for n in (-2*d, -d-1, -d, -d//2, -1, 0, 1, d//2, d, d+1, 2*d):
                x = Fraction(n, d)
                z = fixed.nearest(n, d)
                self.assertLessEqual(abs(z - x), Fraction(1, 2))
                if abs(z - x) == Fraction(1, 2):
                    self.assertGreater(abs(z), abs(x))
        for args in ((1, 0), (1, -1), (False, 1), (0, 0.5)):
            with self.assertRaises(ValueError):
                fixed.nearest(*args)

    def test_table_and_roundoff(self):
        self.assertEqual(fixed.table(12, 0), (16384, 0) * 6)
        self.assertEqual(fixed.table(2, 1), (9830, 13107))
        self.assertEqual(fixed.table(2, -1), (9830, -13107))
        x = (1, 0)
        # A rounded rotation of a unit vector can have squared length two.
        self.assertEqual(fixed.score(x, x, fixed.table(2, 1), fixed.table(2, 1))[-1], 2)
        self.assertEqual(fixed.score(x, x, fixed.table(2, 0), fixed.table(2, 0))[-1], 1)

    def test_bounds(self):
        for d, pos in ((0, 0), (3, 1), (4098, 0), (2, True), (4, 65537)):
            with self.assertRaises(ValueError):
                fixed.table(d, pos)
        for x, cs in (((1,), (0,)), ((1, -32768), (0, 0)), ((True, 0), (0, 0)),
                      ((0, 1), (16385, 0)), ((0, 0), (0, 1, 0, 1))):
            with self.assertRaises(ValueError):
                fixed.rotate(x, cs)
        with self.assertRaises(ValueError):
            fixed.score((1, 2), (3, 4, 5, 6), (1, 2), (2, 3))


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = native.load()
        cls.paths = native.available(cls.lib)

    def test_all_fixtures(self):
        groups = native.fixtures()
        self.assertEqual(set(groups), {64, 70, 96, 128, 134})
        self.assertTrue(all(len(x) == 10 for x in groups.values()))
        self.assertIn(0, self.paths)
        self.assertIn(3, self.paths)
        self.assertEqual(native.replay(self.lib, groups)["rows"], 50)

    def test_ties_and_extremes(self):
        for d in (*range(2, 36, 2), 70, 134, 4096):
            unit = (16384,) * d
            ties = (8192, 0) * (d//2)
            small = (1, -3) * (d//2)
            large = (32767, -32767) * (d//2)
            rows = [(large, large, unit, unit), (small, large, ties, unit),
                    (large, small, unit, ties), (small, small, ties, ties)]
            answers = [fixed.score(*row) for row in rows]
            self.assertEqual(answers[0][-1], 65534**2 * (d//2))
            for isa in self.paths:
                native.Batch(rows).checked(self.lib, isa, answers)

    def test_c_verifier_tampering(self):
        row = ((7, -2), (3, -6), (16384, 0), (0, -16384))
        batch = native.Batch([row, row])
        batch.checked(self.lib, 0, [fixed.score(*row)] * 2)
        for array in (batch.rq, batch.rk, batch.scores):
            for bit in range(32 if array is not batch.scores else 64):
                array[-1] ^= 1 << bit
                self.assertEqual(self.lib.rope_verify(*batch.args), -4)
                array[-1] ^= 1 << bit
        self.assertEqual(self.lib.rope_verify(*batch.args), 0)

    def test_invalid_inputs(self):
        for rows in ([], [[(0, 0)]*3], [[(0, 0)]*3 + [(1,)]], [[(1 << 31, 0)]*4]):
            with self.assertRaises(ValueError):
                native.Batch(rows)
        for value in (-32768, 32768):
            one = (1, 1)
            batch = native.Batch([(one, one, one, one), (one, one, one, (1, value))])
            for isa in self.paths:
                self.assertEqual(self.lib.rope_run(isa, *batch.args), -3)
                self.assertEqual(batch.rq[:], [0]*4)
                self.assertEqual(self.lib.rope_verify(*batch.args), -3)


if __name__ == "__main__":
    unittest.main()
