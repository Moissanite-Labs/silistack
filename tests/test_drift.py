"""Check the exact controls and floating experiments in isolation."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import drift


class ExactControlTests(unittest.TestCase):
    def test_against_linear_iteration(self):
        x, y, d = 1, 0, 1
        for n in range(257):
            self.assertEqual(drift.power(n), (x, y, d))
            self.assertEqual(drift._chebyshev(n, 4, 5), (x, 4 * x - 3 * y, d))
            x, y, d = 4 * x - 3 * y, 3 * x + 4 * y, d * 5

    def test_reject_invalid_positions(self):
        for n in (-1, 3.5, True, "4"):
            with self.assertRaises(ValueError):
                drift.power(n)

    def test_reject_conjugate_representation(self):
        # This still preserves norms and all common shifts.
        points = {}
        for n in drift._positions(64):
            x, y, d = drift.power(n)
            points[n] = (x, -y, d)
        with self.assertRaisesRegex(ArithmeticError, "phase"):
            drift._certify(points, drift.STEP, 64)

    def test_reject_nonunit_step(self):
        points = {n: drift.power(n) for n in drift._positions(64)}
        x, y, d = points[64]
        points[64] = (x, y, 2 * d)
        with self.assertRaisesRegex(ArithmeticError, "norm"):
            drift._certify(points, drift.STEP, 64)

    def test_reject_inconsistent_table(self):
        points = {n: drift.QUARTERS[n % 4] for n in drift._positions(64)}
        points[64] = drift.QUARTERS[1]
        with self.assertRaisesRegex(ArithmeticError, "shift"):
            drift._certify(points, drift.QUARTERS[1], 64)


class FloatingTests(unittest.TestCase):
    def test_binary32_rounding(self):
        self.assertEqual(drift.binary32(1 + 2**-24), 1)
        self.assertEqual(drift.binary32(1 + 3 * 2**-24), 1 + 2**-22)
        self.assertEqual(drift.binary32(-1 - 2**-24), -1)

    def test_phase_quadrant_and_scale(self):
        exact = (3, 4, 5)
        self.assertEqual(drift._phase_error((6.0, 8.0), exact), 0)
        self.assertEqual(drift._phase_error((-3.0, -4.0), exact), math.pi)
        self.assertEqual(drift._phase_error((-4.0, 3.0), exact), math.pi / 2)

    def test_drift_and_controls(self):
        rows = drift.metrics()
        zeros = dict.fromkeys(("phase", "norm", "orthogonality", "shift"), 0)
        expected = [(b, n) for b in (32, 64) for n in (8192, 16384, 32768, 65536)]
        self.assertEqual([(r["bits"], r["length"]) for r in rows], expected)
        for row in rows:
            with self.subTest(bits=row["bits"], length=row["length"]):
                self.assertEqual(row["exact"], zeros)
                self.assertEqual(row["table"], zeros)
                direct, incremental = row["direct"], row["incremental"]
                self.assertEqual(direct.keys(), zeros.keys())
                self.assertEqual(incremental.keys(), zeros.keys())
                lower, upper = (1e-3, 1e-1) if row["bits"] == 32 else (1e-12, 1e-10)
                for name in zeros:
                    self.assertGreater(incremental[name], 0)
                    self.assertGreaterEqual(direct[name], 0)
                    self.assertLess(incremental[name], upper)
                    self.assertLess(direct[name], upper)
                self.assertLess(direct["norm"], incremental["norm"])
                self.assertLess(direct["orthogonality"], incremental["orthogonality"])
                self.assertGreater(incremental["shift"], lower)


if __name__ == "__main__":
    unittest.main()
