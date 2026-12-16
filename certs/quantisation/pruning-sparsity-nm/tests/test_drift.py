"""Pins for rounded arithmetic and finite inverse-column witnesses."""

import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drift import _cholesky_column, rounded, witness
from exact import ldl, matvec


class RoundingTests(unittest.TestCase):
    def test_midpoints_and_binade_carry(self):
        for p in (8, 24):
            u = Q(1, 2 ** (p - 1))
            for k in (0, 1, 2 ** (p - 1) - 1):
                midpoint = 1 + (k + Q(1, 2)) * u
                even = 1 + (k + k % 2) * u
                self.assertEqual(rounded(midpoint, p), even)
                self.assertEqual(rounded(-midpoint, p), -even)
                self.assertEqual(rounded(midpoint**2, p, sqrt=True), even)
                for sign in (-1, 1):
                    perturb = sign * u**3
                    expected = midpoint + sign * u / 2
                    self.assertEqual(rounded(midpoint + perturb, p), expected)
                    self.assertEqual(rounded(midpoint**2 + perturb, p, sqrt=True), expected)

    def test_exponent_limits(self):
        for p in (8, 24):
            tiny = Q(1, 2 ** (125 + p))
            self.assertEqual(rounded(tiny / 2, p), 0)
            self.assertEqual(rounded(3 * tiny / 2, p), 2 * tiny)
            self.assertEqual(rounded(tiny**2, p, sqrt=True), tiny)
            normal = Q(1, 2**126)
            self.assertEqual(rounded(normal - tiny / 2, p), normal)
            upper_step = 2 ** (128 - p)
            largest = 2**128 - upper_step
            self.assertEqual(rounded(largest, p), largest)
            with self.assertRaises(OverflowError):
                rounded(largest + upper_step // 2, p)

    def test_invalid(self):
        for p in (16, True, Q(8)):
            with self.assertRaises(ValueError):
                witness(p)
            with self.assertRaises(ValueError):
                rounded(1, p)
        with self.assertRaises(ValueError):
            rounded(-1, 8, sqrt=True)
        with self.assertRaises(ValueError):
            rounded(1.0, 24)


class InverseDriftTests(unittest.TestCase):
    def test_both_solve_directions(self):
        for p in (8, 24):
            for q, want in enumerate(((2, -1), (-1, 1))):
                _, lower, z = _cholesky_column(((1, 1), (1, 2)), q, p)
                self.assertEqual(lower, ((1, 0), (1, 1)))
                self.assertEqual(z, want)
            with self.assertRaises(ValueError):
                _cholesky_column(((1, 1), (1, 1)), 1, p)

    def test_pivots_and_representability(self):
        for p in (8, 24):
            record = witness(p)
            x = record["x"]
            for row in x:
                for v in row:
                    self.assertEqual(rounded(v, p), v)
            for w, d in zip(record["w"], record["rounded_delta"], strict=True):
                self.assertEqual(rounded(w + d, p), w + d)
            u = Q(1, 2 ** (p - 1))
            self.assertEqual(ldl(record["h"])[1], (9, 9 * u / 2, 4))
            self.assertTrue(all(v > 0 for v in ldl(record["rounded_h"])[1]))
            self.assertEqual(record["cholesky"][1][1] ** 2, 2 * u)
            self.assertEqual(record["cholesky"][2][1], Q(3, 2))

    def test_column_and_loss(self):
        columns = {
            8: (Q(165, 64), Q(-35, 8), Q(187, 512)),
            24: (Q(10676411, 16384), Q(-1143901, 1024), Q(12201611, 33554432)),
        }
        for p, column in columns.items():
            record = witness(p)
            self.assertEqual(record["inverse_column"], column)
            delta = record["rounded_delta"]
            self.assertEqual(delta[2], -1)
            # Reconstruct directly in calibration space, without forming H.
            residual = matvec(record["x"], delta)
            self.assertEqual(residual, (0, Q(5, 4), -2))
            self.assertEqual(sum(r * r for r in residual) / 2, record["loss"])
            self.assertEqual(record["loss"], Q(89, 32))
            self.assertEqual(record["naive_loss"], Q(5, 2))
            self.assertEqual(record["optimal_loss"], 2)
            self.assertEqual(record["kkt"], (0, Q(15, 2 ** (2 + p // 2))))


if __name__ == "__main__":
    unittest.main()
