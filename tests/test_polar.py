"""Positive branch proofs, orientation errors and exact rounding witnesses."""

from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certs.kronecker import diagonal, identity, matrix, transpose
from certs.polar import (CUBIC, QUINTIC, FAST, Odd, check_cubic_identity,
                         cubic_basin, cubic_error, factorized_steps)
from certs.rounding import EDGE, SMALL, inverse_drift, polar_drift, rounded


class PolarTests(unittest.TestCase):
    def test_cubic_coefficients(self):
        check_cubic_identity()
        for k in range(-65, 66):
            x = Q(k, 19)
            self.assertEqual(cubic_error(x), 1 - CUBIC(x)**2)
            self.assertEqual(1-CUBIC(x), (1-x)**2*(x+2)/2)
            self.assertEqual(CUBIC(-x), -CUBIC(x))

    def test_strict_gram_contraction(self):
        # Bracket sqrt(3) at many dyadic precisions without evaluating a root.
        for n in range(3, 100):
            d = 1 << n
            i = isqrt(3*d*d)
            s, t = Q(i, d), Q(i+1, d)
            self.assertGreater(CUBIC(s), 0)
            self.assertLess(CUBIC(t), 0)
            self.assertLess(abs(cubic_error(s)), abs(1-s*s))
            self.assertLess(abs(cubic_error(Q(1, d))), 1-Q(1, d*d))
        self.assertEqual(cubic_error(1), 0)
        # The distance |s-1| need not contract on the first step.
        self.assertGreater(1-CUBIC(Q(17, 10)), Q(7, 10))

    def test_orientation_and_escape(self):
        x = CUBIC(Q(7, 4))
        self.assertEqual(x, Q(-7, 128))
        for _ in range(6):
            y = CUBIC(x)
            self.assertTrue(-1 < y < x < 0)
            x = y
        x = Q(5, 2)
        for _ in range(6):
            y = CUBIC(x)
            self.assertLessEqual(y / x, Q(-13, 8))
            x = y
        self.assertEqual(CUBIC(2), -1)
        self.assertTrue(0 < CUBIC(CUBIC(Q(11, 5))) < Q(3, 2))

    def test_global_basin(self):
        self.assertEqual(cubic_basin(0), (0, 0))
        self.assertEqual(cubic_basin(Q(11, 5)), (1, 2))
        self.assertEqual(cubic_basin(Q(-7, 4)), (1, 1))
        self.assertEqual(cubic_basin(Q(5, 2)), (None, None))
        for i in range(-64, 65):
            s = Q(i, 29)
            x, flips = s, 0
            while x*x > 3:
                x = CUBIC(x)
                flips += 1
            self.assertEqual(cubic_basin(s), ((x > 0)-(x < 0), flips))
        scale = 1 << 128
        edge = isqrt(5*scale*scale)
        limit, flips = cubic_basin(Q(edge, scale))
        self.assertGreater(flips, 40)
        self.assertEqual(limit, (-1)**flips)
        self.assertEqual(cubic_basin(Q(edge+1, scale)), (None, None))

    def test_quintic_properties(self):
        for i in range(1, 64):
            x = Q(i, 64)
            self.assertEqual(1-QUINTIC(x), (1-x)**3 * (8+9*x+3*x*x) / 8)
            self.assertTrue(x < QUINTIC(x) < 1)
        self.assertEqual(QUINTIC(1), 1)
        self.assertEqual(FAST(1), Q(701, 1000))

    def test_factorized_tall_wide_and_rank_deficient(self):
        u = matrix(((Q(3, 5), 0), (Q(4, 5), 0), (0, -1)))
        v = matrix(((0, 1), (-1, 0)))
        sigma = (Q(1, 3), Q(7, 4))
        for poly in (CUBIC, QUINTIC, FAST, Odd(2, Q(-3, 7), Q(5, 11))):
            tall = factorized_steps(u, sigma, v, poly, 3)
            wide = factorized_steps(v, sigma, u, poly, 3)
            self.assertEqual(len(tall), 4)
            for (s, x), (t, y) in zip(tall, wide, strict=True):
                self.assertEqual(s, t)
                self.assertEqual(transpose(x), y)
            thin = ((1,), (0,))
            trace = factorized_steps(thin, (Q(1, 2),), thin, poly, 1)
            self.assertEqual(trace[-1][1], diagonal((poly(Q(1, 2)), 0)))

    def test_invalid_factors(self):
        eye = identity(2)
        for u, sigma, k in [(eye, (1, 0), 1), (eye, (1, -1), 0), (eye, (1,), 1),
                            (eye, (1, 1), -1), (((1, 2), (0, 1)), (1, 2), 1)]:
            with self.assertRaises(ValueError):
                factorized_steps(u, sigma, eye, CUBIC, k)
        with self.assertRaises(TypeError):
            CUBIC(0.1)
        with self.assertRaises(TypeError):
            Odd(1.0, 1)(1)


class RoundingTests(unittest.TestCase):
    def test_ties_and_range(self):
        for bits in (8, 24):
            half = Q(1, 2**bits)
            self.assertEqual(rounded(1+half, bits), 1)
            self.assertEqual(rounded(-1-3*half, bits), -1-4*half)
            for x in (Q(2)**-127, 2**128):
                with self.assertRaises(ValueError):
                    rounded(x, bits)
        with self.assertRaises(TypeError):
            rounded(1.0, 8)

    def test_polar_drift(self):
        self.assertTrue(EDGE**2 < 3 and EDGE / SMALL > 100000)
        self.assertEqual(CUBIC(EDGE), Q(709582241617, 31250000000000000000))
        bf = polar_drift(8)
        self.assertEqual(bf.first, Q(-111, 8192))
        self.assertEqual(bf.final, -1)
        self.assertEqual(bf.small_final, Q(255, 256))
        self.assertEqual(bf.gram_error, Q(511, 65536))
        fp = polar_drift(24)
        self.assertEqual((fp.first, fp.final, fp.small_final, fp.gram_error), (0, 0, 1, 1))
        self.assertEqual((bf.rotation_error, fp.rotation_error),
                         (Q(205, 65536), Q(13421773, 2**48)))

    def test_kronecker_drift(self):
        for bits in (8, 24):
            self.assertEqual(inverse_drift(bits, 1), (Q(1, 2**(bits+1)), 0, None))
            self.assertEqual(inverse_drift(bits, 3),
                             (Q(3, 2**(bits+1)), Q(1, 2**(bits-1)), Q(3, 4)))
        with self.assertRaises(ValueError):
            inverse_drift(8, 2)


if __name__ == "__main__":
    unittest.main()
