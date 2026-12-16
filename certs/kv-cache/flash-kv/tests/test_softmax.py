"""Independent reciprocal-series checks and exhaustive short partitions."""

from fractions import Fraction as Q
from math import isnan
import unittest

from flashkv import softmax as sm


def reciprocal_series(x):
    """Bound exp(-x) through a positive series with a geometric tail."""
    if not 0 <= x <= 320:
        raise ValueError("outside the range of this test oracle")
    x = Q(x)
    p, q = x.numerator, x.denominator
    # Accumulate the numerator over the common denominator q^k k!.
    n = 80 if x <= 1 else 640
    partial = term = denom = 1
    for k in range(1, n + 1):
        term *= p
        partial = partial * q * k + term
        denom *= q * k
    tail = term * x / (n + 1) / (1 - x / (n + 2))
    # Retain 560 fractional bits to keep the partition checks small.
    unit = 1 << 560
    low = (unit * denom) // (partial + tail)
    high = -((-unit * denom) // partial)
    return Q(low, unit), Q(high, unit)


def partition(n, mask):
    cuts = [0] + [i for i in range(1, n) if (1 << (i - 1)) & mask] + [n]
    return [b - a for a, b in zip(cuts, cuts[1:])]


class SoftmaxTests(unittest.TestCase):
    def test_alternating_vs_reciprocal(self):
        self.assertEqual(sm.exp_bounds(0), (1, 1))
        for x in (Q(1, 10**30), Q(1, 3), Q(1, 2), Q(4, 5),
                  1, 2, 8, 40, 90, 128, 255, 256, 300):
            with self.subTest(x=x):
                a, b = sm.exp_bounds(-x)
                c, d = reciprocal_series(x)
                self.assertLessEqual(0, a)
                self.assertLessEqual(a, c)
                self.assertLessEqual(d, b)
                self.assertLessEqual(b, 1)
                self.assertLessEqual(b - a, Q(1, 1 << 244))
        self.assertEqual(sm.exp_bounds(-(10**80)), (0, Q(1, 1 << 256)))

    def test_all_short_partitions(self):
        scores = [Q(5, 2), 3, 2, Q(9, 2), 2, -300, Q(9, 2)]
        values = [Q(-7, 11), 2, -3, -1, 5, -2, Q(2, 9)]
        m = max(scores)
        terms = {}
        mass_lo = mass_hi = sum_lo = sum_hi = 0
        for s, v in zip(scores, values):
            a, b = reciprocal_series(m - s)
            mass_lo += a
            mass_hi += b
            sum_lo += min(v * a, v * b)
            sum_hi += max(v * a, v * b)
            count, total = terms.get(s - m, (0, 0))
            terms[s - m] = count + 1, total + v
        corners = [u / z for u in (sum_lo, sum_hi) for z in (mass_lo, mass_hi)]
        for mask in range(1 << (len(scores) - 1)):
            widths = partition(len(scores), mask)
            self.assertEqual(sm.formal(scores, values, widths), (m, terms))
            for sign in (-1, 1):
                signed = [sign * v for v in values]
                lo, hi = sm.online(scores, signed, widths)
                self.assertLessEqual(lo, min(sign * q for q in corners))
                self.assertGreaterEqual(hi, max(sign * q for q in corners))
                self.assertLess(hi - lo, Q(1, 1 << 240))
        lo, hi = sm.reference(scores, values)
        self.assertLessEqual(lo, min(corners))
        self.assertGreaterEqual(hi, max(corners))

    def test_exact_means_and_cancellation(self):
        for tiles in (1, 2, 4, 64, [1, 2, 2]):
            self.assertEqual(sm.online([7] * 5, [3, 0, -1, 4, -2], tiles),
                             (Q(4, 5), Q(4, 5)))
            a, b = sm.online([1, 2, 0, 2, 1], [-4, 3, 0, -3, 4], tiles)
            self.assertLessEqual(a, 0)
            self.assertGreaterEqual(b, 0)
        self.assertEqual(sm.reference([0, 1, 0], [1, 0, -1]), (0, 0))
        self.assertEqual(sm.reference([1], [Q(-1, 7)]), (Q(-1, 7),) * 2)

    def test_perturbation(self):
        # True mass 3, moment -6. Both errors push the output downward.
        bound = sm.error_bound(3, 2, Q(1, 4), Q(1, 8))
        self.assertEqual(bound, abs(Q(-49, 8) / Q(11, 4) + 2))
        self.assertEqual(sm.error_bound(1, 0, 0, Q(1, 7)), Q(1, 7))
        for args in [(1, 0, 1, 1), (1, 2, 3, 4), (2, 3, 1, -1)]:
            with self.assertRaises(ValueError):
                sm.error_bound(*args)

    def test_negative_controls(self):
        probes = sm.cases()
        self.assertEqual({len(s) for s, _ in probes.values()}, {8192})
        for delta in range(40, 91, 10):
            s, v = probes[f"late_{delta}"]
            self.assertEqual(s[-1] - s[0], delta)
            self.assertTrue(isnan(sm._simulate(s, v, "e", False)))
        for name in ("late_90", "alternating", "plateau"):
            self.assertTrue(isnan(sm._simulate(*probes[name], "f", False)))
        s, v = probes["plateau"]
        self.assertEqual(sm._simulate(s, v, "e", True), -1)
        self.assertGreater(sm.reference(s, v)[0] + 1, Q(3, 5))
        s, v = probes["cancellation"]
        self.assertEqual(sm._simulate(s, v, "f", True), 0)
        lo, hi = sm.reference(s, v)
        self.assertGreater(lo, 0)
        self.assertLess(hi, Q(1, 10**21))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            sm.exp_bounds(Q(1, 8))
        with self.assertRaises(TypeError):
            sm.exp_bounds(-1.0)
        with self.assertRaises(ValueError):
            sm.reference([], [])
        with self.assertRaises(ValueError):
            sm.online([0], [], 1)
        with self.assertRaises(TypeError):
            sm.formal([0], [1.0], 1)
        for tiles in (0, -1, [], [1], [0, 2], [3], [1, 1, 1], [1.0, 1]):
            with self.assertRaises(ValueError):
                sm.online([0, 0], [1, 1], tiles)
