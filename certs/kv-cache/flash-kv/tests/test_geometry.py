"""Independent exact checks for rotations, grids and signed Walsh bounds."""
from fractions import Fraction as F
from itertools import product
from math import comb
from unittest import TestCase

from flashkv import geometry as g


def binomial_phase(c, s, t):
    """Expand (c + i s)^t in the basis 1,i without rotation products."""
    if t < 0:
        t, s = -t, -s
    result = [F(0), F(0)]
    for j in range(t + 1):
        term = comb(t, j) * c**(t-j) * s**j
        result[j % 2] += term if j % 4 < 2 else -term
    return tuple(result)


def nearest_grid(x, bits):
    """Search every reconstruction point, resolving ties by magnitude."""
    side = {2: 1, 4: 7}[bits]
    result = []
    for i in range(0, len(x), 32):
        block = x[i:i+32]
        radius = max(max(block), -min(block))
        candidates = [F(j, side)*radius for j in range(-side, side+1)]
        for v in block:
            result.append(min(candidates, key=lambda y: (abs(y-v), -abs(y))))
    return tuple(result)


class RotationTests(TestCase):
    def test_binomial_oracle(self):
        for c, s in ((F(3, 5), F(4, 5)), (F(-5, 13), F(12, 13)),
                     (F(20, 29), F(-21, 29)), (F(0), F(-1))):
            for t in (-129, -32, -9, -3, 0, 1, 2, 8, 13, 27, 67):
                self.assertEqual(g.phase((c, s), t), binomial_phase(c, s, t))

    def test_frequencies(self):
        self.assertEqual(g.cayley(0, 3), (-1, 0))
        self.assertEqual(g.cayley(-2, -1), (F(3, 5), F(4, 5)))
        self.assertEqual(g.cayley(F(1, 2), -1), (F(-3, 5), F(-4, 5)))
        self.assertEqual(g.compose((3, 4), (3, -4)), (25, 0))
        self.assertEqual(g.phase(g.cayley(3, 2), -2), (F(-119, 169), F(-120, 169)))
        self.assertEqual(g.phase((0, 1), -(10**40 + 1)), (0, -1))
        self.assertEqual(g.phase((0, -1), 0), (1, 0))
        self.assertEqual(g.phase((0, -1), 17), (0, -1))

    def test_relative_and_bias(self):
        bases = (g.cayley(2, 1), g.cayley(1, 1))
        x, b = (5, 0, 3, 2), (0, 5, 1, -1)
        y = g.rope(x, bases, 1)
        self.assertEqual(y, (3, 4, -2, 3))
        self.assertEqual(g.rope((5, 5, 4, 1), bases, 1), (-1, 7, -1, 4))
        self.assertNotEqual(tuple(v+k for v, k in zip(y, b)), (-1, 7, -1, 4))
        for m in (-101, -2, 1, 19):
            after = g.rope(x, bases, m + 1)
            self.assertEqual(g.rope(after, bases, -m), y)

    def test_invalid(self):
        for fn, args in (
                (g.cayley, (0, 0)), (g.phase, ((1, 2), 0)),
                (g.phase, ((1, 0), 1.5)), (g.rope, ((1,), [(1, 0)], 0)),
                (g.rope, ((1, 0), [], 1)), (g.cayley, (1.5, 2))):
            with self.subTest(fn=fn, args=args), self.assertRaises(ValueError):
                fn(*args)


class GridTests(TestCase):
    def test_grid_oracle(self):
        for bits in (2, 4):
            for d in (7, 32, 33, 64, 128):
                x = [F((i*41 % 97)-48, i % 5 + 1) for i in range(d)]
                self.assertEqual(g.quantize(x, bits), nearest_grid(x, bits))
            ties = list(range(-14, 15)) + [0]*35
            self.assertEqual(g.quantize(ties, bits), nearest_grid(ties, bits))

    def test_ties_and_zero(self):
        self.assertEqual(g.quantize([0]*35, 4), (0,)*35)
        self.assertEqual(g.quantize((6, 2, 3, -3, -2, -6), 2), (6, 0, 6, -6, 0, -6))
        self.assertEqual(g.quantize((14, 1, 3, -5, -11, -13), 4), (14, 2, 4, -6, -12, -14))
        self.assertEqual(g.quantize((F(-1, 3), F(1, 6)), 2), (F(-1, 3), F(1, 3)))

    def test_group_boundary(self):
        x = [70] + [1]*31 + [7, 1]
        self.assertEqual(g.quantize(x, 4), (70,) + (0,)*31 + (7, 1))
        self.assertEqual(g.quantize(x, 2), (70,) + (0,)*31 + (7, 0))

    def test_distortion(self):
        expected = dict(error_sq=49, error_sq_bound=196, dot_error=-21,
                        dot_abs_bound=42, energy_error=343, energy_abs_bound=784)
        self.assertEqual(g.envelope((21, 28), (-3, 9), 2), expected)
        for bits in (2, 4):
            for x in product((-1, F(1, 2), 0, 3), repeat=2):
                q = (7, -3)
                e = g.envelope(x, q, bits, (1, -1))
                a, b = g.quantize((x[0] - x[1], x[0] + x[1]), bits)
                y = ((a + b) / 2, (b - a) / 2)
                u, v = y[0] - x[0], y[1] - x[1]
                self.assertEqual(e["dot_error"], 7*u - 3*v)
                self.assertEqual(e["error_sq"], u*u + v*v)
                self.assertEqual(e["energy_error"], y[0]**2 + y[1]**2 - x[0]**2 - x[1]**2)

    def test_invalid(self):
        for fn, args in (
                (g.quantize, ((), 2)), (g.quantize, ((1,), 3)),
                (g.quantize, ((1,), 2.0)), (g.envelope, ((1,), (2, 3), 4))):
            with self.subTest(fn=fn, args=args), self.assertRaises(ValueError):
                fn(*args)


class WalshTests(TestCase):
    def test_explicit_matrix(self):
        self.assertEqual(g.hd((1, 2, 3, 4), (-1, 1, -1, 1)), (2, -10, 0, 4))
        for d in (64, 128):
            x = [F(i % 9 - 4, 5) for i in range(d)]
            s = [1 if i % 3 else -1 for i in range(d)]
            y = g.hd(x, s)
            self.assertEqual(g.hd(y, [1]*d), tuple(d*u*v for u, v in zip(s, x)))
            self.assertLessEqual(max(map(abs, y)), sum(map(abs, x)))

    def test_tails(self):
        self.assertEqual(g.coherence((1, -2, 3)), F(27, 14))
        self.assertEqual(g.tail_bound(8, 8, 4), F(105, 512))
        self.assertEqual(g.tail_bound(64, 1, 1), 1)
        self.assertEqual(g.tail_bound(128, 24, 12), F(1301375075, 1174136684544))

    def test_invalid(self):
        for fn, args in (
                (g.hd, ([2]*3, [1]*3)), (g.hd, ([1], [-1, 1])),
                (g.hd, ([1], [2])), (g.coherence, ((0, 0),)),
                (g.tail_bound, (0, 2, 3)), (g.tail_bound, (3, 2, 3)),
                (g.tail_bound, (4, 0, 1)), (g.tail_bound, (4, 1, 0))):
            with self.subTest(fn=fn, args=args), self.assertRaises(ValueError):
                fn(*args)

    def test_witnesses(self):
        data = g.report()
        self.assertEqual(data["rope"]["relative_pairs"], 36)
        self.assertEqual(data["fixed_coherence_64"], "36")
        self.assertEqual(data["probability_coherence_eq_8"], "1/16")
        for bits, post, pre, channel, walsh in (
                ("2", "7", "21/5", "14", "16"), ("4", "-1", "-3/5", "-1", "81/49")):
            order = data["order"][bits]
            self.assertEqual(order["axis"]["post"]["dot_error"], post)
            self.assertEqual(order["inverse_axis"]["pre"]["dot_error"], pre)
            self.assertEqual(order["channel_post_dot_error"], channel)
            for d in ("64", "128"):
                block = data["spread"][d][bits]
                self.assertEqual(block["walsh"]["error_sq"], walsh)
                self.assertEqual(block["raw"]["dot_error"], "-4")
                self.assertEqual(block["signed"]["error_sq_bound"], "0")
