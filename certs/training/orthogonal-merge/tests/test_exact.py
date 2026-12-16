"""Exact identities, chart boundaries and constructive Procrustes failures."""

import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.exact import (
    add, angle_add, cayley, det, eye, frob2, gram, holonomy, improve,
    inverse, ldl, matrix, mul, negative_direction, plane, polar, scale,
    score, sub, trace, transpose, uncayley,
)


def diagonal(values):
    return matrix([v if i == j else 0 for i in range(len(values))]
                  for j, v in enumerate(values))


def quadratic(s, v):
    return sum(x * a * y for row, x in zip(s, v) for a, y in zip(row, v))


class MatrixTests(unittest.TestCase):
    def test_normalization(self):
        rows = [[3, F(1, 7)], [-4, 0]]
        result = matrix(iter(rows))
        rows[0][1] = 2
        self.assertEqual(result, ((3, F(1, 7)), (-4, 0)))
        self.assertTrue(all(type(x) is F for row in result for x in row))
        self.assertEqual(transpose(iter(result)), ((3, -4), (F(1, 7), 0)))

    def test_reject_inexact_entries(self):
        for x in [False, True, 0.0, 1j, "2/5", None, [1]]:
            with self.subTest(x=x):
                self.assertRaises(ValueError, matrix, [[x]])
                self.assertRaises(ValueError, scale, [[0]], x)
                self.assertRaises(ValueError, angle_add, x, 0)
                self.assertRaises(ValueError, plane, 2, 0, 1, x)

    def test_reject_bad_shapes(self):
        for bad in [None, [], [[]], [1], [b"xy"], [{1, 2}], {1: 3}, [[0], [0, 1]]]:
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, matrix, bad)
        for fn in [det, trace, inverse, cayley, uncayley, ldl]:
            self.assertRaises(ValueError, fn, [[1, 2]])
        for fn in [add, sub]:
            self.assertRaises(ValueError, fn, [[1]], [[1, 2]])
            self.assertRaises(ValueError, fn, [[1]], [[1], [2]])
        for fn in [mul, holonomy, score, polar, improve]:
            self.assertRaises(ValueError, fn, eye(1), eye(2))
        for n in [0, -2, 1.0, True]:
            self.assertRaises(ValueError, eye, n)
        for i, j in [(-1, 1), (0, 2), (1, 1), (True, 0), (0, 1.0)]:
            self.assertRaises(ValueError, plane, 2, i, j, 3)

    def test_rectangular(self):
        a = matrix([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(mul(a, [[2], [-1], [3]]), ((9,), (21,)))
        self.assertEqual(gram(a), ((17, 22, 27), (22, 29, 36), (27, 36, 45)))
        self.assertEqual(frob2(scale(a, F(1, 2))), F(91, 4))
        self.assertEqual(sub(add(a, a), a), a)

    def test_pivot_swaps_and_inverse(self):
        a = matrix([[0, 0, F(1, 3)], [0, 2, -1], [5, 3, -2]])
        self.assertEqual(det(a), F(-10, 3))
        self.assertEqual(mul(a, inverse(a)), eye(3))
        self.assertEqual(mul(inverse(a), a), eye(3))
        self.assertEqual(det(inverse(a)), F(-3, 10))
        self.assertEqual(inverse([[7]]), ((F(1, 7),),))
        self.assertEqual(trace(a), 0)

    def test_singular(self):
        for a in ([[0]], [[2, 3], [4, 6]], [[0, 0], [0, 1]]):
            self.assertEqual(det(a), 0)
            self.assertRaises(ValueError, inverse, a)


class CayleyTests(unittest.TestCase):
    def test_plane_and_sign(self):
        a = plane(2, 0, 1, F(1, 2))
        self.assertEqual(a, ((0, F(1, 2)), (F(-1, 2), 0)))
        self.assertEqual(plane(2, 1, 0, F(-1, 2)), a)
        self.assertEqual(cayley(a), scale([[3, -4], [4, 3]], F(1, 5)))
        self.assertEqual(cayley([[0]]), eye(1))

    def test_group_norm_and_spectrum(self):
        # Gram equality fixes every squared singular value, even with null columns.
        for n in [2, 3, 4, 6]:
            with self.subTest(n=n):
                b = matrix([F(i + 2, 1 + i + j) for j in range(n)] for i in range(n))
                a = sub(b, transpose(b))
                self.assertGreater(det(add(eye(n), a)), 0)
                q = cayley(iter(a))
                self.assertEqual(gram(q), eye(n))
                self.assertEqual(det(q), 1)
                self.assertEqual(uncayley(q), a)
                self.assertEqual(cayley(scale(a, -1)), transpose(q))
                x = matrix([[F(i - 2, i + 1)] for i in range(n)])
                w = matrix([[F(i, 7), 0, 5 - i] for i in range(n)])
                self.assertEqual(frob2(mul(q, x)), frob2(x))
                self.assertEqual(gram(mul(q, w)), gram(w))

    def test_chart_boundaries(self):
        # Singular I+A requires leaving the real skew domain.
        invalid = diagonal([-1, 0])
        self.assertEqual(det(add(eye(2), invalid)), 0)
        self.assertRaises(ValueError, inverse, add(eye(2), invalid))
        self.assertRaises(ValueError, cayley, invalid)
        self.assertRaises(ValueError, cayley, [[0, 1], [1, 0]])
        self.assertRaises(ValueError, cayley, [[1, 2], [0, 1]])
        self.assertRaises(ValueError, uncayley, [[2]])
        for q in (diagonal([-1, 1]), diagonal([-1, -1])):
            self.assertEqual(gram(q), eye(2))
            self.assertEqual(det(add(eye(2), q)), 0)
            self.assertRaises(ValueError, uncayley, q)

    def test_half_turn(self):
        a = cayley(plane(2, 0, 1, 3))
        b = cayley(plane(2, 0, 1, F(1, 3)))
        self.assertEqual(mul(a, b), scale(eye(2), -1))
        self.assertRaises(ValueError, angle_add, 3, F(1, 3))
        self.assertRaises(ValueError, uncayley, mul(a, b))

    def test_cartan_angle_addition(self):
        def blocks(t, u):
            return add(plane(4, 0, 1, t), plane(4, 2, 3, u))

        a = blocks(F(1, 2), -2)
        b = blocks(F(1, 3), 1)
        combined = blocks(angle_add(F(1, 2), F(1, 3)), angle_add(-2, 1))
        self.assertEqual(combined, blocks(1, F(-1, 3)))
        self.assertEqual(mul(cayley(a), cayley(b)), cayley(combined))
        defect, gap = holonomy(a, b)
        self.assertEqual(frob2(defect), 0)
        self.assertGreater(gap, 0)
        self.assertEqual(holonomy(a, scale(a, -1))[1], 0)

    def test_noncommuting_planes(self):
        a = plane(3, 0, 1, 1)
        b = plane(3, 1, 2, 1)
        defect, gap = holonomy(a, b)
        self.assertEqual(defect, ((0, 1, 1), (1, 0, 1), (-1, 1, 0)))
        self.assertEqual(frob2(defect), 6)
        self.assertEqual(holonomy(b, a)[0], scale(defect, -1))
        self.assertEqual(gap, F(8, 3))
        self.assertGreater(holonomy(plane(4, 0, 3, -1), plane(4, 1, 3, 2))[1], 0)


class PolarTests(unittest.TestCase):
    def test_positive_and_rank_deficient(self):
        lower = matrix([[1, 0, 0], [F(2, 3), 1, 0], [-5, 0, 1]])
        u = mul(cayley(plane(3, 0, 1, F(-3, 7))), diagonal([1, 1, -1]))
        self.assertEqual(det(u), -1)
        for d in [(2, 3, 4), (F(1, 2), 0, F(5, 2)), (3, 0, 0)]:
            s = mul(mul(lower, diagonal(d)), transpose(lower))
            m = mul(u, s)
            self.assertEqual(polar(m, u), (s, lower, d))
            self.assertEqual(score(m, u), trace(s))
            self.assertRaises(ValueError, negative_direction, s)
            self.assertRaises(ValueError, improve, m, u)

    def test_singular_nonuniqueness(self):
        s = diagonal([0, 7])
        for u in (eye(2), diagonal([-1, 1])):
            self.assertEqual(polar(s, u), (s, eye(2), (0, 7)))
            self.assertEqual(score(s, u), 7)
        self.assertEqual(ldl([[0]]), (eye(1), (0,)))

    def test_nonorthogonal(self):
        for u in (diagonal([1, 0]), diagonal([1, 2]), [[1, 1], [0, 1]]):
            self.assertRaises(ValueError, polar, eye(2), u)
            self.assertRaises(ValueError, improve, eye(2), u)

    def test_asymmetric_strict_improvement(self):
        u = cayley(plane(3, 0, 2, F(-1, 4)))
        for t in [0, 12345, -7]:
            for b in [F(1, 11), -6]:
                s = matrix([[0, 0, 0], [0, t, b], [0, 0, t]])
                m = mul(u, s)
                self.assertRaises(ValueError, polar, m, u)
                self.assertRaises(ValueError, negative_direction, s)
                v = improve(m, u)
                self.assertEqual(gram(v), eye(3))
                self.assertEqual(det(v), det(u))
                self.assertGreater(score(m, v), score(m, u))

    def test_negative_schur_directions(self):
        for s in (
            [[-1]],
            [[0, F(-1, 5)], [F(-1, 5), 10]],
            [[1, 2, 3], [2, 4, 8], [3, 8, 19]],
            [[2, 3, 1], [3, 5, 3], [1, 3, 4]],
        ):
            n = len(s)
            u = eye(1) if n == 1 else cayley(plane(n, 0, 1, 5))
            m = mul(u, s)
            self.assertRaises(ValueError, polar, m, u)
            direction = negative_direction(s)
            energy = quadratic(s, direction)
            self.assertLess(energy, 0)
            v = improve(m, u)
            self.assertEqual(gram(v), eye(n))
            self.assertEqual(det(v), -det(u))
            gain = score(m, v) - score(m, u)
            self.assertEqual(gain, -2 * energy / frob2([direction]))
            self.assertGreater(gain, 0)

    def test_ternary_symmetric_matrices(self):
        # Independent PSD criterion using the seven principal minors.
        for a, b, c, d, e, f in product((-1, 0, 1), repeat=6):
            s = ((a, b, c), (b, d, e), (c, e, f))
            determinant = a*d*f + 2*b*c*e - a*e*e - d*c*c - f*b*b
            minors = (a, d, f, a*d-b*b, a*f-c*c, d*f-e*e, determinant)
            if min(minors) >= 0:
                lower, pivots = ldl(s)
                self.assertGreaterEqual(min(pivots), 0)
                self.assertEqual(mul(mul(lower, diagonal(pivots)), transpose(lower)), s)
            else:
                self.assertLess(quadratic(s, negative_direction(s)), 0, s)


if __name__ == "__main__":
    unittest.main()
