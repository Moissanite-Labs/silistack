"""Independent identity checks for rational circle blocks and band controls."""

import sys
import unittest
from fractions import Fraction as F
from math import gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rope


class CircleTests(unittest.TestCase):
    def test_orientation_and_norm(self):
        for t in (0, 1, -1, 3, F(-2, 3), F(5, 7)):
            self.assertEqual(rope.circle(t), rope.power(t, 1))
            for m in (-9, -2, 0, 1, 8, 27):
                a, b = rope.rotate((1, 0), (t,), m)
                c, d = rope.rotate((0, 1), (t,), m)
                self.assertEqual(a * d - b * c, 1)
                self.assertEqual(a * c + b * d, 0)
                self.assertEqual(a * a + b * b, 1)
                self.assertEqual(c * c + d * d, 1)
        self.assertEqual(rope.circle(F(1, 2)), (F(3, 5), F(4, 5)))

    def test_chebyshev_against_repeated_products(self):
        for t in (0, 1, -1, F(-5, 3), F(7, 4), F(2, 5)):
            c, s = rope.circle(t)
            x, y = 1, 0
            for m in range(38):
                a, b, d = rope.homogeneous(t, m)
                self.assertGreater(d, 0)
                self.assertEqual(gcd(a, b, d), 1)
                self.assertEqual((a, b), (x * d, y * d))
                self.assertEqual(rope.power(t, -m), (x, -y))
                x, y = x * c - y * s, y * c + x * s

    def test_multihead(self):
        bands = (1, F(-1, 2))
        x = (1, 2, 3, 4, 5, -6, -7, 8)
        y = rope.rotate(x, bands, 1)
        self.assertEqual(y, (-2, 1, 5, 0, 6, 5, F(11, 5), F(52, 5)))
        self.assertEqual(rope.norm2(y), rope.norm2(x))
        self.assertEqual(rope.rotate(y, bands, -1), x)

    def test_head_independence(self):
        bands = (F(1, 5), F(3, 4))
        x, y = (1, -2, 3, -4), (2, 7, 1, 8)
        for m in (-11, 0, 7):
            self.assertEqual(rope.rotate(x+y, bands, m),
                             rope.rotate(x, bands, m) + rope.rotate(y, bands, m))

    def test_relative_position(self):
        q = (2, F(-1, 6), 7, 4)
        k = (F(2, 3), 5, -9, -1)
        bands = (F(2, 3), F(1, 5))
        for m, n, shift in ((2, -4, 3), (-9, 0, -8), (7, 15, 32)):
            score = rope.dot(q, rope.rotate(k, bands, n - m))
            for delta in (0, shift):
                left = rope.rotate(q, bands, m + delta)
                right = rope.rotate(k, bands, n + delta)
                self.assertEqual(rope.dot(left, right), score)


class ProjectionTests(unittest.TestCase):
    def test_affine_and_folded_projection(self):
        codes = ((-3, 2, 1), (5, 0, 1), (2, 4, 6), (-4, 2, 5))
        scales = (F(1, 7), F(2, 3), 1, F(1, 2))
        w = rope.fold(codes, scales)
        h, b = (2, 7, -1), (3, 4, F(1, 4), -3)
        expected = (1, 6, 26, F(1, 2))
        self.assertEqual(rope.project(w, h), expected)
        bands = (F(1, 2), F(2, 7))
        for m in (-5, 0, 19):
            joint, split = rope.affine(w, h, b, bands, m)
            self.assertEqual(joint, rope.rotate((4, 10, F(105, 4), F(-5, 2)), bands, m))
            self.assertEqual(joint, split)

    def test_bias_as_an_extra_column(self):
        codes = ((1, 2), (-1, 0), (3, 2), (0, -1))
        w = rope.fold(codes, (1, F(2, 7), F(3, 8), 2))
        h, b = (3, 4), (F(5, 3), -3, 0, 2)
        augmented = tuple(row + (bias,) for row, bias in zip(w, b))
        bands = (F(1, 3), F(1, 5))
        joint, split = rope.affine(w, h, b, bands, 37)
        folded = rope.rotate(rope.project(augmented, h+(1,)), bands, 37)
        self.assertEqual(folded, joint)
        self.assertEqual(folded, split)

    def test_rounding_can_break_equivariance(self):
        bands = (F(1, 2),)
        joint, split = rope.affine(((1,), (0,)), (1,), (1, 0), bands, 1)
        self.assertEqual(joint, split)
        rounded_joint = tuple(map(round, joint))
        rounded_split = tuple(2 * round(x) for x in rope.rotate((1, 0), bands, 1))
        self.assertNotEqual(rounded_joint, rounded_split)

    def test_score_matrix_by_explicit_rotation(self):
        q = ((1, -1, 4, 8), (3, 6, 2, 1), (-4, 7, 0, 2))
        k = ((-2, 3, 5, -1), (6, 0, 1, 2), (5, 7, 9, 11))
        bands, pos = (F(1, 2), F(1, 7)), (-4, 0, 3)
        left = [rope.rotate(x, bands, m) for x, m in zip(q, pos)]
        right = [rope.rotate(x, bands, m) for x, m in zip(k, pos)]
        direct = tuple(tuple(rope.dot(x, y) for y in right) for x in left)
        self.assertEqual(rope.scores(q, k, bands, pos), direct)
        self.assertEqual(rope.scores(q, k, bands, pos, -9), direct)
        self.assertEqual(rope.frobenius2(direct), sum(x**2 for row in direct for x in row))

    def test_long_shift_preserves_batched_scores(self):
        q = ((1, 3, 5, 6), (2, 4, 1, -8))
        k = ((-3, 5, 2, 3), (2, 4, -1, -1))
        pos, bands = (-3, 0), (F(1, 3),)
        for queries, keys in ((q, k), (k, q)):
            start = rope.scores(queries, keys, bands, pos)
            end = rope.scores(queries, keys, bands, pos, 65536)
            self.assertEqual(start, end)
            self.assertEqual(rope.frobenius2(start), rope.frobenius2(end))


class ScalingTests(unittest.TestCase):
    def test_geometric_stretch(self):
        bands = (1, F(1, 3), F(1, 9), F(1, 27))
        self.assertEqual(rope.ntk(bands, 1), bands)
        self.assertEqual(rope.ntk(bands, F(4, 3)), (1, F(1, 4), F(1, 16), F(1, 64)))

    def test_piecewise_stretch(self):
        bands = tuple(F(1, i) for i in (1, 2, 3, 5, 6, 7))
        r = rope.ramp(bands, 2, 6)
        self.assertEqual(r, (0, 0, F(1, 4), F(3, 4), 1, 1))
        self.assertEqual(rope.yarn(bands, 1, r), bands)
        self.assertEqual(rope.yarn(bands, 4, r),
                         (1, F(1, 2), F(13, 48), F(7, 80), F(1, 24), F(1, 28)))

    def test_obstructions(self):
        cases = rope.witnesses()
        self.assertEqual(cases["periodic"], (7, 32775, -5, -5))
        self.assertEqual(cases["scaled"], (1, 8193, 5, 5, 4, 0))
        self.assertEqual(cases["nonunit"], (F(3, 5), F(3, 5), F(-7, 25)))
        self.assertEqual(cases["nonlinear"], (4, F(44, 25)))
        r = cases["bad_ramp"]
        bands = (1, F(3, 4), F(2, 3), F(1, 2))
        unchecked = [t * (1 - w + F(w) / 4) for t, w in zip(bands, r)]
        self.assertLess(unchecked[1], unchecked[2])
        with self.assertRaises(ValueError):
            rope.yarn(bands, 4, r)

    def test_schedule_validation(self):
        for bands in ((), (0,), (1, 0), (1, 1), (1, 2), (1, -1)):
            with self.assertRaises(ValueError):
                rope.ntk(bands, 2)
        with self.assertRaises(ValueError):
            rope.ntk((1,), F(2, 3))
        with self.assertRaises(ValueError):
            rope.yarn((1,), F(1, 2), (1,))
        for weights in ((0,), (1, 0), (0, 2), (-1, 1), (0, 0, 1)):
            with self.assertRaises(ValueError):
                rope.yarn((2, 1), 2, weights)
        for lo, hi in ((-1, 2), (5, 5), (5, 4)):
            with self.assertRaises(ValueError):
                rope.ramp((2, 1), lo, hi)


class InputTests(unittest.TestCase):
    def test_types(self):
        for bad in (True, "1/2", 0.5, None):
            with self.assertRaises(TypeError):
                rope.circle(bad)
            with self.assertRaises(TypeError):
                rope.power(1, bad)
            with self.assertRaises(TypeError):
                rope.rotate((bad, 1), (1,), 1)
        with self.assertRaises(TypeError):
            rope.fold(((F(1, 2),),), (1,))

    def test_shapes(self):
        for x, bands in (((), (1,)), ((1, 2), ()), ((1,), (1,)), ((1, 2), (1, 2))):
            with self.assertRaises(ValueError):
                rope.rotate(x, bands, 0)
        with self.assertRaises(ValueError):
            rope.dot((1,), (1, 2))
        with self.assertRaises(ValueError):
            rope.project(((1,), (2,)), (2,), (3,))
        with self.assertRaises(ValueError):
            rope.project(((1,), (2, 3)), (2,))
        with self.assertRaises(ValueError):
            rope.fold(((1,),), (0,))
        with self.assertRaises(ValueError):
            rope.scores(((1, 2),), ((1, 2),), (1,), (1, 2))


if __name__ == "__main__":
    unittest.main()
