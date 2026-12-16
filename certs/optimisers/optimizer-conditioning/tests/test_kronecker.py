"""Rational matrix identities, strict domain checks and nonseparability."""

import sys
import unittest
from fractions import Fraction as Q
from itertools import permutations
from math import prod
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from certs.kronecker import (
    certify, diagonal, identity, inverse, kron, ldl, matmul, matrix,
    obstruction, rearrange, records, transpose, vec,
)


def leading_minor(a, size):
    """Compute the determinant directly by permutations, independent of LDL."""
    total = Q()
    for perm in permutations(range(size)):
        swaps = sum(x > y for i, x in enumerate(perm) for y in perm[i+1:])
        total += (-1)**swaps * prod(a[i][j] for i, j in enumerate(perm))
    return total


class ExactMatrixTests(unittest.TestCase):
    def test_freeze_and_validate(self):
        self.assertEqual(matrix(iter([[1, Q(-1, 2)]])), ((Q(1), Q(-1, 2)),))
        for rows in ([], [[]], [[1, 2], [3]]):
            with self.assertRaises(ValueError):
                matrix(rows)
        for x in (1.0, True, "1", None):
            with self.assertRaises(TypeError):
                matrix(((x,),))
        with self.assertRaises(ValueError):
            matmul(identity(2), identity(3))
        with self.assertRaises(ValueError):
            identity(0)

    def test_reject_invalid_curvature(self):
        for bad in (
            ((0,),), ((-2, 0), (0, -3)), ((1, 2), (2, 1)), ((1, 1), (1, 1)),
            ((1, 2), (0, 1)), ((1, 2, 3), (0, 1, 2)),
        ):
            with self.subTest(matrix=bad), self.assertRaises(ValueError):
                inverse(bad)

    def test_triangular_solve(self):
        a = ((4, 2, -4), (2, 3, 2), (-4, 2, 15))
        unit, pivots = ldl(a)
        self.assertEqual(unit, ((1, 0, 0), (Q(1, 2), 1, 0), (-1, 2, 1)))
        self.assertEqual(pivots, (4, 2, 3))
        self.assertEqual(matmul(inverse(a), a), identity(3))

    def test_small_positive_pivot(self):
        scale = 1 << 120
        a = ((1, 1), (1, 1 + Q(1, scale)))
        self.assertEqual(ldl(a)[1], (1, Q(1, scale)))
        self.assertEqual(inverse(a), ((scale + 1, -scale), (-scale, scale)))

    def test_column_stacking_with_asymmetric_factors(self):
        left, right = ((1, 2, 3), (4, 5, 6)), ((1, 0), (3, -1))
        g = ((2, 3, 4), (5, 6, 7))
        self.assertEqual(vec(g), (2, 5, 3, 6, 4, 7))
        action = matmul(kron(left, right), ((x,) for x in vec(g)))
        self.assertEqual(vec(action), vec(matmul(matmul(right, g), transpose(left))))

    def test_principal_minors_and_inverse(self):
        left, right = ((3, 1), (1, 2)), ((4, -1), (-1, 3))
        proof = certify(left, right, ((1, -3), (2, 4)))
        product = kron(left, right)
        self.assertEqual(proof.left_minors, (3, 5))
        self.assertEqual(proof.right_minors, (4, 11))
        self.assertEqual(proof.product_minors, tuple(leading_minor(product, n) for n in range(1, 5)))
        self.assertEqual(matmul(product, proof.inverse), identity(4))
        self.assertEqual(proof.condition, 1)

    def test_rectangle_and_fractional_factors(self):
        left = ((2, Q(1, 3)), (Q(1, 3), 3))
        right = diagonal((Q(2, 3), 2, 7))
        gradient = ((1, 2), (3, 4), (5, 6))
        proof = certify(left, right, gradient)
        self.assertEqual(proof.action, vec(matmul(matmul(right, gradient), left)))
        self.assertEqual(proof.product_minors[-1], Q(53, 9)**3 * Q(28, 3)**2)
        with self.assertRaises(ValueError):
            certify(left, right, transpose(gradient))


class ObstructionTests(unittest.TestCase):
    def test_rank_one_rearrangement(self):
        left, right = ((3, 1), (2, -4)), ((5, 2, 0), (2, 2, 1), (0, 1, 3))
        outer = tuple(tuple(x * y for y in vec(transpose(right))) for x in vec(transpose(left)))
        self.assertEqual(rearrange(kron(left, right), 3), outer)
        for n in (0, -1, 3):
            with self.assertRaises(ValueError):
                rearrange(identity(4), n)

    def test_exact_singular_gap(self):
        proof = obstruction()
        self.assertEqual(proof.hessian, diagonal((7, 1, 1, 7)))
        self.assertEqual(proof.singular_values, (8, 6, 0, 0))
        self.assertEqual(proof.nearest, diagonal((4,) * 4))
        self.assertEqual(proof.norm, 10)
        self.assertEqual(proof.gap_floor, 4)
        self.assertEqual(proof.optimum, 7)
        b = rearrange(proof.hessian, 2)
        self.assertEqual(b[0][0] * b[3][3] - b[0][3] * b[3][0], 48)
        self.assertEqual(matmul(inverse(proof.nearest), proof.hessian),
                         diagonal((Q(7, 4), Q(1, 4), Q(1, 4), Q(7, 4))))

    def test_fractional_scale_invariance(self):
        proof = obstruction(Q(17, 9), Q(7, 9))
        self.assertEqual(proof.norm, Q(26, 9))
        self.assertEqual(proof.gap_floor, Q(9, 4))
        self.assertEqual(proof.optimum, Q(17, 7))
        for p, q in ((0, 0), (1, 1), (1, 2), (1, -1), (3, 1)):
            with self.assertRaises(ValueError):
                obstruction(p, q)

    def test_encoded_product(self):
        rows = records()
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(set(rows)), len(rows))
        for row in rows[:32]:
            self.assertEqual(len(row), 33)
            _, a, b, d, r, s, t = row[:7]
            upper = iter(Q(x, row[21]) for x in row[22:32])
            decoded = [[Q()] * 4 for _ in range(4)]
            for i in range(4):
                for j in range(i, 4):
                    decoded[i][j] = decoded[j][i] = next(upper)
            product = kron(((a, b), (b, d)), ((r, s), (s, t)))
            self.assertEqual(matmul(decoded, product), identity(4))
        self.assertEqual(rows[32], (21, 7, 1, 8, 6, 10, 4, 4, 1, 7, 1))


if __name__ == "__main__":
    unittest.main()
