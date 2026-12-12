"""Check rational pruning against reconstruction in calibration space."""

import sys
import unittest
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exact


X = ((Q(3, 2), -1, 2, 0), (0, 2, 1, Q(1, 3)), (0, 0, 5, -2),
     (0, 0, 0, Q(3, 2)), (2, 1, -1, Q(4, 3)))
W = (Q(4, 5), -2, Q(5, 3), -Q(7, 6))


def reconstruction(delta):
    residuals = (sum(row[j] * delta[j] for j in range(4)) for row in X)
    return Q(1, 2) * sum(r * r for r in residuals)


class LinearAlgebra(unittest.TestCase):
    def test_integer_normalization(self):
        matrix = exact.ridge(((3, 1), (1, 2)), 1)
        self.assertTrue(all(type(v) is Q for row in matrix for v in row))
        self.assertEqual(matrix, ((4, 1), (1, 3)))

    def test_exact_factorization(self):
        h = exact.gram(X)
        lower, d = exact.ldl(h)
        for i, j in product(range(4), repeat=2):
            gram_entry = sum(row[i] * row[j] for row in X)
            self.assertEqual(h[i][j], gram_entry)
            reconstructed = sum(lower[i][k] * d[k] * lower[j][k] for k in range(4))
            self.assertEqual(reconstructed, gram_entry)
            if i <= j:
                self.assertEqual(lower[i][j], int(i == j))
        self.assertTrue(all(p > 0 for p in d))

    def test_inverse_and_solve(self):
        h = exact.gram(X)
        inv = exact.inverse(h)
        self.assertEqual(exact.matvec(h, exact.solve(h, W)), W)
        for j, column in enumerate(zip(*inv)):
            self.assertEqual(exact.matvec(h, column), tuple(int(i == j) for i in range(4)))

    def test_exact_singularity_and_ridge(self):
        x, v, lam = exact.singular_fixture()
        h = exact.gram(x)
        self.assertTrue(any(v))
        self.assertEqual(exact.matvec(x, v), (0, 0))
        self.assertEqual(exact.matvec(h, v), (0, 0, 0))
        self.assertEqual(exact.loss(h, v), 0)
        for fn in (exact.ldl, exact.inverse, lambda a: exact.obs(a, v, (2,))):
            with self.assertRaisesRegex(ValueError, "nonpositive pivot"):
                fn(h)
        regular = exact.ridge(h, lam)
        self.assertEqual(exact.ldl(regular)[1], (Q(3, 2), Q(3, 2), Q(7, 6)))
        self.assertEqual(exact.matvec(regular, v), tuple(lam * t for t in v))
        self.assertEqual(exact.solve(regular, v), tuple(t / lam for t in v))
        self.assertGreater(exact.obs(regular, v, (2,)).gap, 0)

    def test_exact_small_positive_pivot(self):
        eps = Q(1, 2 ** 90)
        h = exact.gram(((1, 1), (0, eps)))
        self.assertEqual(exact.ldl(h)[1], (1, eps ** 2))
        self.assertEqual(exact.inverse(h)[1][1], 2 ** 180)

    def test_reject_invalid_matrix_and_vector(self):
        for bad in (None, (), ((),), (1, 2), ((1, 2), (3,)), ((1, 2),), ((1, 1), (0, 1)),
                    ((1, 2), (2, 1)), ((-1,),), ((True,),), ((1.0,),)):
            with self.subTest(matrix=bad), self.assertRaises(ValueError):
                exact.ldl(bad)
        for v in ((), (1, 2), (False,), (1.0,)):
            with self.assertRaises(ValueError):
                exact.solve(((1,),), v)
        for lam in (0, -1, 1.0, True):
            with self.assertRaises(ValueError):
                exact.ridge(((1,),), lam)


class Compensation(unittest.TestCase):
    def test_singleton_inverse_formula(self):
        h = exact.gram(X)
        inv = exact.inverse(h)
        scores = exact.single_scores(h, W)
        for q in range(4):
            result = exact.obs(h, W, q)
            self.assertEqual(result, exact.obs(h, W, (q,)))
            self.assertEqual(result.delta, tuple(-W[q] * row[q] / inv[q][q] for row in inv))
            self.assertEqual(result.loss, W[q] ** 2 / (2 * inv[q][q]))
            self.assertEqual(result.loss, scores[q])
            self.assertGreater(result.gap, 0)

    def test_stationarity_and_gap_on_every_support(self):
        h = exact.gram(X)
        for count in range(5):
            for pruned in combinations(range(4), count):
                with self.subTest(pruned=pruned):
                    result = exact.obs(h, W, reversed(pruned))
                    self.assertEqual(result.pruned, pruned)
                    self.assertEqual(result.loss, reconstruction(result.delta))
                    naive = tuple(-W[i] if i in pruned else 0 for i in range(4))
                    self.assertEqual(result.naive, reconstruction(naive))
                    correction = tuple(u - v for u, v in zip(result.delta, naive))
                    self.assertEqual(result.gap, reconstruction(correction))
                    self.assertEqual(result.gap > 0, any(correction))
                    for j in range(4):
                        if j in pruned:
                            self.assertEqual(result.delta[j], -W[j])
                            continue
                        self.assertEqual(result.gradient[j], 0)
                        for step in (Q(1, 7), Q(-3, 11)):
                            trial = list(result.delta)
                            trial[j] += step
                            self.assertEqual(reconstruction(trial) - result.loss,
                                             step ** 2 * sum(row[j] ** 2 for row in X) / 2)

    def test_survivor_sign(self):
        h = exact.gram(((1, 1), (1, 0)))
        result = exact.obs(h, (2, 3), (0,))
        self.assertEqual(result.delta, (-2, 2))
        self.assertEqual((result.loss, result.naive, result.gap), (2, 4, 2))
        self.assertEqual(exact.matvec(h, (-2, -2))[1], -4)
        self.assertGreater(exact.loss(h, (-2, -2)), result.naive)

    def test_zero_gap(self):
        h = ((1, 0), (0, 2))
        for v in (0, -4):
            self.assertEqual(exact.obs(h, (v, 2), (0,)).gap, 0)
        self.assertEqual(exact.obs(((1, 1), (1, 2)), (0, 2), (0,)).delta, (0, 0))

    def test_reject_invalid_pruning(self):
        h = exact.gram(X)
        for indices in (False, "", None, 4, (-1,), (4,), (True,), (Q(1),), (2, 0, 2)):
            with self.assertRaises(ValueError):
                exact.obs(h, W, indices)
        for n in (-1, 5, True, Q(2)):
            with self.assertRaises(ValueError):
                exact.select(W, n)
            with self.assertRaises(ValueError):
                exact.joint(h, W, n)
            with self.assertRaises(ValueError):
                exact.greedy(h, W, n)


class Ranking(unittest.TestCase):
    def test_greedy_counterexample(self):
        x, w = exact.greedy_fixture()
        h = exact.gram(x)
        self.assertEqual(exact.single_scores(h, w), (Q(9, 2), Q(32, 5), 8, Q(25, 2)))
        losses = [exact.obs(h, w, s).loss for s in combinations(range(4), 2)]
        self.assertEqual(losses, [Q(109, 10), Q(25, 2), 17, 8, Q(189, 10), Q(41, 2)])
        best = exact.joint(h, w, 2)
        self.assertEqual((best.pruned, best.loss), ((1, 2), 8))
        for update in (False, True):
            bad = exact.greedy(h, w, 2, recompute=update)
            self.assertEqual(bad.pruned, (0, 1))
            self.assertEqual(bad.loss - best.loss, Q(29, 10))

    def test_outlier_and_rescoring(self):
        x, w = exact.outlier_fixture()
        h = exact.gram(x)
        magnitude = exact.magnitude_scores(w)
        wanda = exact.wanda_scores(h, w)
        self.assertEqual(magnitude, (1, 16, 9, 4))
        self.assertEqual(wanda, (10000, 16, 9, 8))
        bad = exact.obs(h, w, exact.select(magnitude, 2))
        good = exact.obs(h, w, exact.select(wanda, 2))
        self.assertEqual((bad.pruned, bad.naive, bad.loss), ((0, 3), 5004, 5002))
        self.assertEqual((good.pruned, good.naive, good.loss), ((2, 3), Q(17, 2), Q(13, 2)))
        self.assertEqual(good, exact.joint(h, w, 2))
        self.assertEqual(good, exact.greedy(h, w, 2))
        self.assertEqual(exact.greedy(h, w, 2, recompute=False).pruned, (1, 3))

    def test_squared_scores_preserve_sign_symmetry(self):
        h = exact.gram(X)
        negated = tuple(-v for v in W)
        self.assertEqual(exact.wanda_scores(h, negated), exact.wanda_scores(h, W))
        self.assertEqual(exact.magnitude_scores(negated), exact.magnitude_scores(W))
        with self.assertRaises(ValueError):
            exact.wanda_scores(((-1,),), (1,))

    def test_diagonal_group_sizes_and_ties(self):
        for n, m in ((1, 4), (2, 4), (4, 8), (0, 4), (4, 4)):
            h = tuple(tuple(int(i == j) for j in range(m)) for i in range(m))
            w = (1,) * m
            expected = tuple(range(m - n))
            self.assertEqual(exact.select(w, n), expected)
            self.assertEqual(exact.joint(h, w, n).pruned, expected)
            self.assertEqual(exact.greedy(h, w, n).pruned, expected)


if __name__ == "__main__":
    unittest.main()
