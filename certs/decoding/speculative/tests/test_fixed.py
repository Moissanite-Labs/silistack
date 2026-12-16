import itertools
import unittest
from fractions import Fraction

from speculative_certs import fixed
from speculative_certs.coupling import couple


def triples(d):
    for a in range(d + 1):
        for b in range(d + 1 - a):
            yield a, b, d - a - b


class CountTests(unittest.TestCase):
    def test_uniform_rank_transport(self):
        # Enumerate proposal tickets and all independent fallback tickets.
        for d in range(1, 6):
            for p, q in itertools.product(triples(d), repeat=2):
                c = couple((Fraction(x, d) for x in p), (Fraction(x, d) for x in q))
                a, res, cdf = fixed.scan(p, q)
                self.assertTrue(fixed.verify(p, q, d, res, cdf, a))
                self.assertEqual(a, c.alpha * d)
                qc = tuple(itertools.accumulate(q))
                h = max(1, d - a)
                matrix = [[0] * 3 for _ in p]
                for rank in range(d * h):
                    token = fixed.emit(p, qc, cdf, rank)
                    draft = next(j for j, end in enumerate(qc) if rank < h * end)
                    matrix[token][draft] += 1
                self.assertEqual(fixed.emit(p, qc, cdf, d * h), 3)
                for i, j in itertools.product(range(3), repeat=2):
                    count = fixed.cell(p, q, d - a, i, j)
                    self.assertEqual(matrix[i][j], count)
                    self.assertEqual(Fraction(count, d * h), c.joint(i, j))

    def test_permutation_and_scaling(self):
        p, q = (6, 4, 2), (3, 9, 0)
        a, res, _ = fixed.scan(p, q)
        for order, scale in itertools.product(itertools.permutations(range(3)), (1, 7, 10**8)):
            pp, qq = [tuple(v[i] * scale for i in order) for v in (p, q)]
            aa, rr, cc = fixed.scan(pp, qq)
            self.assertTrue(fixed.verify(pp, qq, 12 * scale, rr, cc, aa))
            self.assertEqual(aa, a * scale)
            self.assertEqual(rr, tuple(res[i] * scale for i in order))
            for i, j in itertools.product(range(3), repeat=2):
                old = fixed.cell(p, q, 12 - a, order[i], order[j])
                self.assertEqual(fixed.cell(pp, qq, 12 * scale - aa, i, j), old * scale**2)

    def test_boundary(self):
        d = 2**32 - 1
        p, q = (0, d), (d, 0)
        a, res, cdf = fixed.scan(p, q)
        self.assertTrue(fixed.verify(p, q, d, res, cdf, a))
        self.assertEqual(fixed.cell(p, q, d, 1, 0), d**2)
        self.assertEqual(fixed.emit(p, (d, d), cdf, d**2 - 1), 1)
        self.assertEqual(fixed.emit(p, (d, d), cdf, d**2), 2)
        self.assertEqual(fixed.emit(p, (d, d), cdf, -1), 2)
        self.assertEqual(fixed.draw((), 0), 0)
        for ticket in [-1, False, Fraction(1)]:
            with self.assertRaises(ValueError):
                fixed.draw((1,), ticket)

    def test_reject_invalid_evidence(self):
        good = [(2, 3), (4, 1), 5, (0, 2), (0, 2), 3]
        self.assertTrue(fixed.verify(*good))
        for i, field in enumerate(good):
            invalid = [None, False, -1, "3", 2**32, Fraction(3)]
            if type(field) is tuple:
                invalid.extend([(), (1,), (False, 2), (0, 2**32), (0, 1)])
            for value in invalid:
                sample = good.copy()
                sample[i] = value
                self.assertFalse(fixed.verify(*sample))
        self.assertFalse(fixed.verify([0], [0], 0, [0], [0], 0))
