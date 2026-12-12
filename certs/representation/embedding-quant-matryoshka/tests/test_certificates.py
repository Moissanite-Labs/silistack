"""Algebraic contracts, boundary examples, and exhaustive short-vector checks."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import certificates as cert
import corpus
import records


class Contracts(unittest.TestCase):
    """These small tests also run unchanged against every mutated module."""

    lib = cert

    def test_exact_inputs(self):
        c = self.lib
        self.assertEqual(c.dot((2, -3, F(1, 2)), (5, 1, -1)), F(13, 2))
        self.assertEqual(c.difference((2, -3), (4, 4)), (-2, -7))
        self.assertEqual(c.energy(()), 0)
        self.assertEqual(c.energy((-3, 0, F(3, 4))), F(153, 16))
        for a, b in (([], []), ([1], [2, 3]), ([0.5], [1]), ([True], [2]), ([1], [False])):
            with self.assertRaises(ValueError):
                c.dot(a, b)
            with self.assertRaises(ValueError):
                c.difference(a, b)
        with self.assertRaises(ValueError):
            c.energy([1.5])

    def test_nested_norms(self):
        c = self.lib
        self.assertEqual(c.LADDER, (16, 32, 64, 128, 256))
        self.assertEqual(c.energy_ladder([2] * 256), (64, 128, 256, 512, 1024))
        self.assertEqual(c.energy_ladder([F(1, 7), 0, 0, -2], [1, 3, 4]),
                         (F(1, 49), F(1, 49), F(197, 49)))
        for widths in ((), (2,), (4,), (0, 3), (-1, 3), (1, 1, 3), (2, 1, 3), (True, 3)):
            with self.assertRaises(ValueError):
                c.energy_ladder([1, 2, 3], widths)

    def test_margin_strictness(self):
        c = self.lib
        for delta, qt, dt, verdict in (
            (3, 1, 8, True), (3, 2, 5, False), (3, 3, 3, False), (3, 2, 4, True),
            (2, 1, 5, False), (1, 9, 0, True), (0, 0, 0, False), (-5, 1, 1, False),
            (F(1, 2), F(1, 3), F(2, 3), True), (F(1, 2), F(1, 2), F(2, 3), False),
            (1 + F(1, 2**100), 1, 1, True), (1 - F(1, 2**100), 1, 1, False),
        ):
            self.assertIs(c.sufficient(delta, qt, dt), verdict)
        for case in ((1, -1, 2), (1, 2, -1), (2, 0.5, 1), (1.0, 0, 0), (1, 0, 0.5)):
            with self.assertRaises(ValueError):
                c.sufficient(*case)

    def test_pair_audit(self):
        c = self.lib
        q, x, y = [2, 3, -2], [4, 3, 3], [2, 2, 1]
        self.assertEqual(c.pair_terms(q, x, y, 1), (4, 13, 5, 3))
        self.assertEqual(c.pair_terms(q, x, y, 2), (7, 4, 4, 3))
        self.assertEqual(c.pair_terms(q, x, y, 3), (3, 0, 0, 3))
        for d in (0, -1, 4, True):
            with self.assertRaises(ValueError):
                c.pair_terms(q, x, y, d)
        with self.assertRaises(ValueError):
            c.pair_terms(q[:-1], x, y, 1)

    def test_prefix_obstructions(self):
        c = self.lib
        for tail, full in ((-2, -1), (-1, 0), (2, 3)):
            docs = [[1, tail], [0, 0]]
            q = [1, 1]
            terms = c.pair_terms(q, *docs, 1)
            self.assertEqual(terms, (1, 1, tail**2, full))
            self.assertFalse(c.sufficient(*terms[:3]))
            meta = c.prepare_tails(q, docs, 1)
            self.assertIsNone(c.prefix_topk([1], [[1], [0]], 1, meta))

    def test_boundary_comparisons(self):
        c = self.lib
        q = [2, -1, 3]
        docs = [[-6, 0, 4], [7, 1, 1], [-4, -1, 2], [7, 0, 3]]
        meta = c.prepare_tails(q, docs, 1)
        self.assertEqual(meta, c.Tails(1, 3, 10, (10, 5, 1, 5, 5, 2)))
        pre = [doc[:1] for doc in docs]
        # A tie between two winners is harmless for k=2. It blocks k=1.
        self.assertEqual(c.prefix_topk([2], pre, 2, meta), (1, 3))
        self.assertIsNone(c.prefix_topk([2], pre, 1, meta))
        self.assertIsNone(c.prefix_topk([2], pre, 2, meta, ordered=True))
        with self.assertRaises(ValueError):
            c.prefix_topk([2], pre, 2, meta, ordered=1)
        all_coords = c.prepare_tails(q, docs, 3)
        self.assertEqual(all_coords, c.Tails(3, 3, 0, (0,) * 6))
        self.assertEqual(c.prefix_topk(q, docs, 2, all_coords), (3, 1))
        self.assertEqual(c.prefix_topk(q, docs, 2, all_coords, ordered=True), (3, 1))
        # The last outsider, far below the boundary, has an enormous tail.
        risky = [[6, 1], [5, 0], [0, 0], [-2, 100]]
        meta = c.prepare_tails([1, 1], risky, 1)
        self.assertIsNone(c.prefix_topk([1], [[6], [5], [0], [-2]], 2, meta))

    def test_internal_inversion(self):
        c = self.lib
        q = [1, 1]
        docs = [[8, 0], [7, 2], [1, 0]]
        meta = c.prepare_tails(q, docs, 1)
        pre = [doc[:1] for doc in docs]
        self.assertEqual(c.prefix_topk([1], pre, 2, meta), (0, 1))
        self.assertIsNone(c.prefix_topk([1], pre, 2, meta, ordered=True))
        self.assertEqual(c.prefix_topk(q, docs, 2, c.prepare_tails(q, docs, 2),
                                       ordered=True), (1, 0))

    def test_invalid_metadata(self):
        c = self.lib
        docs = [[1], [2]]
        for d in (0, 2, True):
            with self.assertRaises(ValueError):
                c.prepare_tails([1], docs, d)
        for bad in ([], [[1]], [[1, 1], [2]]):
            with self.assertRaises(ValueError):
                c.prepare_tails([1], bad, 1)
        for k in (-1, 0, 2, 3, True):
            with self.assertRaises(ValueError):
                c.prefix_topk([1], docs, k, c.Tails(1, 2, 1, (1,)))
        for fields in ((1, 2, 0, ()), (1, 2, 1, (1, 2)), (2, 2, 1, (1,)),
                       (1, 0, 1, (1,)), (1, 2, -1, (2,)), (1, 2, 0, (-1,)),
                       (True, 2, 1, (0,)), (1, True, 1, (0,))):
            with self.assertRaises(ValueError):
                c.prefix_topk([1], docs, 1, c.Tails(*fields))

    def test_bit_order_and_binary(self):
        c = self.lib
        self.assertEqual(c.sign_bits([1, -1, 0, F(-1, 3), 9]), 21)
        self.assertEqual(c.sign_bits([-1] * 256 + [1]), 1 << 256)
        self.assertEqual(c.binary_dot([-1, 1, -1, 1, 1], [-1, -1, -1, 1, 1]), 3)
        self.assertEqual(c.binary_dot([1, -1, 1], [-1, 1, -1]), -3)
        for bad in ([], [0.5]):
            with self.assertRaises(ValueError):
                c.sign_bits(bad)
        for bad in (0, 2, -2, True, -1.0):
            with self.assertRaises(ValueError):
                c.binary_dot([bad], [1])
            with self.assertRaises(ValueError):
                c.binary_dot([1], [bad])
        with self.assertRaises(ValueError):
            c.binary_dot([1, -1], [1])

    def test_ternary(self):
        c = self.lib
        self.assertEqual(c.planes([0, -1, 1, 1, -1]), (12, 18))
        a = [1, -1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 0, 0]
        b = [1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 0, 1, 0]
        self.assertEqual(c.intersections(a, b), (1, 2, 3, 4))
        self.assertEqual(c.intersections([-1, 0], [0, 1]), (0, 0, 0, 0))
        self.assertEqual(c.ternary_dot(a, b), -4)
        for bad in ([], [2], [-2], [False], [0.0]):
            with self.assertRaises(ValueError):
                c.planes(bad)
        with self.assertRaises(ValueError):
            c.ternary_dot([1], [0, 1])

    def test_int8_bound(self):
        c = self.lib
        q = [-128, 127, 0, 5, -17]
        self.assertEqual(c.asymmetric(q, [-1, 1, 1, 1, -1]), (277, 277))
        self.assertEqual(c.asymmetric(q, [1, -1, 1, -1, 1]), (-277, 277))
        self.assertEqual(c.asymmetric(q, [1, 1, 1, 1, -1]), (21, 277))
        for bad in (-129, 128, True, 0.0):
            with self.assertRaises(ValueError):
                c.asymmetric([bad], [-1])
        for doc in ([1, 1], [0], [2]):
            with self.assertRaises(ValueError):
                c.asymmetric([1], doc)

    def test_rotation(self):
        c = self.lib
        x = [1, 2, 4, 8]
        self.assertEqual(c.hadamard([3]), (3,))
        self.assertEqual(c.hadamard(x), (F(15, 2), F(-5, 2), F(-9, 2), F(3, 2)))
        self.assertEqual(c.hadamard(c.hadamard(x)), tuple(x))
        for d in (0, 2, 8, 9, 12):
            with self.assertRaises(ValueError):
                c.hadamard([1] * d)
        with self.assertRaises(ValueError):
            c.hadamard([1.5] * 4)


class CrossChecks(unittest.TestCase):
    def test_all_short_binary_and_ternary_pairs(self):
        for alphabet, d, score in (((-1, 1), 6, cert.binary_dot),
                                   ((-1, 0, 1), 4, cert.ternary_dot)):
            vectors = list(product(alphabet, repeat=d))
            for a, b in product(vectors, repeat=2):
                self.assertEqual(score(a, b), sum(x * y for x, y in zip(a, b)))

    def test_all_single_byte_asymmetric_scores(self):
        for t, sign in product(range(-128, 128), (-1, 1)):
            self.assertEqual(cert.asymmetric([t], [sign]), (t * sign, abs(t)))

    def test_small_margin_theorem(self):
        vectors = tuple(product(range(-2, 3), repeat=2))
        for q, x, y in product(vectors, repeat=3):
            delta, qt, dt, full = cert.pair_terms(q, x, y, 1)
            self.assertEqual(full, cert.dot(q, x) - cert.dot(q, y))
            if cert.sufficient(delta, qt, dt):
                self.assertGreater(full, 0)

    def test_rotation_of_spikes(self):
        for d in (4, 16, 64, 256):
            x, y = [F(0)] * d, [F(0)] * d
            x[1], y[2] = F(3, 7), F(5, 7)
            hx, hy = cert.hadamard(x), cert.hadamard(y)
            self.assertEqual(cert.sign_bits(x), cert.sign_bits(y))
            self.assertEqual((cert.sign_bits(hx) ^ cert.sign_bits(hy)).bit_count(), d // 2)
            self.assertEqual(cert.dot(hx, hy), 0)
            self.assertEqual(cert.energy(cert.difference(hx, hy)), F(34, 49))

    def test_prefix_only_search(self):
        denom, query, docs = corpus.retrieval()
        q = tuple(F(t, denom) for t in query)
        docs = [tuple(F(t, denom) for t in row) for row in docs]
        for d in cert.LADDER:
            meta = cert.prepare_tails(q, docs, d)
            # These immutable copies have no tail storage or parent references.
            indices = cert.prefix_topk(q[:d], [row[:d] for row in docs], 3, meta)
            self.assertEqual(indices, (1, 3, 5))
            ordered = cert.prefix_topk(q[:d], [row[:d] for row in docs], 3, meta, ordered=True)
            self.assertEqual(ordered, indices)
            scores = [cert.dot(q, row) for row in docs]
            self.assertEqual(set(indices), set(sorted(range(8), key=scores.__getitem__)[-3:]))

    def test_corpus(self):
        path = ROOT / 'data' / 'certificates.txt'
        self.assertEqual(path.read_bytes(), corpus.render().encode())
        rows = path.read_bytes().splitlines(keepends=True)
        tags = Counter(records.check_line(row) for row in rows)
        self.assertEqual(tags, dict(E=32, P=135, B=96, T=96, A=96, H=16))
        claims = [tuple(map(int, r.split()[-5:])) for r in rows if r.startswith(b'P ')]
        self.assertEqual(sum(c[-1] for c in claims), 94)
        self.assertTrue(all(c[-1] for c in claims[:90]))
        self.assertEqual(sum(delta > 0 > full for delta, _, _, full, _ in claims), 7)
        self.assertIn((1, 1, 4, -1, 0), claims)

    def test_forged_tail(self):
        spoof = next(row for row in corpus.rows() if row[-5:] == (1, 1, 4, -1, 0))
        forged = (*spoof[:-5], 1, 0, 4, -1, 1)
        with self.assertRaisesRegex(ValueError, "forged Cauchy-Schwarz"):
            records.check_line((' '.join(map(str, forged)) + '\n').encode())


if __name__ == '__main__':
    unittest.main()
