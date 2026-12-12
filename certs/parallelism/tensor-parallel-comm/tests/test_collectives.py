"""Check intermediate ownership, word counts and exact rescaling."""

import sys
import unittest
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collectives as c


class Collectives(unittest.TestCase):
    def test_all_ranks_and_short_vectors(self):
        for p in range(1, 11):
            for n in (1, p, p + 3):
                # Distinct digits expose omitted and duplicated contributions.
                rows = [[Fraction((i + 1) * 32 ** r, i + 2) for i in range(n)]
                        for r in range(p)]
                original = [row.copy() for row in rows]
                expected = [list(map(sum, zip(*rows)))] * p
                for protocol in (c._ring, c._rabenseifner):
                    with self.subTest(p=p, n=n, protocol=protocol.__name__):
                        output, sent = protocol(rows)
                        self.assertEqual(output, expected)
                        self.assertEqual(sum(sent), 2 * n * (p - 1))
                        self.assertEqual(rows, original)
                        self.assertEqual(len(set(map(id, output))), p)

    def test_uneven_ring_volumes(self):
        widths = [0, 1, 2, 4, 3]
        rows = [[i + r for i in range(sum(widths))] for r in range(5)]
        output, sent = c._ring(rows, widths)
        self.assertEqual(output, [list(map(sum, zip(*rows)))] * 5)
        # Each sender skips two chunks, one per phase.
        self.assertEqual(sent, [17, 14, 13, 17, 19])

    def _trace(self, protocol, p):
        history = []
        exchange = c._exchange

        def capture(rows, sent, transfers, reduce):
            exchange(rows, sent, transfers, reduce)
            history.append((reduce, transfers, [row.copy() for row in rows]))

        with patch.object(c, "_exchange", capture):
            protocol([[1 << r] * p for r in range(p)])
        return history

    def test_ring_step_ownership(self):
        history = self._trace(c.ring, 4)
        self.assertEqual([reduce for reduce, _, _ in history], [True] * 3 + [False] * 3)
        for step, (_, transfers, rows) in enumerate(history):
            self.assertEqual(len(transfers), 4)
            for src, dst, lo, hi in transfers:
                self.assertEqual((dst, hi - lo), ((src + 1) % 4, 1))
            for r in range(4):
                if step < 3:
                    contributors = sum(1 << ((r - j) % 4) for j in range(step + 2))
                    self.assertEqual(rows[r][(r - step - 1) % 4], contributors)
                else:
                    self.assertEqual(rows[r].count(15), step - 1)

    def test_fold_halve_double_unfold(self):
        history = self._trace(c.rabenseifner, 5)
        self.assertEqual([reduce for reduce, _, _ in history], [True] * 3 + [False] * 3)
        self.assertEqual(history[0][1], [(0, 1, 0, 5)])
        self.assertEqual(history[-1][1], [(1, 0, 0, 5)])
        self.assertEqual(history[1][1][0], (1, 3, 3, 5))
        self.assertEqual(history[2][1][0], (1, 2, 2, 3))
        self.assertEqual(history[2][2][1][:2], [31, 31])
        self.assertEqual(history[-1][2], [[31] * 5] * 5)

    def test_bounds(self):
        for p in (1, 2, 3, 4, 8):
            lower = Fraction(2 * (p - 1), p)
            c.check_bandwidth(p, lower)
            c.check_bandwidth(p, lower + 1)
            with self.assertRaises(ValueError):
                c.check_bandwidth(p, lower - Fraction(1, 10 ** 16))
        for args in ((0, 1), (True, 0), (4, "3/2")):
            with self.assertRaises(ValueError):
                c.check_bandwidth(*args)

    def test_invalid_inputs(self):
        for protocol in (c.ring, c.rabenseifner):
            for rows in ([], [[]], [[1], [2, 3]]):
                with self.assertRaises(ValueError):
                    protocol(rows)
            for value in (True, 1.0, "1"):
                with self.assertRaises(TypeError):
                    protocol([[value]])
        for widths in ([1], [1, -1], [True, 0], [0, 0]):
            with self.assertRaises(ValueError):
                c.ring([[1], [2]], widths)

    def test_obstructions(self):
        truncated, forged = list(c.records())[-2:]
        self.assertEqual(truncated["bad_chunk"], 1)
        self.assertEqual(truncated["observed"], [1111, 2, 3333, 4444])
        self.assertEqual(truncated["ring_sent"], [6, 6, 6, 5])
        self.assertEqual(forged["lower_bound"], "3/2")
        with self.assertRaises(ValueError):
            c.check_bandwidth(forged["p"], Fraction(forged["claimed"]))


class Attention(unittest.TestCase):
    def test_order_and_association(self):
        blocks = [c.Summary(score, (Fraction(value),), Fraction(1))
                  for score, value in [(-3, 8), (-1, 2), (-1, -3)]]
        expected = c.Summary(-1, (Fraction(1),), Fraction(9, 4))
        for a, b, d in permutations(blocks):
            self.assertEqual(c.merge(c.merge(a, b), d), expected)
            self.assertEqual(c.merge(a, c.merge(b, d)), expected)

    def test_merge_rejects_inexact_scalars(self):
        good = c.Summary(0, (1,), 1)
        for bad in (c.Summary(True, (1,), 1), c.Summary(0, (1.0,), 1), c.Summary(0, (1,), 1.0)):
            with self.assertRaises(TypeError):
                c.merge(good, bad)

    def test_uneven_sequence(self):
        queries, keys = [[1], [-1], [0]], [[-2], [0], [1]]
        values = [[4], [-1], [3]]
        for widths in ([3], [1, 2], [2, 1], [1, 1, 1]):
            states = c.attention(queries, keys, values, widths)
            self.assertEqual([s.maximum for s in states], [1, 2, 0])
            self.assertEqual([s.numerator[0] / s.denominator for s in states],
                             [Fraction(24, 13), Fraction(3), Fraction(2)])

    def test_consistent_summaries_across_ranks(self):
        records = [r for r in c.records() if r["kind"] == "attention"]
        self.assertEqual([r["p"] for r in records], [1, 2, 3, 4, 8])
        for row in records[1:]:
            for field in ("maxima", "numerators", "denominators", "output"):
                self.assertEqual(row[field], records[0][field])

    def test_invalid_inputs(self):
        for widths in ([], [0, 1], [2]):
            with self.assertRaises(ValueError):
                c.attention([[1]], [[2]], [[3]], widths)
        with self.assertRaises(ValueError):
            c.attention([[1]], [[2, 3]], [[3]], [1])
        with self.assertRaises(TypeError):
            c.attention([[Fraction(1, 2)]], [[1]], [[3]], [1])
        with self.assertRaises(ValueError):
            c.merge(c.Summary(0, (1,), 1), c.Summary(0, (1,), 0))
        with self.assertRaises(TypeError):
            c.merge(c.Summary(0, (1,), 1), c.Summary(0, (1.0,), 1))


if __name__ == "__main__":
    unittest.main()
