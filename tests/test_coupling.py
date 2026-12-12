"""Finite transportation and proposal enumeration independent of the verifier."""

import unittest
from fractions import Fraction as F
from itertools import product
from math import prod

from speculative_certs.coupling import certificate, couple, distribution, multi_draft, tv


def _compositions(total, width):
    if width == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for rest in _compositions(total - first, width - 1):
                yield (first,) + rest


def _proposal_oracle(p, drafts):
    """Integrate every pre-sampled tuple with its unconditional probability."""
    n = len(p)
    branches = [[F(0)] * n for _ in drafts]
    fallback = [F(0)] * n
    for path in product(range(n), repeat=len(drafts)):
        weight = prod(q[i] for i, q in zip(path, drafts, strict=True))
        remaining = list(p)
        for j, i in enumerate(path):
            if weight == 0:
                break
            # Work in unconditional masses throughout, without normalizing.
            capacity = [sum(remaining) * x for x in drafts[j]]
            take = min(capacity[i], remaining[i]) / capacity[i]
            branches[j][i] += weight * take
            weight *= 1 - take
            remaining = [a - min(a, b) for a, b in zip(remaining, capacity, strict=True)]
        if weight:
            for i, amount in enumerate(remaining):
                fallback[i] += weight * amount / sum(remaining)
    return tuple(map(tuple, branches)), tuple(fallback)


class CouplingTests(unittest.TestCase):
    def test_transport_enumeration(self):
        # All 3x3 joint laws with four unit chips. Group by both marginals
        # to get a brute-force diagonal optimum for each pair of laws.
        best = {}
        for cells in _compositions(4, 9):
            p = tuple(F(sum(cells[i:i+3]), 4) for i in (0, 3, 6))
            q = tuple(F(sum(cells[j::3]), 4) for j in range(3))
            score = F(sum(cells[::4]), 4)
            best[p, q] = max(best.get((p, q), F(0)), score)
        self.assertEqual(len(best), 225)
        for (p, q), optimum in best.items():
            c = couple(p, q)
            self.assertEqual(c.alpha, optimum)
            self.assertEqual(c.dual_value, optimum)
            self.assertEqual(tv(p, q), 1 - optimum)
            self.assertEqual(c.output, p)
            self.assertEqual(tv(c.output, p), 0)
            for i in range(3):
                self.assertEqual(sum(c.joint(i, j) for j in range(3)), p[i])
                self.assertEqual(sum(c.joint(j, i) for j in range(3)), q[i])
                self.assertEqual(c.joint(i, i), q[i] * c.acceptance[i])
                for j in range(3):
                    self.assertGreaterEqual(c.joint(i, j), 0)
                    self.assertGreaterEqual(c.dual_p[i] + c.dual_q[j], int(i == j))

    def test_extreme_probabilities(self):
        for tail in (F(1, 2**1075), F(1, 10**1000 + 7), F(1, 2**16384)):
            p = (tail, 1 - tail, 0)
            q = (0, 1 - 3 * tail, 3 * tail)
            c = couple(iter(p), iter(q))
            self.assertEqual(c.output, p)
            self.assertEqual(c.alpha, 1 - 3 * tail)
            self.assertEqual(c.residual, (F(1, 3), F(2, 3), 0))
            self.assertEqual(c.joint(0, 2), tail)
            self.assertEqual(c.joint(1, 2), 2 * tail)
            self.assertEqual(c.acceptance, (0, 1, 0))
            self.assertEqual(couple(q, p).acceptance[1], (1 - 3 * tail) / (1 - tail))

    def test_support_edges(self):
        for p in ((1,), (0, 1, 0), (F(2, 3), 0, F(1, 3))):
            c = couple(p, p)
            self.assertIsNone(c.residual)
            self.assertEqual(c.alpha, 1)
            self.assertEqual(c.fallback, (0,) * len(p))
        c = couple((0, 1), (1, 0))
        self.assertEqual(c.alpha, 0)
        self.assertEqual(c.residual, (0, 1))
        self.assertEqual(c.joint(1, 0), 1)
        for i, j in ((0, -1), (-1, 0), (2, 0), (0, 2)):
            with self.assertRaises(IndexError):
                c.joint(i, j)

    def test_invalid_laws(self):
        for p in ((), (0,), (2, -1), (1, 1), (F(1, 2),)):
            with self.assertRaises(ValueError):
                distribution(p)
        for p in ((True,), ("1",), (None,), (complex(1),)):
            with self.assertRaises(TypeError):
                distribution(p)
        for fn in (tv, couple):
            with self.assertRaises(ValueError):
                fn((1,), (1, 0))
        for q in ((1, 0), (0,), (-1, 2)):
            with self.assertRaises(ValueError):
                multi_draft((1,), [(1,), q])

    def test_parallel_tuples(self):
        laws = [tuple(F(x, 2) for x in counts) for counts in _compositions(2, 3)]
        for p, q, s in product(laws, repeat=3):
            drafts = (q, s, (F(2, 7), F(2, 7), F(3, 7)))
            branches, fallback = _proposal_oracle(p, drafts)
            m = multi_draft(p, iter(drafts))
            self.assertEqual(m.by_draft, branches)
            self.assertEqual(m.fallback, fallback)
            self.assertEqual(m.accepted, tuple(map(sum, zip(*branches, strict=True))))
            self.assertEqual(m.rejection, sum(fallback))
            self.assertEqual(m.alpha, 1 - sum(fallback))
            self.assertEqual(m.output, p)

    def test_unreachable_and_empty(self):
        p = (F(1, 3), F(2, 3))
        empty = multi_draft(p, [])
        self.assertEqual(empty.by_draft, ())
        self.assertEqual(empty.alpha, 0)
        self.assertEqual(empty.residual, p)
        self.assertEqual(empty.fallback, p)
        full = multi_draft(p, [p, (0, 1)])
        self.assertEqual(full.by_draft, (p, (0, 0)))
        self.assertEqual(full.alpha, 1)
        self.assertIsNone(full.residual)
        self.assertEqual(full.fallback, (0, 0))

    def test_witnesses(self):
        data = certificate()
        self.assertEqual(data["single"]["upper_bound"], "7/12")
        self.assertEqual(data["multi"]["branch_masses"], ["7/12", "1/4", "1/24"])
        self.assertEqual(data["multi"]["rejection"], "1/8")
        bugs = data["bugs"]
        self.assertEqual(bugs["target_fallback"]["tv"], "5/36")
        raw = bugs["unnormalized"]
        self.assertEqual(raw["missing"], "35/144")
        self.assertEqual(raw["tv_with_failure"], "35/144")
        self.assertEqual(raw["tv_if_clamped_to_last"], "7/48")
        rounded = bugs["binary16_round_to_zero_reject"]
        self.assertEqual(rounded["tv"], "1/201326584")
        flushed = bugs["binary16_flush_reject"]
        self.assertEqual(flushed["division_by_zero"], [0])
        self.assertEqual(flushed["tv"], "1/65536")
        self.assertEqual(flushed["output"], ["17/65536", "47/65536", "1023/1024"])
