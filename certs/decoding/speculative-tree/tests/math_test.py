"""Differential checks with enumerated joint events and feasible prefix sets."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import probability as prob
import records
import rounding
import yield_dp


def choices(n):
    for row in product(range(n + 1), repeat=3):
        if sum(row) == n:
            yield tuple(F(x, n) for x in row)


def feasible(parents, masses, costs):
    """Enumerate subsets directly. Compute path products without a DP."""
    n = len(parents)
    for bits in range(1, 1 << n, 2):
        keep = tuple(i for i in range(n) if (bits >> i) & 1)
        if any(parents[i] not in keep for i in keep if i):
            continue
        gain = F(0)
        for node in keep:
            chance = F(1)
            while node:
                chance *= masses[node]
                node = parents[node]
            gain += chance
        yield -gain, sum(costs[i] for i in keep), bits, keep


class ProbabilityTests(unittest.TestCase):
    def test_couplings(self):
        # 10 x 21 pairs with unequal denominators, including zero support.
        for p, q in product(choices(3), choices(5)):
            c = prob.couple(p, q)
            accepted = tuple(min(a, b) for a, b in zip(p, q))
            total = sum(accepted)
            self.assertEqual((c.joint, c.beta, c.tv), (accepted, total, 1 - total))
            for i in range(3):
                self.assertEqual(c.accept[i], accepted[i] / q[i] if q[i] else 0)
            # Explicitly distribute every rejected proposal over replacements.
            out = list(accepted)
            for b, a in zip(q, accepted):
                for j, r in enumerate(c.residual):
                    out[j] += (b - a) * r
            self.assertEqual(tuple(out), p)
            self.assertEqual(c.marginal, p)

    def test_identical_and_disjoint(self):
        p = (0, F(1, 17), F(16, 17))
        self.assertEqual(prob.couple(p, p).residual, (0, 0, 0))
        self.assertEqual(prob.couple(p, (1, 0, 0)).residual, p)

    def test_huge_denominators(self):
        a = F(1, 2**521 - 1)
        b = F(1, 2**607 - 1)
        c = prob.couple([a, 1 - a], [b, 1 - b])
        self.assertEqual(c.tv, a - b)
        self.assertEqual(c.marginal[0], a)

    def test_chain(self):
        for alpha in (0, F(1, 2), F(3, 7), F(1000, 1001), 1):
            ev = F(1)
            for k in range(41):
                self.assertEqual(prob.chain(alpha, k), ev)
                parents = list(range(-1, k))
                result = yield_dp.allocate(parents, [1] + [alpha] * k, k)
                self.assertEqual((result.expected, result.optimum), (ev, ev))
                ev += alpha ** (k + 1)

    def test_invalid_probability(self):
        for bad in ([], [2, -1], [0], [1.0], [True], [F(1, 3), F(1, 3)]):
            with self.assertRaises(ValueError):
                prob.couple(bad, bad)
        with self.assertRaises(ValueError):
            prob.couple([1], [0, 1])
        for args in ((1, True), (1, -1), (1, 1.0), (False, 0), (-1, 0), (2, 0)):
            with self.assertRaises(ValueError):
                prob.chain(*args)


class AllocationTests(unittest.TestCase):
    def test_all_prefixes(self):
        for n in range(1, 7):
            for ps in product(*(range(i) for i in range(1, n))):
                parents = [-1, *ps]
                masses = [1] + [F((i + p) % 4, 3 * ps.count(p))
                                for i, p in enumerate(ps, 1)]
                for costs in ([0] + [1] * (n - 1), [0] + [1 + i % 3 for i in range(1, n)]):
                    options = list(feasible(parents, masses, costs))
                    for budget in range(sum(costs) + 2):
                        a = yield_dp.allocate(parents, masses, budget, costs)
                        ref = min(x for x in options if x[1] <= budget)
                        self.assertEqual((a.optimum, a.spent, a.selected), (-ref[0], ref[1], ref[3]))
                        self.assertEqual(a.expected, -min(options)[0])
                        self.assertLessEqual(a.optimum, a.upper)
                        if max(costs) <= 1:
                            self.assertEqual(a.optimum, a.upper)

    def test_unexpanded_outcomes(self):
        parents, tokens = [-1, 0, 0, 1], [0, 1, 0, 0]
        p, q = [F(1, 3)] * 3, [F(1, 6), F(1, 2), F(1, 3)]
        masses = prob.branch_masses(parents, tokens, [(p, q), ([1], [1]), None, None])
        self.assertEqual(masses, (1, F(1, 3), F(1, 6), 1))
        a = yield_dp.allocate(parents, masses, 2)
        self.assertEqual((a.expected, a.optimum, a.selected), (F(11, 6), F(5, 3), (0, 1, 3)))

    def test_budget_gap(self):
        a = yield_dp.allocate([-1, 0, 0, 1], [1, F(3, 5), F(2, 5), 1], 2, [0, 3, 2, 1])
        self.assertEqual((a.optimum, a.selected), (F(7, 5), (0, 2)))
        self.assertEqual(a.upper, F(9, 5))

    def test_invalid_topologies(self):
        for args in (([], [], 0), ([-1], [0], 1), ([-1], [1], -1), ([-1], [1], True),
                     ([-1, 1], [1, 1], 1), ([-1, 0], [1, -1], 1), ([0], [1], 1),
                     ([-1, 0], [1, 0.5], 1), ([-1, 0, 0], [1, 1, 1], 1),
                     ([-1, 0], [1, 1], 1, [0, 0]), ([-1, 0], [1, 1], 1, [0, True])):
            with self.assertRaises(ValueError):
                yield_dp.allocate(*args)
        law = ([1], [1])
        for args in (([-1, 0, 0], [1, 0, 0], [law, None, None]),
                     ([-1, 0], [0, 1], [law, None]), ([-1], [0], [law]),
                     ([-1, 0], [0, 0], [None, None]), ([-1], [-1], [None])):
            with self.assertRaises(ValueError):
                prob.branch_masses(*args)


class WitnessTests(unittest.TestCase):
    def test_binary32(self):
        for j in range(1001):
            x = F(j, 500)
            y = struct.unpack("!f", struct.pack("!f", float(x)))[0]
            self.assertEqual(rounding.rounded(x, 24), F.from_float(y))

    def test_ties_and_subnormals(self):
        for p in (8, 24):
            half = F(1, 2**p)
            self.assertEqual(rounding.rounded(1 + half, p), 1)
            self.assertEqual(rounding.rounded(1 + 3 * half, p), 1 + 4 * half)
            tiny = half / 2**126
            self.assertEqual(rounding.rounded(tiny, p), 0)
            self.assertEqual(rounding.rounded(3 * tiny, p), 4 * tiny)

    def test_witness_values(self):
        self.assertEqual(rounding.drift(24)["complement"], "-1/8388608")
        self.assertEqual(rounding.drift(8)["complement"], "-1/128")
        self.assertEqual(records._obstruction("greedy"), {
            "soft": ["7/10", "89/100"], "greedy": ["3/5", "2/5"],
            "yield": ["49/25", "203/125"], "switched": ["26821/10000", "203/125"]})
        self.assertEqual(records._obstruction("unnormalized")["wrong"], ["1/2", "1/4"])


if __name__ == "__main__":
    unittest.main()
