"""Independent path enumeration and exact comparisons for tree verification."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod

from speculative_certs.tree import (
    Plan, certificate, iid_expected, markov_law, optimal_bounded, optimal_iid, tree_law,
)


def enumerate_paths(depth, policy, transition=lambda t, s, j, x: x):
    """Expand every vector of independent proposals and each acceptance coin."""
    lengths = [F(0)] * (depth + 1)

    # Cache the list of individual edges, without aggregating equal paths.
    stop = object()

    @cache
    def outcomes(t, state):
        edges = []
        p, drafts = policy(t, state)
        for tokens in product(range(len(p)), repeat=len(drafts)):
            remaining = F(prod(q[x] for q, x in zip(drafts, tokens, strict=True)))
            current = tuple(map(F, p))
            for j, x in enumerate(tokens):
                if not remaining:
                    break
                q = drafts[j]
                rate = min(F(1), current[x] / q[x])
                if rate:
                    edges.append((transition(t, state, j, x), remaining * rate))
                remaining *= 1 - rate
                if remaining:
                    raw = [max(a - b, F(0)) for a, b in zip(current, q, strict=True)]
                    current = tuple(a / sum(raw) for a in raw)
            if remaining:
                edges.append((stop, remaining))
        return edges

    def visit(t, state, mass):
        if t == depth:
            lengths[t] += mass
            return
        for child, weight in outcomes(t, state):
            if child is stop:
                lengths[t] += mass * weight
            else:
                visit(t + 1, child, mass * weight)

    visit(0, 0, F(1))
    return tuple(lengths)


A, B, H = (F(1, 4), F(3, 4)), (F(3, 4), F(1, 4)), (F(1, 2), F(1, 2))
LAYERS = (((B, B), (H, H)), ((H, A), (B, B)), ((B, A), (A, H)))


def proposed(k, t, state):
    p, q = LAYERS[t]
    return p[state], (q[state],) * k


class LengthTests(unittest.TestCase):
    def test_iid(self):
        for alpha, d in product((F(0), F(1, 2**97), F(3, 4), F(1)), (0, 1, 4, 11)):
            expected = sum(alpha**i for i in range(d + 1))
            law = tree_law(d, lambda t, s: ((alpha, 1 - alpha), ((1, 0),)))
            self.assertEqual(iid_expected(alpha, d), expected)
            self.assertIsInstance(iid_expected(alpha, d), F)
            self.assertEqual(law.expected, expected)
            self.assertEqual(sum(law.pmf), 1)
            self.assertEqual(sum(i * m for i, m in enumerate(law.pmf, 1)), expected)

    def test_markov(self):
        chain = markov_law(LAYERS)
        self.assertEqual(chain.survival, (1, F(3, 4), F(1, 2), F(19, 64)))
        self.assertEqual(chain.expected, F(163, 64))
        self.assertEqual(chain.pmf, enumerate_paths(3, lambda t, s: proposed(1, t, s)))
        self.assertEqual(markov_law(()).pmf, (1,))
        self.assertEqual(markov_law(LAYERS[1:], start=1).survival[1], F(1, 2))

    def test_branch_specific_states(self):
        def policy(t, state):
            if not t:
                return A, (B, H)
            # Both branches can produce token 1. Only the first continues.
            return H, {(0, 0): ((1, 0),), (0, 1): (H,), (1, 1): ()}[state]

        def advance(t, s, j, x):
            return j, x

        law = tree_law(2, policy, transition=advance)
        self.assertEqual(law.survival, (1, F(3, 4), F(3, 8)))
        self.assertEqual(law.pmf, enumerate_paths(2, policy, advance))

    def test_invalid_parameters(self):
        for a, d in ((-1, 0), (F(4, 3), 1), (1, -1), (0, True)):
            with self.assertRaises(ValueError):
                iid_expected(a, d)
        with self.assertRaises(TypeError):
            iid_expected("1/3", 2)
        for start in (-1, 2):
            with self.assertRaises(ValueError):
                markov_law(LAYERS, start=start)
        for layers in (((),), (((A, B), (A,)),), (((A, B),),), (((A, B), (A, (0, 0))),)):
            with self.assertRaises(ValueError):
                markov_law(layers)


class CostTests(unittest.TestCase):
    def test_all_bounded_candidates(self):
        cost = F(1, 64)
        scores = {(0, 0): F(1)}
        for k, d in product(range(1, 5), range(1, 4)):
            def policy(t, s):
                return proposed(k, t, s)

            pmf = enumerate_paths(d, policy)
            self.assertEqual(pmf, tree_law(d, policy).pmf)
            expected = sum(length * mass for length, mass in enumerate(pmf, 1))
            nodes = sum(k**i for i in range(1, d + 1))
            scores[k, d] = expected / (1 + cost * nodes)
        winner = optimal_bounded(cost, 4, 3, proposed)
        self.assertEqual(winner, Plan(2, 3, 14, F(3099, 1024), F(1033, 416)))
        self.assertEqual(max(scores, key=scores.get), (winner.k, winner.depth))
        self.assertEqual(max(scores.values()), winner.score)

    def test_global_certificate(self):
        # Here all rejections concentrate the next target on token 1.
        cost = F(1, 64)
        result = optimal_iid(A, B, cost)
        self.assertEqual(result.best, Plan(3, 2, 12, F(2289, 1024), F(2289, 1216)))
        self.assertEqual(result.ceiling, Plan(6, 1, 6, F(2), F(64, 35)))
        self.assertLess(result.ceiling.score, result.best.score)
        self.assertEqual([p.k for p in result.by_width], list(range(1, result.ceiling.k)))
        self.assertEqual(max(result.by_width, key=lambda p: p.score), result.best)
        for plan in (*result.by_width, result.ceiling):
            k = plan.k
            alpha = 1 if plan == result.ceiling else 1 - F(1, 2) * F(3, 4)**(k - 1)
            d = plan.depth
            self.assertEqual(plan.nodes, sum(k**j for j in range(1, d + 1)))
            self.assertEqual(plan.expected, iid_expected(alpha, d))
            self.assertEqual(plan.score, plan.expected / (1 + cost * plan.nodes))
            self.assertGreater(alpha**d, cost * k**d * plan.score)
            self.assertLessEqual(alpha**(d+1), cost * k**(d+1) * plan.score)
        self.assertEqual(certificate()["iid_global"]["best"]["score"], "2289/1216")

    def test_ties_limits_and_failures(self):
        self.assertEqual(optimal_iid(A, B, F(1, 5)).best.depth, 1)
        for cost in (1, 2):
            self.assertEqual(optimal_iid(A, A, cost).best.k, 0)
        self.assertEqual(optimal_iid((1, 0), (0, 1), F(1, 8)).best.k, 0)
        self.assertEqual(optimal_bounded(0, 1, 3, proposed).depth, 3)
        self.assertEqual(optimal_bounded(0, 0, 3, proposed).depth, 0)
        self.assertEqual(optimal_bounded(0, 4, 0, proposed).k, 0)
        with self.assertRaisesRegex(ValueError, "no finite maximizer"):
            optimal_iid(A, A, F(1, 2))
        with self.assertRaises(ValueError):
            optimal_iid(A, B, 0)
        with self.assertRaises(ValueError):
            optimal_bounded(-1, 2, 3, proposed)
        with self.assertRaises(ValueError):
            optimal_bounded(1, 2, 3, lambda k, t, s: (A, (B,)))
