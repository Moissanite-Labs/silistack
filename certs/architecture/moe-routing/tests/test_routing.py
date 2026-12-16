"""Exhaustive small-instance oracles and boundary checks for exact routing."""

import unittest
from fractions import Fraction as F
from itertools import combinations, product

from moe_certs.routing import (
    auxiliary, capacity, entropy, expert_choice, frequencies, greedy, hall,
    solve, top_k, verify,
)


class AdmissionTests(unittest.TestCase):
    def test_exact_ceiling(self):
        self.assertEqual(capacity(10, 8, 2, F(6, 5)), 3)
        self.assertEqual(capacity(4, 8, 2, 1 + F(1, 2**100)), 2)
        self.assertEqual(capacity(4, 8, 2, 0), 0)

    def test_canonical_ties(self):
        scores = ((3, F(7, 2), 3), (1, 0, 1))
        self.assertEqual(top_k(scores, 2), ((1, 0), (0, 2)))
        self.assertEqual(top_k(scores, 2, (0, F(-1, 2), 0)), ((0, 1), (0, 2)))
        self.assertEqual(expert_choice(((0, 0), (0, 1)), 1), ((0,), (1,)))
        self.assertEqual(expert_choice(scores, 0), ((), (), ()))
        self.assertEqual(expert_choice(scores, 5), ((0, 1),) * 3)

    def test_slot_vs_token_loss(self):
        rows = ((0, 1), (0, 2), (2, 1))
        dispatch = greedy(rows, 3, 1)
        self.assertEqual(dispatch.accepted, ((0, 1), (2,), ()))
        self.assertEqual(dispatch.loads, (2, 2, 2))
        self.assertEqual(dispatch.starved, (2,))
        self.assertEqual(dispatch.drops, 3)
        self.assertEqual(hall(rows, 3, 2, 1).deficit, dispatch.drops)

    def test_mass_and_load(self):
        gates = ((34, 0, 33, 33), (0, 34, 33, 33)) * 2
        dispatch = greedy(top_k(gates, 1), 4, 1)
        self.assertEqual(dispatch.starved, (2, 3))
        self.assertEqual(entropy(dispatch.loads), (4, 16))
        self.assertEqual(entropy((2, 1)), (3, F(27, 4)))
        f = frequencies(dispatch.loads)
        p = frequencies(tuple(sum(column) for column in zip(*gates)))
        self.assertEqual(auxiliary(f, p), F(17, 25))
        self.assertEqual(auxiliary(f, f), 2)
        uniform = frequencies([1] * 4)
        self.assertEqual(auxiliary(uniform, uniform), 1)
        self.assertEqual(auxiliary(uniform, p), 1)

    def test_reject_bad_inputs(self):
        for fn, args in (
            (capacity, (3, 2, 1, -1)),
            (capacity, (3, 2, 1, "1")),
            (top_k, (((True, 0),), 1)),
            (top_k, (((1, 0), (2,)), 1)),
            (top_k, (((1, 0),), 1, (0,))),
            (top_k, ((), 1)),
            (greedy, (((0, 0),), 1, 1)),
            (hall, (((0, 1),), 1, 1, 1)),
            (hall, (((0,),), 1, 2, 1)),
            (frequencies, ((0, 0),)),
            (entropy, ((1, -1),)),
            (entropy, ((),)),
            (auxiliary, ((1,), (1, 0))),
            (auxiliary, ((1,), (2,))),
            (auxiliary, ((2, -1), (1, 0))),
        ):
            with self.subTest(fn=fn.__name__, args=args):
                with self.assertRaises(ValueError):
                    fn(*args)


class MatchingTests(unittest.TestCase):
    def test_rerouting_and_zero_capacity(self):
        rows = ((0, 1), (0,))
        self.assertEqual(hall(rows, 2, 1, 1).assignment, ((1,), (0,)))
        self.assertEqual(hall(rows, 2, 1, 0).deficit, 2)

    def test_unit_edge_cut(self):
        # Every U passes k|U| <= C|N(U)|. Only one edge reaches expert 3.
        rows = ((0, 1, 2),) * 3 + ((0, 3),)
        cut = hall(rows, 4, 2, 2)
        self.assertEqual(cut.subset, (0, 1, 2, 3))
        self.assertEqual(cut.degrees, (4, 3, 3, 1))
        self.assertEqual(cut.deficit, 1)

    def test_all_three_by_three_graphs(self):
        subsets = [s for n in range(4) for s in combinations(range(3), n)]
        for rows in product(subsets, repeat=3):
            degrees = {
                U: tuple(sum(e in rows[t] for t in U) for e in range(3))
                for U in subsets
            }
            for C in (1, 2):
                bounds = {U: sum(min(C, n) for n in d) for U, d in degrees.items()}
                for k in (1, 2, 3):
                    cut = hall(rows, 3, k, C)
                    self.assertEqual(cut.degrees, degrees[cut.subset])
                    self.assertEqual(cut.deficit, max(k*len(U) - bounds[U] for U in subsets))
                    self.assertEqual(cut.deficit, k*len(cut.subset) - bounds[cut.subset])
                    self.assertEqual(cut.flow, 3*k - cut.deficit)
                    self.assertEqual(sum(map(len, cut.assignment)), cut.flow)
                    for t, row in enumerate(cut.assignment):
                        self.assertTrue(set(row).issubset(rows[t]))
                        self.assertEqual(len(set(row)), len(row))
                        self.assertLessEqual(len(row), k)
                    for e in range(3):
                        self.assertLessEqual(sum(e in row for row in cut.assignment), C)


class PriceTests(unittest.TestCase):
    def test_fractional_reroute(self):
        scores = ((F(3, 2), F(4, 3)), (F(7, 2), 0))
        result = solve(scores, 1, 1)
        self.assertEqual(result.primal, F(29, 6))
        self.assertEqual(result.assignment, ((1,), (0,)))
        other = verify(scores, 1, 1, result.assignment, (F(-1, 2), 0))
        self.assertEqual(other.dual, result.primal)
        self.assertEqual(top_k(scores, 1, other.bias), result.assignment)

    def test_coordinated_ties(self):
        scores = ((4, 4), (4, 4))
        result = solve(scores, 1, 1)
        self.assertEqual(result.loads, (1, 1))
        self.assertEqual(result.bias, (0, 0))
        self.assertNotEqual(top_k(scores, 1, result.bias), result.assignment)

    def test_slack_prices(self):
        scores = ((5, 1, 0), (5, 2, 1), (5, 3, 2))
        result = solve(scores, 1, 2)
        self.assertEqual(result.primal, 13)
        self.assertEqual(result.loads, (2, 1, 0))
        self.assertEqual(result.bias[1:], (0, 0))
        with self.assertRaises(ValueError):
            verify(scores, 1, 2, result.assignment, (-2, 0, -1))

    def test_certificate_rejections(self):
        scores = ((2, 0), (0, 2))
        for assignment, bias in (
            (((0,), (0,)), (0, 0)),
            (((1,), (0,)), (0, 0)),
            (((0,), (1,)), (0, 1)),
            (((0,), (1,)), (-3, 0)),
            (((0,), ()), (0, 0)),
            (((0,),), (0, 0)),
        ):
            with self.assertRaises(ValueError):
                verify(scores, 1, 1, assignment, bias)
        with self.assertRaises(ValueError):
            solve(scores, 2, 1)

    def test_all_binary_three_by_three_scores(self):
        for k in (1, 2):
            # Enumerate all feasible edge sets independently of the flow code.
            possible = [
                tuple(3*t + e for t, row in enumerate(rows) for e in row)
                for rows in product(combinations(range(3), k), repeat=3)
                if all(sum(e in row for row in rows) <= k for e in range(3))
            ]
            for bits in product((0, 1), repeat=9):
                scores = (bits[:3], bits[3:6], bits[6:])
                best = max(sum(bits[i] for i in edges) for edges in possible)
                result = solve(scores, k, k)
                self.assertEqual(result.primal, best)
                self.assertEqual(result.dual, best)

    def test_full_dimension_grid(self):
        # At exact total capacity the column bonus is constant over feasible
        # assignments. Cyclic row maxima simultaneously attain the remainder.
        for E in (8, 16, 64, 128):
            scores = tuple(
                tuple((t + e) % E + (2*E if e == 0 else 0) for e in range(E))
                for t in range(E)
            )
            for k in (1, 2, 4, 8):
                result = solve(scores, k, k)
                self.assertEqual(result.loads, (k,) * E)
                self.assertEqual(result.primal, E * sum(range(E-k, E)) + 2*E*k)
                self.assertEqual(result.primal, result.dual)
