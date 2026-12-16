"""Hand calculations and independent checks of the exact identities."""

import sys
import unittest
from fractions import Fraction as Q
from itertools import combinations, permutations
from math import prod
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.certificates import certify, verify
from src.exact import (add, bareiss, diag, inner, matrix, mul, norm2, rank_witness,
                       rref, scale, sqrt_q, sub)
from verify import DATA, FORGERIES, check_forgery, read_records


def determinant(a):
    """Leibniz expansion for tiny independent test cases."""
    total = Q(0)
    for p in permutations(range(len(a))):
        inversions = sum(i > j for i, j in combinations(p, 2))
        total += (-1) ** inversions * prod(a[i][j] for i, j in enumerate(p))
    return total


class LinearAlgebra(unittest.TestCase):
    def test_bareiss_pivoting(self):
        for a in ([], [[4]], [[0, Q(1, 2)], [Q(7, 3), 2]], [[1, 2], [2, 4]],
                  [[0, 0, 0], [0, 1, 2], [0, 0, 1]],
                  [[1, 2, 2], [2, 4, 6], [Q(1, 2), 3, Q(2, 3)]],
                  [[0, 0, 3, 2], [2, 0, 1, 5], [1, 1, 0, 4], [0, -2, 1, 1]]):
            self.assertEqual(bareiss(a), determinant(a))
        with self.assertRaises(ValueError):
            bareiss([[1, 2]])

    def test_rank_via_all_minors(self):
        # Largest nonzero minor from enumeration, independent of RREF pivots.
        for a in ([[0, 1, 2], [0, 2, 4]], [[0, 0], [0, 0]],
                  [[0, 0], [2, 1], [1, 3]], [[0, 1, 3], [0, 2, 7], [0, 3, 4]],
                  [[Q(1, 3), 2, 3], [4, 5, 6], [7, Q(8, 9), 9]]):
            m, n = len(a), len(a[0])
            rank = max(k for k in range(min(m, n) + 1)
                       for rows in combinations(range(m), k)
                       for cols in combinations(range(n), k)
                       if determinant([[a[i][j] for j in cols] for i in rows]))
            witness = rank_witness(a)
            self.assertEqual(witness["rank"], rank)
            self.assertNotEqual(witness["minor"], 0)
            self.assertEqual(rref(witness["rref"])[0], witness["rref"])

    def test_exact_lengths(self):
        self.assertEqual(sqrt_q(Q(25, 49)), Q(5, 7))
        self.assertEqual(sqrt_q(0), 0)
        for bad in (Q(2), Q(-9), Q(1, 7)):
            with self.assertRaises(ValueError):
                sqrt_q(bad)

    def test_invalid_shapes(self):
        for bad in ([], [[]], [[1], []], [[1, 1], [1]], [[0] * 257], [1, 2]):
            with self.assertRaises(ValueError):
                matrix(bad)
        for operation in (add, mul, inner):
            with self.assertRaises(ValueError):
                operation([[1]], [[2], [3]])

    def test_large_derived_product(self):
        record = certify("lora", w=[[0]], a=[[2**600]], b=[[2**600]], x=[-1])
        self.assertEqual(record["claims"]["fused"], [[-(2**1200)]])
        verify(record)


class Certificates(unittest.TestCase):
    def test_associativity(self):
        record = certify("lora", w=[[1, 2], [3, 4]], a=[[1, 2]], b=[[3], [-1]], x=[1, 2])
        verify(record)
        c = record["claims"]
        self.assertEqual(c["delta"], [[3, 6], [-1, -2]])
        self.assertEqual(c["frobenius2"], 50)
        self.assertEqual(c["rank"]["rank"], 1)
        self.assertEqual(c["rank"]["minor"], 3)
        self.assertEqual(c["merged"], [[20], [6]])
        self.assertEqual(c["fused"], c["merged"])
        self.assertEqual(c["residual"], [[0], [0]])

    def test_strict_crossover(self):
        for k, expected in ((1, 1), (2, 0), (3, 0)):
            c = certify("lora", w=[[0] * 4] * 4, a=[[1] * 4] * k, b=[[1] * k] * 4,
                        x=[1, 2, 3, 4])["claims"]
            self.assertEqual(c["cheaper"], expected)
            self.assertEqual(c["largest_cheaper_rank"], 1)
            self.assertEqual(c["saved_parameters"], 16 - 8 * k)

    def test_orthogonal_subspaces_do_not_fix_averaging(self):
        kwargs = dict(b1=[[1], [0]], a1=[[1, 0]], b2=[[0], [1]], a2=[[0, 1]])
        c = certify("merge", case="orthogonal", **kwargs)["claims"]
        self.assertEqual(c["left_gram"], [[0]])
        self.assertEqual(c["right_gram"], [[0]])
        self.assertEqual(c["overlap"], 0)
        self.assertEqual(c["naive"], [["1/4", "1/4"], ["1/4", "1/4"]])
        self.assertEqual(c["target"], [["1/2", 0], [0, "1/2"]])
        self.assertEqual(c["defect2"], "1/4")
        self.assertEqual(c["block_residual"], [[0, 0], [0, 0]])
        for bad in (dict(a2=[[1, 1]]), dict(b2=[[1], [1]])):
            with self.assertRaisesRegex(ValueError, "non-orthogonal"):
                certify("merge", case="orthogonal", **(kwargs | bad))

    def test_averaging_degenerate_cases(self):
        kwargs = dict(b1=[[2]], a1=[[1]], b2=[[3]], a2=[[1]])
        with self.assertRaisesRegex(ValueError, "no averaging obstruction"):
            certify("merge", case="obstruction", **kwargs)
        c = certify("merge", case="shared", **kwargs)["claims"]
        self.assertEqual(c["target"], [["5/2"]])
        self.assertEqual(c["defect2"], 0)

    def test_variance(self):
        rows = certify("scaling", alpha=Q(3, 2))["claims"]["rows"]
        self.assertEqual([r["r"] for r in rows], [1, 4, 16, 64, 256])
        self.assertEqual([r["stable_variance"] for r in rows], ["9/4"] * 5)
        self.assertEqual([r["standard_variance"] for r in rows],
                         ["9/4", "9/16", "9/64", "9/256", "9/1024"])
        for bad in (-1, 0):
            with self.assertRaises(ValueError):
                certify("scaling", alpha=bad)

    def test_pissa_optimum(self):
        kwargs = dict(u=diag([1, 1]), v=diag([1, 1]), sigma=[4, 3], w=diag([4, 3]),
                      k=1, x=[1, -1])
        c = certify("pissa", **kwargs)["claims"]
        self.assertEqual((c["total2"], c["retained2"], c["residual2"]), (25, 16, 9))
        self.assertEqual(c["error_lower_bound"], 9)
        self.assertEqual(c["forward_residual"], [[0], [0]])
        # Project onto a different one-dimensional column space.
        proj = scale(Q(1, 25), [[9, 12], [12, 16]])
        rival = mul(proj, kwargs["w"])
        self.assertGreater(norm2(sub(kwargs["w"], rival)), c["error_lower_bound"])
        for bad in (dict(v=[[1, 1], [0, 1]]), dict(u=diag([1, 2])), dict(k=0),
                    dict(k=True), dict(k=3), dict(w=diag([4, 4])),
                    dict(sigma=[3, 4], w=diag([3, 4])),
                    dict(sigma=[4, -3], w=diag([4, -3]))):
            with self.assertRaises(ValueError):
                certify("pissa", **(kwargs | bad))

    def test_nonorthogonal_split_can_reconstruct(self):
        w, update = diag([4, 3]), diag([2, 0])
        res = sub(w, update)
        self.assertEqual(add(res, update), w)
        self.assertEqual(inner(res, update), 4)
        self.assertEqual(norm2(w) - norm2(res) - norm2(update), 8)

    def test_dora_direction(self):
        kwargs = dict(w=[[2], [2]], b=[[1], [2]], a=[[1]], m=[Q(1, 2)])
        record = certify("dora", **kwargs)
        c = record["claims"]
        self.assertEqual(c["weight"], [["3/10"], ["2/5"]])
        self.assertEqual(c["magnitude2"], ["1/4"])
        self.assertEqual(c["cosine"], [1])
        c["direction"] = [["-3/5"], ["-4/5"]]
        with self.assertRaisesRegex(ValueError, "incorrect direction"):
            verify(record)
        for bad in (dict(w=[[-1], [-2]]), dict(w=[[0], [-1]]),
                    dict(m=[0]), dict(m=[-1]), dict(m=[1, 1])):
            with self.assertRaises(ValueError):
                certify("dora", **(kwargs | bad))

    def test_corpus(self):
        records = list(read_records(DATA))
        self.assertEqual(len(records), 33)
        for record in records:
            verify(record)
        forged = list(read_records(FORGERIES))
        self.assertEqual(len(forged), 4)
        for item in forged:
            check_forgery(item)


if __name__ == "__main__":
    unittest.main()
