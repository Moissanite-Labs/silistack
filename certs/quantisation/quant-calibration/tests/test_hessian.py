"""Regression tests for exact ordered calibration and binary64 failures."""

from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hessian


class HessianTests(unittest.TestCase):
    def test_certificate_corpus(self):
        for row in hessian.records():
            hessian.verify(row)

    def test_order_and_partition(self):
        x = [[2, 1, 0], [3, 5, -1], [0, -1, 1], [-4, 2, 0]]
        w = [Q(-7, 3), Q(1, 2), Q(11, 5)]
        outputs = set()
        for order in permutations(range(3)):
            answers = set()
            for blocks in ([1, 1, 1], [2, 1], [1, 2], [3]):
                r = hessian.certify(x, Q(3, 4), w, list(order), Q(2, 3), blocks)
                hessian.verify(r)
                y = tuple(map(Q, r["quantized"]))
                answers.add(y)
                # Evaluate the damped loss in sample space without using H.
                diff = [u - v for u, v in zip(y, w)]
                sse = sum(sum(a*b for a, b in zip(sample, diff))**2 for sample in x)
                self.assertEqual(Q(r["loss"]), sse + Q(3, 4) * sum(d*d for d in diff))
            self.assertEqual(len(answers), 1)
            outputs.update(answers)
        self.assertGreater(len(outputs), 1)

    def test_closed_form_update(self):
        r = hessian.certify([[1, 1], [0, 1]], 0, [Q(1, 3), Q(2, 5)],
                            [0, 1], 1, [2])
        hessian.verify(r)
        self.assertEqual(r["inverse"], [["2", "-1"], ["-1", "1"]])
        self.assertEqual(r["steps"][0]["delta"], ["-1/3", "1/6"])
        self.assertEqual(r["steps"][1]["dual"], ["1/2"])
        self.assertEqual(r["steps"][1]["before"], "17/30")
        self.assertEqual(r["quantized"], ["0", "1"])

    def test_exact_halfway_rule(self):
        for twice, index in [(-5, -2), (-3, -2), (-1, 0), (1, 0), (3, 2), (5, 2)]:
            r = hessian.certify([[2]], 0, [Q(twice, 6)], [0], Q(1, 3), [1])
            hessian.verify(r)
            self.assertEqual(Q(r["quantized"][0]), Q(index, 3))

    def test_rank_deficiency_and_damping(self):
        x = [[1, 2], [-1, -2]]
        args = ([1, 2], [1, 0], 1, [1, 1])
        hessian.verify(hessian.null_certificate(x, [2, -1]))
        for bad in ([0, 0], [1, -1]):
            with self.assertRaises(ValueError):
                hessian.null_certificate(x, bad)
        with self.assertRaises(ValueError):
            hessian.certify(x, 0, *args)
        hessian.verify(hessian.certify(x, Q(1, 2**110), *args))

    def test_binary64_breakdowns(self):
        _, _, damped, drift, indefinite, _ = hessian.records()
        m = 2**27
        self.assertGreater(Q(damped["pivots"][1]), 0)
        self.assertEqual(damped["binary64"]["residual"], "0")
        self.assertEqual(drift["binary64"]["pivots"][1], "4")
        self.assertEqual(drift["binary64"]["quantized"], ["0", "2"])
        self.assertEqual(drift["quantized"], ["0", "1"])
        self.assertEqual(Q(drift["steps"][1]["before"]), Q(3, 2) - Q(5, 4*(m*m+5)))

        def det(h):
            return Q(h[0][0]) * Q(h[1][1]) - Q(h[1][0]) * Q(h[0][1])

        self.assertEqual(det(indefinite["h"]), 1)
        self.assertEqual(det(indefinite["binary64"]["rounded_h"]), -m*m)
        indefinite["binary64"]["negative_direction"] = ["1", "0"]
        with self.assertRaises(ValueError):
            hessian.verify(indefinite)

    def test_bad_arguments(self):
        for x, damping, w, order, grid, blocks in (
            ([], 0, [1], [0], 1, [1]),
            ([1], 0, [1], [0], 1, [1]),
            ([[10**600]], 0, [0], [0], 1, [1]),
            ([[1], [1, 2]], 0, [1], [0], 1, [1]),
            ([[1]], -1, [1], [0], 1, [1]),
            ([[1]], 0, [1.0], [0], 1, [1]),
            ([[1]], 0, [1], [0], 0, [1]),
            ([[1]], 0, [1], [False], 1, [1]),
            ([[1]], 0, [1], [0], 1, [True]),
            ([[1]], 0, [1], [0], 1, [2]),
            ([[1, 2]], 1, [1, 2], [1, 1], 1, [2]),
        ):
            with self.assertRaises(ValueError):
                hessian.certify(x, damping, w, order, grid, blocks)

    def test_untrusted_records(self):
        row = next(hessian.records())
        for bad in ("1e1000000000", "0.125", "1" * 1025, "2/16", "1/0", False, [], {}):
            with self.assertRaises(ValueError):
                hessian.verify(dict(row, damping=bad))
        row["steps"][0]["delta"][-1] = "0"
        with self.assertRaises(ValueError):
            hessian.verify(row)


if __name__ == "__main__":
    unittest.main()
