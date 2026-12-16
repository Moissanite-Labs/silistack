"""Independent examples and counterexamples for the diagonal certificates."""

from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gauge


class GaugeTests(unittest.TestCase):
    def test_relations(self):
        rows = list(gauge.records())
        for row in rows:
            gauge.verify(row)
        self.assertEqual([r["pareto"] for r in rows], [
            "scaled", "scaled", "uniform", "equal", "tradeoff", "uniform"])
        # One direction worsens even though total loss decreases.
        mixed = rows[4]
        self.assertLess(Q(mixed["scaled"]["sse"]), Q(mixed["uniform"]["sse"]))
        self.assertEqual(mixed["uniform"]["loss"][0][2], "0")
        self.assertEqual(mixed["scaled"]["loss"][0][2], "4/25")

    def test_heavy_tail(self):
        r = next(gauge.records())
        self.assertEqual(r["scale"], ["5/2", "1"])
        self.assertEqual(r["uniform"]["expectation"], "39599/3200")
        self.assertEqual(r["scaled"]["expectation"], "7/128")
        for a, b in zip(r["uniform"]["loss"], r["scaled"]["loss"]):
            self.assertTrue(all(Q(x) > Q(y) == Q(1, 64) for x, y in zip(a, b)))
        # The unenumerated tail is a shifted copy of the initial distribution.
        for grid in (r["uniform"], r["scaled"]):
            expectation = Q(grid["expectation"])
            mean = Q(grid["sse"]) / 8
            self.assertEqual(expectation, Q(7, 8)*mean + Q(1, 8)*4*expectation)

    def test_coupling_bound(self):
        r = list(gauge.records())[1]
        self.assertEqual(r["bound"], {"cross": "384", "cosine2": "9/10",
                                      "schur": "256/5", "distance2": "1/2",
                                      "sse_floor": "128/5"})
        self.assertEqual(r["scaled"]["sse"], "128/5")
        self.assertEqual(r["scale"], ["4/3", "1"])
        # For these two directions the orthogonal residual energy is
        # det(X)**2 / ||x[1]||**2, including the off-diagonal correction.
        self.assertEqual(Q(r["bound"]["schur"]), Q((16*8 - 16*16)**2, 16**2 + 8**2))
        r["bound"]["schur"] = "512"
        with self.assertRaises(ValueError):
            gauge.verify(r)

    def test_degenerate_activations(self):
        w = [[1, 1], [2, 1]]
        for x, expected in (([[1, 1], [1, 1]], "0"), ([[1, 1], [0, 0]], "1"),
                            ([[0], [0]], "0")):
            r = gauge.certify(w, x)
            gauge.verify(r)
            self.assertEqual(r["scale"], ["1", "1"])
            self.assertEqual(r["bound"]["sse_floor"], expected)

    def test_signed_ties_and_saturation(self):
        row = [Q(i, 2) for i in range(-7, 8, 2)]
        r = gauge.certify([row], [[1] for _ in row], limit=3)
        gauge.verify(r)
        self.assertEqual(r["uniform"]["code"], [[-3, -2, -2, 0, 0, 2, 2, 3]])
        self.assertEqual(r["uniform"]["clip"][0][0], "1/2")
        self.assertEqual(r["uniform"]["rounding"][0][0], "0")

    def test_tie_forgery_preserving_loss(self):
        r = gauge.certify([[Q(1, 2)]], [[2]])
        r["scaled"]["code"] = [[1]]
        r["scaled"]["rounding"] = [["1/2"]]
        with self.assertRaisesRegex(ValueError, "nearest-even"):
            gauge.verify(r)

    def test_forged_clipping_split(self):
        r = gauge.certify([[Q(5, 4)]], [[1]])
        r["scaled"]["clip"] = [["-1/2"]]
        r["scaled"]["rounding"] = [["1/4"]]
        with self.assertRaisesRegex(ValueError, "clipping"):
            gauge.verify(r)

    def test_exact_grid_search(self):
        for step, limit, scale in product((Q(3, 7), 2), (1, 5), (Q(1, 5), 1, 4)):
            row = [Q(i, 4) for i in range(-12, 13)]
            r = gauge.certify([row], [[-1, 2] for _ in row], step, limit, [scale]*len(row))
            gauge.verify(r)
            for a, code in zip(row, r["scaled"]["code"][0]):
                best = min(range(-limit, limit + 1),
                           key=lambda z: (abs(a*scale - z*step), z % 2))
                self.assertEqual(code, best)

    def test_domain(self):
        for options in ({"scale": [-2]}, {"scale": [0]}, {"limit": True},
                        {"limit": 0}, {"step": 0}, {"step": 0.5}, {"scale": []}):
            with self.assertRaises(ValueError):
                gauge.certify([[1]], [[1]], **options)
        for key, value in (("x", [["1", "2"], ["3"]]), ("step", "1/0"), ("step", "2/2"),
                           ("limit", True), ("scale", ["1", "0"]), ("w", [[1, 1]]),
                           ("policy", "fixed"), ("scale", ("5/2", "1")), ("extra", [])):
            with self.assertRaises(ValueError):
                gauge.verify(dict(next(gauge.records()), **{key: value}))


if __name__ == "__main__":
    unittest.main()
