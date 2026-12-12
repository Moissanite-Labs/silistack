"""Exact derivatives, interpolation, partition invariance and counterexamples."""

from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ad


class Differentiation(unittest.TestCase):
    def test_dual_quotient(self):
        quotient = ad.Dual(2, 3) / ad.Dual(7, 5)
        self.assertEqual(quotient, ad.Dual(Q(2, 7), Q(11, 49)))
        self.assertIs(type(quotient.value), Q)

    def test_repeated_outputs_and_operand(self):
        graph = ad.Graph(2, (("mul", 0, 0),), (2, 0, 2))
        self.assertEqual(ad.vjp(graph, (3, 8), (2, 5, 7)), (59, 0))
        data = ad.certify(graph, (3, 8), (Q(-1, 2), 9), (2, 5, 7))
        self.assertEqual(data["jvp"], ["-3", "-1/2", "-3"])
        self.assertEqual(data["lhs"], "-59/2")
        self.assertEqual(data["rhs"], "-59/2")

    def test_derivatives_of_constant_map(self):
        graph = ad.Graph(1, (("const", Q(5, 8)),), (1,))
        data = ad.certify(graph, (9,), (17,), (11,))
        self.assertEqual(data["value"], ["5/8"])
        self.assertEqual(data["jvp"], ["0"])
        self.assertEqual(data["vjp"], ["0"])

    def test_rational_interpolation_at_auxiliary_pole(self):
        # x=-1 gives the interpolation node x+t=0 at t=1.
        graph = ad.Graph(2, (("div", 1, 0), ("add", 2, 0)), (2, 3))
        self.assertEqual(ad.jacobian(graph, (-1, 3)), ((-3, -1), (-2, -1)))
        data = ad.certify(graph, (-1, 3), (1, -2), (7, 5))
        self.assertEqual(data["vjp"], ["-31", "-12"])
        self.assertEqual(data["jvp"], ["-1", "0"])

    def test_undefined_point(self):
        graph = ad.Graph(1, (("div", 0, 0),), (1,))
        for fn, args in ((ad.jacobian, ()), (ad.jvp, ((1,),)), (ad.vjp, ((1,),))):
            with self.assertRaises(ZeroDivisionError):
                fn(graph, (0,), *args)

    def test_recurrent_shared_parameters(self):
        # At w=1, h[k]=h[0]+k*b, partial_w h[k]=sum(h[:k]).
        graph = ad.families()["recurrent"]
        self.assertEqual(ad.jacobian(graph, (3, 1, 2)), ((1, 24, 4), (1, 80, 8)))
        self.assertEqual(ad.vjp(graph, (3, 1, 2), (2, -3)), (-1, -192, -16))

    def test_invalid_graphs(self):
        for args in ((0, (), (0,)), (1, (), ()), (1, (), (1,)),
                     (1, (), (False,)), (1, (("mul", 0, -1),), (0,)),
                     (1, (("add", 0, 1),), (1,)), (1, (("add", 0),), (0,)),
                     (1, (("unknown", 0, 0),), (0,)), (1, ((),), (0,))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ad.Graph(*args)
        with self.assertRaises(TypeError):
            ad.Graph(1, [], (0,))

    def test_no_implicit_float_or_bool(self):
        graph = ad.Graph(1, (), (0,))
        for invalid in (0.3, "0.3", True):
            with self.assertRaises(TypeError):
                ad.Graph(1, (("const", invalid),), (1,))
            with self.assertRaises(TypeError):
                ad.jvp(graph, (invalid,), (1,))
            with self.assertRaises(TypeError):
                ad.vjp(graph, (1,), (invalid,))

    def test_bad_dimensions(self):
        graph = ad.Graph(1, (), (0,))
        for x, u, v in (((), (1,), (2,)), ((1,), (), (1,)), ((1,), (1,), (2, 3))):
            with self.assertRaises(ValueError):
                ad.certify(graph, x, u, v)


class Accumulation(unittest.TestCase):
    def test_permuted_partition_matches_analytic_gradient(self):
        w, b = Q(-1, 4), Q(2, 7)
        samples = [(Q(i, 3), i - 4) for i in range(11)]
        groups = ((9, 8), (5,), (3, 6, 7, 4, 1), (2, 10, 0))
        residuals = [(x, w * x + b - y) for x, y in samples]
        sums = (sum(x * r for x, r in residuals), sum(r for _, r in residuals))
        expected = sums, tuple(g / len(samples) for g in sums)
        self.assertEqual(ad.batch_gradient((w, b), samples), expected)
        self.assertEqual(ad.accumulate((w, b), samples, groups), expected)

    def test_custom_losses_and_tied_parameters(self):
        samples = ((3, 4), (2, -1), (Q(1, 3), 8), (4, 2))
        params = (Q(-2, 5),)
        for name, graph in ad.families().items():
            with self.subTest(name=name):
                loss = ad.Graph(3, graph.nodes, graph.outputs[:1])
                total = sum(ad.jacobian(loss, params + row)[0][0] for row in samples)
                reference = (total,), (total / len(samples),)
                self.assertEqual(ad.batch_gradient(params, samples, loss), reference)
                actual = ad.accumulate(params, samples, ((2, 3, 0), (1,)), loss)
                self.assertEqual(actual, reference)
        direct = ad.Graph(1, (), (0,))
        self.assertEqual(ad.batch_gradient(params, [(), (), ()], direct), ((3,), (1,)))

    def test_invalid_loss_or_sample(self):
        with self.assertRaises(ValueError):
            ad.batch_gradient((1,), [(2, 3)], ad.families()["bilinear"])
        with self.assertRaises(ValueError):
            ad.batch_gradient((), [(2, 3, 4, 5)])
        with self.assertRaises(ValueError):
            ad.batch_gradient((1, 0), [(2, 3), (4,)])

    def test_reject_malformed_partition(self):
        for groups in ((), ((0,),), ((0,), (0,)), ((0,), (1,), ()), ((0, 2),),
                       ((-1, 0),), ((True, 0),)):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                ad.accumulate((1, 0), ((1, 2), (3, 4)), groups)
        with self.assertRaises(ValueError):
            ad.batch_gradient((1, 2), ())

    def test_records_and_witnesses(self):
        rows = list(ad.records())
        self.assertEqual(Counter(row["kind"] for row in rows),
                         {"duality": 80, "batch": 64, "stale": 1, "normalization": 1})
        sizes = set()
        for row in rows:
            if row["kind"] == "duality":
                self.assertEqual(row["residual"], "0")
                self.assertEqual(row["lhs"], row["rhs"])
            elif row["kind"] == "batch":
                self.assertEqual(row["residual"], "0")
                self.assertEqual(row["sum"], ["56/3", "-49/2"])
                self.assertEqual(row["mean"], ["8/3", "-7/2"])
                sizes.add(tuple(row["sizes"]))
            elif row["kind"] == "stale":
                self.assertEqual((row["lhs"], row["rhs"], row["residual"]), ("32", "40", "-8"))
            elif row["kind"] == "normalization":
                self.assertEqual(row["correct"], ["8/3", "-7/2"])
                self.assertEqual(row["wrong"], ["1057/72", "-77/12"])
        self.assertEqual(len(sizes), 64)
        self.assertTrue(all(sum(s) == 7 and min(s) > 0 for s in sizes))


if __name__ == "__main__":
    unittest.main()
