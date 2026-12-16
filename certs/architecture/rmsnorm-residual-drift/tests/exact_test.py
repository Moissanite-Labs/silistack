"""Independent closed forms for the rational witnesses and arithmetic edge cases."""

from fractions import Fraction as Q
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import certificates
import exact


class ArithmeticTest(unittest.TestCase):
    def test_square_roots(self):
        large = Q(2**257 - 1, 2**131)
        for x in (0, Q(2, 7), large):
            self.assertEqual(exact.root(x**2), x)
        for x in (-1, 2, Q(4, 3), large**2 + 1, 1.0, True):
            with self.assertRaises(ValueError):
                exact.root(x)

    def test_rejected_inputs(self):
        for x in ([], [1.0], [False], [1, 2]):
            with self.assertRaises(ValueError):
                exact.normalize(x)
        for eps in (-1, 0.0, True):
            with self.assertRaises(ValueError):
                exact.normalize([1], epsilon=eps)
        for op in (exact.rank, exact.transpose, exact.quantize):
            with self.assertRaises(ValueError):
                op([[1], [1, 2]])
        for op in (exact.dot, exact.add):
            with self.assertRaises(ValueError):
                op([1], [1, 2])

    def test_negative_scale_flips_sign(self):
        for centered, expected in ((False, (Q(-1, 5), Q(-7, 5))), (True, (1, -1))):
            y, _ = exact.normalize([-1, -7], centered=centered)
            self.assertEqual(y, expected)
            z, _ = exact.normalize([Q(1, 3), Q(7, 3)], centered=centered)
            self.assertEqual(z, tuple(-v for v in expected))

    def test_rank_pivot_and_near_dependence(self):
        self.assertEqual(exact.rank([[0, 0]]), 0)
        self.assertEqual(exact.rank([[0, 0, 1], [0, 2, 1], [0, 4, 2]]), 2)
        self.assertEqual(exact.rank([[1, 1], [1, 1 + Q(1, 10**100)]]), 2)

    def test_noninjective_gain(self):
        with self.assertRaises(ValueError):
            certificates.folds([1, 7], [1, 0])
        # Two zero gains can reduce the rank below d - 1.
        self.assertEqual(exact.rank([[2, 0, 0], [-1, 0, 0], [-1, 0, 0]]), 1)

    def test_quantization_ties_to_even(self):
        ties = [Q(i, 2) for i in (-5, -3, -1, 1, 3, 5)]
        decoded, step = exact.quantize([ties, [127] * len(ties)])
        self.assertEqual(step, 1)
        self.assertEqual(decoded[0], (-2, -2, 0, 0, 2, 2))
        self.assertEqual(exact.quantize([[0, 0]]), (((0, 0),), 0))


def numbers(value):
    if isinstance(value, dict):
        return {k: numbers(v) for k, v in value.items() if k not in ("id", "kind", "error")}
    if isinstance(value, list):
        return tuple(map(numbers, value))
    return Q(value) if isinstance(value, str) else value


def grid_errors(rows, peak):
    # Distance to either adjacent lattice point, independent of the tie rule.
    step = peak / 127
    return tuple(max(min(x % step, -x % step) for x in col) for col in zip(*rows, strict=True))


class WitnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for record in certificates.records():
            if record["kind"] != "cancellation":
                cls.cases.setdefault(record["kind"], []).append(numbers(record))

    def test_invariance_and_damping(self):
        for r in self.cases["invariance"]:
            x, a = r["x"], r["alpha"]
            mean = sum(x) / len(x)
            t = mean / 3
            for key, shift, scale, shrink in (
                ("rms", 0, 5 * t, Q(20, 37)), ("layer", mean, 4 * t, Q(16, 35)),
            ):
                m = r[key]
                y = tuple((v - shift) / scale for v in x)
                self.assertEqual((m["scale"], m["transformed_scale"]), (scale, a * scale))
                transformed = tuple(v * a + (r["beta"] if shift else 0) for v in x)
                self.assertEqual(exact.normalize(transformed, centered=key == "layer"), (y, a * scale))
                self.assertEqual((m["normalized"], m["shrink"]), (y, shrink))
                self.assertEqual(m["damped"], tuple(v * shrink for v in y))
                self.assertEqual(m["damped_scale"], scale / shrink)
                self.assertEqual(m["damped_energy"], len(x) * shrink**2)
                self.assertEqual(m["rescaled_power"], 1 / (1 + r["epsilon"] / (a * scale)**2))
                if a == 1:
                    self.assertEqual(m["rescaled_power"], shrink**2)
                else:
                    self.assertGreater((m["rescaled_power"] - shrink**2) * (a - 1), 0)

    def test_fold_orders_and_kernels(self):
        for r in self.cases["fold"]:
            g = r["gamma"]
            d = len(g)
            self.assertEqual(r["ranks"], (d - 1,) * 3)
            self.assertEqual(r["wdp_null"], (1,) * d)
            self.assertEqual(r["wpd_null"], tuple(1 / v for v in g))
            self.assertEqual(r["residuals"], ((0,) * d,) * 3)
            self.assertEqual(any(r["order_gap"]), len(set(g)) > 1)
            for i, row in enumerate(r["w"]):
                # Strict diagonal dominance guarantees W preserves rank.
                self.assertGreater(2 * abs(row[i]), sum(map(abs, row)))
                wd = tuple(row[j] * g[j] for j in range(d))
                before, after = sum(row) / d, sum(wd) / d
                wdp = tuple(v - after for v in wd)
                wpd = tuple((row[j] - before) * g[j] for j in range(d))
                self.assertEqual((r["wd"][i], r["wdp"][i], r["wpd"][i]), (wd, wdp, wpd))
                self.assertEqual(sum(wdp), 0)
                self.assertEqual(sum(wpd[j] / g[j] for j in range(d)), 0)
                gap = sum((wdp[j] - wpd[j]) * r["x"][j] for j in range(d))
                self.assertEqual(r["order_gap"][i], gap)

    def test_attention_signed_extrema(self):
        extrema = set()
        for r in self.cases["attention"]:
            d = len(r["q"])
            flips = sum(a * b < 0 for a, b in zip(r["q"], r["k"], strict=True))
            dot = d - 2 * flips
            self.assertEqual((r["q_rms"], r["k_rms"]), (Q(7, 3), Q(35, 3)))
            self.assertEqual((r["q_energy"], r["k_energy"], r["cap_squared"]), (d, d, d))
            self.assertEqual((r["dot"], r["gram_slack"]), (dot, 4 * flips * (d - flips)))
            self.assertEqual(r["logit_squared"], Q(dot**2, d))
            self.assertLessEqual(r["logit_squared"], d)
            if abs(dot) == d:
                extrema.add(Q(dot, d))
        self.assertEqual(extrema, {-1, 1})

    def test_rank_one_prenorm_branches(self):
        (record,) = self.cases["prenorm"]
        scales = (1, Q(5, 3), Q(25, 12), Q(85, 36), Q(457, 180))
        increments = (Q(4, 3), Q(5, 4), Q(10, 9), Q(14, 15))
        for i, row in enumerate(record["trajectory"]):
            self.assertEqual(row["input_rms"], scales[i])
            self.assertEqual(row["coefficient"], increments[i])
            self.assertEqual(record["gains"][i], scales[i] * increments[i])
            self.assertEqual(row["variance"], scales[i+1]**2)
        self.assertEqual(record["final_rms"], scales[-1])
        self.assertEqual(sum(record["stream"]), 0)
        self.assertEqual(sum(x*x for x in record["stream"]), 8 * scales[-1]**2)

    def test_depth_trajectories(self):
        for r in self.cases["residual"]:
            depth, var = r["depth"], r["amplitude"]**2
            self.assertEqual(r["multiplier"]**2, Q(1, depth))
            self.assertEqual(len(r["trajectory"]), depth)
            for i, row in enumerate(r["trajectory"], 1):
                self.assertEqual(row["pre"], 1 + i * var)
                self.assertEqual(row["scaled"], 1 + i * var / depth)
                self.assertEqual(row["branch_only"], 1 + i)
                self.assertEqual((row["post"], row["post_rms"]**2), (1, 1 + var))
        # Collinear updates of unit variance violate the additive law.
        self.assertEqual(exact.variance(exact.add([1, -1], [1, -1])), 4)

    def test_migration_in_original_units(self):
        for r in self.cases["smooth"]:
            s, x, xm = r["scales"], r["x"], r["migrated_x"]
            w, wm = r["w"], r["migrated_w"]
            for j, scale in enumerate(s):
                self.assertEqual(max(abs(row[j]) for row in xm), 1)
                self.assertEqual(wm[j], tuple(v * scale for v in w[j]))
            for a, b, out in zip(x, xm, r["output"], strict=True):
                self.assertEqual(a, tuple(v * scale for v, scale in zip(b, s, strict=True)))
                for k, y in enumerate(out):
                    self.assertEqual(y, sum(v * w[j][k] for j, v in enumerate(a)))
                    self.assertEqual(y, sum(v * wm[j][k] for j, v in enumerate(b)))
            before, after = grid_errors(x, max(s)), grid_errors(xm, Q(1))
            restored = tuple(e * scale for e, scale in zip(after, s, strict=True))
            self.assertEqual((r["before"], r["after"], r["restored"]), (before, after, restored))
            self.assertEqual((max(before), max(restored)), (max(s) / 254, Q(1, 254)))
            self.assertEqual(r["ratio"], max(before) / max(restored))

    def test_outlier_changes_projection(self):
        for r in self.cases["outlier"]:
            d = len(r["x"])
            self.assertEqual(sorted(r["gamma"]), [1] * (d - 1) + [100])
            self.assertEqual(r["steps"], (Q(100, 127), Q(1, 127)))
            self.assertEqual(r["activation_errors"], (Q(27, 127), 0))
            self.assertEqual(r["output"][0], 100 + d - 1)
            self.assertEqual(r["unfolded_int8"][0], 100 + (d - 1) * Q(100, 127))
            for row, y in zip(r["folded"], r["output"], strict=True):
                self.assertEqual(y, sum(a * b for a, b in zip(row, r["x"], strict=True)))

    def test_offset_limit(self):
        previous = 2
        for r in sorted(self.cases["offset"], key=lambda case: case["n"]):
            n, y = r["n"], r["normalized"]
            self.assertEqual(r["contrast"], Q(4 * n, n**2 + 1))
            self.assertEqual(max(y) - min(y), r["contrast"])
            self.assertEqual(max(abs(v - 1) for v in y), r["distance"])
            self.assertLess(r["distance"], previous)
            previous = r["distance"]
            z = tuple(r["offset"] + v for v in (-1, 1, -1, 1))
            self.assertEqual(exact.normalize(z, centered=True)[0], (-1, 1, -1, 1))
        self.assertLess(previous, Q(3, 10**6))

    def test_zero_denominators(self):
        for r in self.cases["singular"]:
            centered = any(r["x"])
            with self.assertRaises(ZeroDivisionError):
                exact.normalize(r["x"], centered=centered)
            y, rms = exact.normalize(r["x"], centered=centered, epsilon=r["epsilon"])
            self.assertEqual((y, rms), ((0,) * len(y), Q(1, 8)))
            self.assertEqual(r["regularized"], y)


if __name__ == "__main__":
    unittest.main()
