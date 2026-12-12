"""Boundary cases and separately calculated answers for the failure witnesses."""

import math
import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from obstructions import causal_mean, round_binary, tiled_bf16, witnesses
from online import Mask, backward, forward, normalize


class RoundingTests(unittest.TestCase):
    def test_midpoints_and_carry(self):
        for precision in (8, 24):
            step = Q(1, 2 ** (precision - 1))
            self.assertEqual(round_binary(1 + step / 2, precision), 1)
            self.assertEqual(round_binary(1 + 3 * step / 2, precision), 1 + 2 * step)
            self.assertEqual(round_binary(-2 + step / 2, precision), -2)

    def test_subnormal_boundary(self):
        for precision, exponent in ((8, -133), (24, -149)):
            step = Q(2) ** exponent
            self.assertEqual(round_binary(step / 2, precision), 0)
            self.assertEqual(round_binary(-step, precision), -step)
            self.assertEqual(round_binary(step * 3 / 2, precision), 2 * step)
            normal_min = Q(2) ** -126
            self.assertEqual(round_binary(normal_min - step / 2, precision), normal_min)

    def test_overflow_boundary(self):
        for precision in (8, 24):
            step = 1 << (128 - precision)
            maximum = (1 << 128) - step
            midpoint = maximum + step // 2
            self.assertEqual(round_binary(midpoint - 1, precision), maximum)
            self.assertEqual(round_binary(midpoint, precision), math.inf)
            self.assertEqual(round_binary(-midpoint, precision), -math.inf)

    def test_invalid_inputs(self):
        for x, p in ((0.5, 8), (True, 8), (3, 24.0), (1, 16)):
            with self.assertRaises(ValueError):
                round_binary(x, p)


class ObstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = witnesses()

    def test_exp_overflows(self):
        row = self.rows["overflow"]
        self.assertGreater(Q(5, 2) ** min(row["logits"]), 2**128)
        self.assertEqual(row["shifted_output"], "2")
        for name in ("bf16", "binary32"):
            self.assertEqual(row[name], "NaN")

    def test_tail_lost_even_after_shifting(self):
        row = self.rows["underflow"]
        self.assertEqual(Q(row["exact_output"]), Q(1, 2**151 + 1))
        for name in ("bf16", "binary32"):
            self.assertEqual(row[name], "0")

    def test_causal_boundary(self):
        row = self.rows["empty_causal"]
        self.assertEqual(row["unguarded"], "NaN")
        with self.assertRaisesRegex(ValueError, "no visible key"):
            causal_mean(0, [1, 2], [3, 7])
        self.assertEqual(causal_mean(1, [1, 2], [3, 7]), 3)
        self.assertEqual(causal_mean(2, [1, 2], [3, 7]), 5)

    def test_tile_boundary(self):
        row = self.rows["tile_drift"]
        self.assertEqual(row["exact_output"], "559/24576")
        self.assertEqual(row["bf16_outputs"], {"4": "185/8192", "16": "181/8192"})
        self.assertEqual(row["relative_errors"], {"4": "4/559", "16": "16/559"})
        self.assertEqual(row["relative_threshold"], "1/100")

    def test_exact_control(self):
        for width in (1, 2, 3, 5):
            self.assertEqual(tiled_bf16([1, 0, 0], [4, 2, -2], width), 2)
            self.assertEqual(tiled_bf16([0, -2**40], [2, 4], width), 2)
        for scores, values, width in (([], [], 4), ([0], [], 4), ([0], [1], 0),
                                      ([257], [1], 2)):
            with self.assertRaises(ValueError):
                tiled_bf16(scores, values, width)

    def test_exact_replay(self):
        for name in ("underflow", "tile_drift"):
            row = self.rows[name]
            values = tuple((Q(x),) for x in row["values"])
            for width in (4, 16):
                state = forward(row["base2_logits"], values, Mask(), (width,), "linear")
                self.assertEqual(normalize(state), (Q(row["exact_output"]),))
        row = self.rows["backward"]
        scores, values = row["base2_logits"], row["values"]
        state = forward(scores, values, Mask(), (1,), "split")
        g = backward(scores, values, Mask(), state, row["dO"])
        self.assertEqual(g.D, Q(row["D"]))
        self.assertEqual(g.ds, tuple(map(Q, row["dS"])))
        self.assertNotEqual(g.ds, tuple(map(Q, row["forged_dS"])))

    def test_forged_gradient(self):
        row = self.rows["backward"]
        self.assertEqual(row["D"], "26/7")
        self.assertEqual(row["dS"], ["2/49", "-94/49", "92/49"])
        self.assertEqual(sum(map(Q, row["dS"])), 0)
        self.assertEqual(sum(map(Q, row["forged_dS"])), Q(1, 49))
        self.assertEqual(row["forged_sum"], "1/49")


if __name__ == "__main__":
    unittest.main()
