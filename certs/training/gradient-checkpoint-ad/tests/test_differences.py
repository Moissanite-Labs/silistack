"""Cross-check the rational rounding model with per-operation hardware casts."""

from fractions import Fraction as Q
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import differences as fd


def hardware(bits, power):
    code = ">f" if bits == 32 else ">d"

    def r(number):
        return struct.unpack(code, struct.pack(code, number))[0]

    def f(x):
        return r(16 + r(x + r(x * x)))

    h = r(1 / 10 ** power)
    x = 1 / 16
    left, right = r(x - h), r(x + h)
    low, center, high = f(left), f(x), f(right)
    forward, central = r(r(high - center) / h), r(r(high - low) / r(2 * h))
    return h, left, right, low, center, high, forward, central


class Differences(unittest.TestCase):
    def test_all_steps(self):
        names = ("h", "x_minus", "x_plus", "f_minus", "f", "f_plus", "forward", "central")
        for row in fd.records():
            bits, power = row["bits"], row["power"]
            with self.subTest(bits=bits, power=power):
                expected = tuple(map(Q, hardware(bits, power)))
                self.assertEqual(tuple(Q(row[name]) for name in names), expected)
                self.assertEqual(Q(row["exact"]), Q(9, 8))
                for key in ("forward", "central"):
                    self.assertEqual(Q(row[key + "_error"]), abs(Q(row[key]) - Q(9, 8)))

    def test_distinct_inputs_identical_outputs(self):
        for bits, power in ((32, 8), (64, 15)):
            row = fd.experiment(bits, power)
            self.assertLess(Q(row["x_minus"]), fd.POINT)
            self.assertGreater(Q(row["x_plus"]), fd.POINT)
            self.assertEqual(row["forward"], "0")
            self.assertEqual(row["central"], "0")
            self.assertLess(Q(fd.experiment(bits, 1)["central_error"]), Q(1, 1000))

    def test_ties_and_boundaries(self):
        for bits, p in ((32, 24), (64, 53)):
            half = Q(1, 1 << p)
            self.assertEqual(fd.rounded(1 + half, bits), 1)
            self.assertEqual(fd.rounded(-1 - 3 * half, bits), -1 - 4 * half)
            self.assertEqual(fd.rounded(0, bits), 0)
        for value, bits in ((1, 16), (1 << 128, 32), (Q(1, 1 << 127), 32),
                            ((1 << 128) - (1 << 100), 32)):
            with self.assertRaises(ValueError):
                fd.rounded(value, bits)
        with self.assertRaises(ValueError):
            fd.experiment(64, 0)


if __name__ == "__main__":
    unittest.main()
