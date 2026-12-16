"""Cross-check the rational simulator with packed floats and native sqrtf."""

import ctypes
from ctypes.util import find_library
from fractions import Fraction
from math import isnan
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cancellation


def _binary32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def _bfloat16(x):
    # Round directly from binary64 to eight significant bits. All nonzero
    # intermediates in this case are in the normal bfloat16 range.
    bits = struct.unpack(">Q", struct.pack(">d", x))[0]
    hi, lo = divmod(bits, 1 << 45)
    if lo > 1 << 44 or (lo == 1 << 44 and hi % 2):
        hi += 1
    return struct.unpack(">d", struct.pack(">Q", hi << 45))[0]


def _packed_variance(values, rnd):
    total = total2 = 0.0
    for x in values:
        total = rnd(total + x)
        total2 = rnd(total2 + rnd(x * x))
    mean = rnd(total / len(values))
    return rnd(rnd(total2 / len(values)) - rnd(mean * mean))


class CancellationTest(unittest.TestCase):
    def test_packed_float_replay(self):
        records = cancellation.records()
        self.assertEqual(len(records), 2)
        for record, rnd, naive, stable in (
            (records[0], _binary32, -16, Fraction(25, 262144)),
            (records[1], _bfloat16, -2097152, Fraction(0)),
        ):
            with self.subTest(fmt=record["format"]):
                values = [rnd(10000.01)] * 7 + [rnd(9999.99)] * 7
                shifted = [rnd(x - values[0]) for x in values]
                self.assertEqual(_packed_variance(values, rnd), naive)
                self.assertEqual(_packed_variance(shifted, rnd), stable)
                self.assertEqual(record["naive_variance"], str(naive))
                self.assertEqual(record["shifted_variance"], str(stable))
                self.assertEqual(record["exact_variance"], "1/10000")
                self.assertEqual(record["welford_variance"], "1/10000")
                cancellation.verify(record)

    def test_native_invalid_sqrt(self):
        sqrtf = ctypes.CDLL(find_library("m")).sqrtf
        sqrtf.argtypes = [ctypes.c_float]
        sqrtf.restype = ctypes.c_float
        for record in cancellation.records():
            self.assertTrue(isnan(sqrtf(float(record["naive_variance"]))))
            self.assertEqual(record["naive_sqrt"], "NaN")

    def test_bfloat16_lost_contrast(self):
        record = cancellation.records()[1]
        self.assertEqual(record["stored_first"], "9984")
        self.assertEqual(record["stored_second"], "9984")
        self.assertEqual(record["rounded_mean"], "10112")

    def test_ties_and_ranges(self):
        for precision in (8, 24):
            half_ulp = Fraction(1, 2**precision)
            for sign in (-1, 1):
                for k, expected in ((1, 0), (3, 4)):
                    x = sign * (1 + k * half_ulp)
                    self.assertEqual(
                        cancellation._rounded(x, precision),
                        sign * (1 + expected * half_ulp),
                    )
            for value in (Fraction(1, 2**127), Fraction(2**128), Fraction(2**128 - 1)):
                with self.assertRaises(ValueError):
                    cancellation._rounded(value, precision)

    def test_reject_wrong_types_and_keys(self):
        record = cancellation.records()[0]
        for bad in (None, {}, dict(record, extra=1), dict(record, count_per_value=7.0)):
            with self.assertRaises(ValueError):
                cancellation.verify(bad)


if __name__ == "__main__":
    unittest.main()
