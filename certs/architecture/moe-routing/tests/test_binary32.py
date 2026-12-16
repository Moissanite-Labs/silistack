"""Boundary and metamorphic checks for the rational rounding oracle."""

from fractions import Fraction as Q
import unittest

from moe_certs.binary32 import decode, encode, stability


class RoundingTests(unittest.TestCase):
    def test_every_finite_exponent(self):
        for e in range(255):
            for m in (0, 1, 2, 0x400001, 0x7ffffe, 0x7fffff):
                x = (e << 23) + m
                self.assertEqual(encode(decode(x)), x)
                self.assertEqual(encode(-decode(x)), x | (int(x > 0) << 31))
                if x != 0x7f7fffff:
                    mid = (decode(x) + decode(x+1)) / 2
                    self.assertEqual(encode(mid), x + (x & 1))
                    self.assertEqual(encode(-mid), (x + (x & 1)) | (1 << 31))

    def test_exceptions(self):
        for x in (True, "1", None, 1 << 130, (1 << 128) - (1 << 103)):
            with self.assertRaises(ValueError):
                encode(x)
        for x in (-1, 0x7f800000, 0xffffffff, False, 1 << 32):
            with self.assertRaises(ValueError):
                decode(x)
        with self.assertRaises(ValueError):
            stability([1 << 127, 1], [1 << 127, 0], 1)

    def test_margin_and_ties(self):
        s = stability([1, 1], [0, Q(1, 1 << 24)], 1)
        self.assertEqual((s.exact, s.machine, s.protected), ((1,), (0,), False))
        self.assertEqual(s.max_error, s.gap)
        r = stability([1, 1], [0, Q(1, 1 << 22)], 1)
        self.assertTrue(r.protected)
        self.assertEqual(r.machine, (1,))
        self.assertEqual(stability([3, 3, 3], [0]*3, 2).machine, (0, 1))
        self.assertIsNone(stability([2, 1], [0, 0], 2).gap)
