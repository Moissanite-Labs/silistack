"""Exhaust valid masks, including explicit zeros and byte-boundary cases."""

import sys
import unittest
from fractions import Fraction as F
from itertools import combinations
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from packing import FORMATS, decode, encode, pack, savings, unpack


class PackingTests(unittest.TestCase):
    def test_whole_code_space(self):
        for n, m in FORMATS:
            expected = {sum(i * m**j for j, i in enumerate(mask)): mask
                        for mask in combinations(range(m), n)}
            self.assertEqual(len(expected), comb(m, n))
            for code in range(m**n):
                if code in expected:
                    self.assertEqual(decode(code, n, m), expected[code])
                    self.assertEqual(encode(expected[code], n, m), code)
                else:
                    with self.assertRaises(ValueError):
                        decode(code, n, m)

    def test_row_crossings(self):
        for n, m in FORMATS:
            masks = tuple(combinations(range(m), n))
            for count in range(1, len(masks) + 1):
                part = masks[:count]
                row = tuple(F(g * m - j, 3) if j in mask else 0
                            for g, mask in enumerate(part) for j in range(m))
                packed = pack(row, part, n, m)
                self.assertEqual(unpack(packed, n, m), (row, part))
                self.assertEqual(pack(*unpack(packed, n, m), n, m), packed)

    def test_layout(self):
        masks = ((0, 1), (2, 3), (0, 3))
        packed = pack((0,) * 12, masks, 2, 4)
        self.assertEqual(packed, (b"\xe4\x0c", (0,) * 6))
        self.assertEqual(unpack(packed, 2, 4)[1], masks)

    def test_invalid_fields(self):
        for mask in ((0,), (1, 1), (1, 0), (-1, 2), (2, 4), (False, 2), (0, 1.0)):
            with self.assertRaises(ValueError):
                encode(mask, 2, 4)
        for code in (-1, 16, 1.0, False):
            with self.assertRaises(ValueError):
                decode(code, 2, 4)
        for bad in ((0, 4), (3, 4), (4, 7), (True, 4), (2, 4.0)):
            with self.assertRaises(ValueError):
                decode(4, *bad)

    def test_invalid_rows(self):
        for payload in ((b"", ()), (b"", (1, 2)), (b"\x04", (1,)),
                        (b"\x14", (1, 2)), (b"\x04", (1.0, 2)), (b"\x04\x00", (1, 2))):
            with self.assertRaises(ValueError):
                unpack(payload, 2, 4)
        for row in ((1, 2, 3, 0), (1, 2, 0), (True, 2, 0, 0)):
            with self.assertRaises(ValueError):
                pack(row, ((0, 1),), 2, 4)

    def test_storage(self):
        self.assertEqual(savings(1, 4, 8, 4), (F(3, 4), F(11, 16)))
        self.assertEqual(savings(2, 4, 8, 2), (F(1, 2), F(3, 8)))
        self.assertEqual(savings(2, 4, 8, 1), (F(1, 2), F(1, 4)))
        self.assertEqual(savings(4, 8, 16, 2), (F(1, 2), F(13, 32)))
        with self.assertRaises(ValueError):
            savings(2, 4, 8, 0)


if __name__ == "__main__":
    unittest.main()
