"""Boundary cases for direct binary rounding and unmerged evaluation."""

import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.absorption import examples, round_binary, verify


class RoundingTests(unittest.TestCase):
    def test_all_positive_encodings_and_midpoints(self):
        # These dyadic values widen exactly. Decode bf16 by zero-extending
        # its fraction field to binary32, then do all arithmetic over Q.
        for fmt, infinity in (("bf16", 0x7F80), ("fp16", 0x7C00)):
            prev = Fraction(0)
            for bits in range(1, infinity):
                word = bits.to_bytes(2, "big")
                if fmt == "bf16":
                    value = Fraction(struct.unpack(">f", word + b"\x00\x00")[0])
                else:
                    value = Fraction(struct.unpack(">e", word)[0])
                self.assertEqual(round_binary(value, fmt), value)
                even = prev if bits % 2 else value
                self.assertEqual(round_binary((prev + value) / 2, fmt), even)
                prev = value

    def test_midpoints(self):
        for fmt, step in (("bf16", Fraction(1, 128)), ("fp16", Fraction(1, 1024))):
            epsilon = Fraction(1, 1 << 100)
            for sign in (1, -1):
                for position, expected in (
                    (1 - step / 4, 1),
                    (1 - step / 4 - epsilon, 1 - step / 2),
                    (1 + step / 2, 1),
                    (1 + step / 2 + epsilon, 1 + step),
                    (1 + 3 * step / 2, 1 + 2 * step),
                    (2 - step / 2, 2),
                ):
                    self.assertEqual(round_binary(sign * position, fmt), sign * expected)

    def test_subnormals(self):
        for fmt, d, e in (("bf16", 133, 126), ("fp16", 24, 14)):
            step, normal = Fraction(1, 1 << d), Fraction(1, 1 << e)
            for sign in (1, -1):
                for position, expected in (
                    (0, 0),
                    (step / 2, 0),
                    (2 * step / 3, step),
                    (3 * step / 2, 2 * step),
                    (normal - step, normal - step),
                    (normal - step / 2, normal),
                    (normal + step / 2, normal),
                ):
                    self.assertEqual(round_binary(sign * position, fmt), sign * expected)

    def test_overflow(self):
        for fmt, maximum, half_step in (("bf16", 255 << 120, 1 << 119), ("fp16", 65504, 16)):
            for sign in (1, -1):
                threshold = maximum + half_step
                self.assertEqual(round_binary(sign * (threshold - 1), fmt), sign * maximum)
                for magnitude in (threshold, 1 << 1000):
                    with self.assertRaises(OverflowError):
                        round_binary(sign * magnitude, fmt)

    def test_inexact_input_type(self):
        for bad in (True, 0.5, "1/2"):
            with self.assertRaises(TypeError):
                round_binary(bad, "fp16")
        with self.assertRaises(ValueError):
            round_binary(0, "unknown")


class AbsorptionTests(unittest.TestCase):
    def test_exact_recovery(self):
        records = examples()
        self.assertEqual([r["format"] for r in records], ["bf16", "fp16"])
        for record in records:
            verify(record)
            self.assertEqual(record["merged_y"], [0, 0])
            self.assertEqual(record["fused_y"], [2, -2])

    def test_too_small_base(self):
        record = examples()[0]
        record["format"] = "fp16"
        with self.assertRaisesRegex(ValueError, "incomplete absorption"):
            verify(record)

    def test_invisible_output(self):
        record = examples()[1]
        record.update(x=[1, 1], base_y=[16384, -16384], merged_y=[16384, -16384],
                      exact_y=[16384, -16384], fused_y=[16384, -16384])
        with self.assertRaisesRegex(ValueError, "total loss"):
            verify(record)

    def test_impostors(self):
        for change in ({"a": [[True, -1]]}, {"base_y": [0, 0.0]}, {"b": [[1], []]},
                       {"extra": 0}, {"w0": [[1 << 130, 1], [1, 1]]},
                       {"merged_y": [2, -2]}, {"format": []}):
            with self.assertRaises(ValueError):
                verify({**examples()[0], **change})


if __name__ == "__main__":
    unittest.main()
