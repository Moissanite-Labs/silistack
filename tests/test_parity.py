"""Binary32 edge cases and reproducible differential tests for both backends."""

import os
import random
import unittest

from flashkv.native import ATTENTION, DOT, FWHT, PACK, binary, execute, header

PROGRAM = os.environ.get("KV_PROGRAM")


@unittest.skipUnless(PROGRAM, "set KV_PROGRAM to a compiled driver")
class Parity(unittest.TestCase):
    def compare(self, op, n, d, param, payload, size):
        request = header(op, n, d, param) + payload
        scalar = execute(PROGRAM, "scalar", request)
        auto = execute(PROGRAM, "auto", request)
        self.assertEqual(len(scalar), size)
        self.assertEqual(scalar, auto)
        return scalar

    def test_random_rows(self):
        rng = random.Random(0x211FA)
        for n, d in ((1, 64), (33, 128), (127, 64), (129, 128)):
            keys = binary([rng.uniform(-80, 80) for _ in range(n * d)])
            scores = binary([rng.uniform(-110, 40) for _ in range(n)])
            query = binary([rng.uniform(-4, 4) for _ in range(d)])
            with self.subTest(n=n, d=d):
                self.compare(FWHT, 1, d, 0, query, 4 * d)
                for tile in (32, 64):
                    self.compare(ATTENTION, n, d, tile, scores + keys, 4 * d)
                for bits in (2, 4):
                    size = n * d * (bits + 1) // 8
                    blob = self.compare(PACK, n, d, bits, keys, size)
                    self.compare(DOT, n, d, bits, query + blob, 4 * n)

    def test_quantization_boundaries(self):
        # Binary32 neighbors of 1/2 are asymmetric at the binade boundary.
        below, above = 0.5 - 2**-25, 0.5 + 2**-24
        tiny = 2**-149
        for bits, limit in ((2, 1), (4, 7)):
            with self.subTest(bits=bits):
                half = [limit, -limit, below, -below, 0.5, -0.5, above, -above]
                hard = [limit, -limit, 0, 0, 1, -1, 1, -1]
                # A zero group, a nonzero group too small for division by 7,
                # and a group whose rounded scale requires clamping.
                peak = 8 if bits == 4 else 1
                keys = (half * 4 + [0, -0.0] * 16 + [tiny, -tiny] * 16
                        + [peak * tiny, -peak * tiny] * 16)
                levels = (hard * 4 + [0] * 32 + [1, -1] * 16
                          + [limit, -limit] * 16)
                blob = self.compare(PACK, 1, 128, bits, binary(keys), 16 + 16 * bits)
                self.assertEqual(blob[:16], binary([1, 0, tiny, tiny]))
                packed = int.from_bytes(blob[16:], "little")
                for i, level in enumerate(levels):
                    field = (packed >> (i * bits)) & ((1 << bits) - 1)
                    self.assertEqual(field - limit, level, f"channel {i}")
