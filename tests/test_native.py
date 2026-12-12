"""Test exact verifier sensitivity and the native domain boundaries."""

import sys
import unittest
from ctypes import c_int, c_int32, c_int64
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import native
from projection import RANKS

OK, INVALID, UNSUPPORTED, RANGE, ALLOC, MISMATCH = range(6)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = native.load()
        cls.backends = [i for i in native.BACKENDS if cls.lib.tp_supported(i)]

    def test_every_output_bit_on_every_replica(self):
        x = (c_int32 * 1)(-7)
        a = (c_int32 * 8)(*range(8))
        b = (c_int32 * 8)(*range(8, 16))
        total = -7 * sum(i * (8 + i) for i in range(8))
        checks = 0
        for p in RANKS:
            out = (c_int64 * p)(*([total] * p))
            args = p, 1, 1, 8, 1, x, a, b, out
            self.assertEqual(self.lib.tp_verify(*args), OK)
            for rank in range(p):
                for bit in range(64):
                    out[rank] = total ^ (1 << bit)
                    self.assertEqual(self.lib.tp_verify(*args), MISMATCH)
                    out[rank] = total
                    checks += 1
        self.assertEqual(checks, 1152)

    def test_wide_carries(self):
        # Exercise both sides of low-word signed wrap, with negative multipliers.
        factors = [-1, 2, -3, 5, 0, 1, 3, -5, -7]
        b = (c_int32 * 9)(*factors)
        a = (c_int32 * 1)(1 << 16)
        for value in [32767, 32768, 32769, 65535, 65536, 98304, (1 << 31) - 1]:
            for sign in [-1, 1]:
                x = (c_int32 * 1)(sign * value)
                expected = [x[0] * a[0] * y for y in factors]
                for isa in self.backends:
                    out = (c_int64 * 9)()
                    status = self.lib.tp_project(isa, 2, 1, 1, 1, 1, 9, c_int(1), x, a, b, out)
                    self.assertEqual(status, OK)
                    self.assertEqual(out[:], expected)

    def test_fail_closed_before_mutation(self):
        for isa in self.backends:
            for schedule in native.SCHEDULES:
                for unsafe in [-(1 << 63), -(1 << 62), 1 << 62]:
                    values = [1, 2, 1 << 62, 3, 4, unsafe]
                    buf = (c_int64 * 6)(*values)
                    self.assertEqual(self.lib.tp_reduce(isa, schedule, 2, 3, buf), RANGE)
                    self.assertEqual(buf[:], values)
                out = (c_int64 * 2)(1, 2)
                a = (c_int32 * 2)(-(1 << 31), -(1 << 31))
                b = (c_int32 * 2)(1, -1)
                widths = (c_int * 2)(1, 1)
                status = self.lib.tp_project(isa, schedule, 2, 1, 1, 2, 1, widths, a, a, b, out)
                self.assertEqual(status, RANGE)
                self.assertEqual(out[:], [1, 2])

    def test_dispatch(self):
        self.assertIn(-1, self.backends)
        self.assertIn(0, self.backends)
        x = c_int64(1)
        for isa in (-2, 3, 99):
            self.assertEqual(self.lib.tp_supported(isa), 0)
            self.assertEqual(self.lib.tp_reduce(isa, 2, 1, 1, x), UNSUPPORTED)
        self.assertEqual(self.lib.tp_reduce(0, -1, 1, 1, x), INVALID)
        with self.assertRaises(OverflowError):
            native._array(c_int32, [1 << 31])


if __name__ == "__main__":
    unittest.main()
