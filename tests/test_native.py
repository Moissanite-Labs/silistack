"""Exercise the public C interface against a rational closed-form oracle."""

import ctypes as ct
from math import comb
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import fixed


def pack(lanes):
    """Transpose a list of lanes to the six contiguous C arrays."""
    return (ct.c_int64 * (6 * len(lanes)))(*(v for field in zip(*lanes) for v in field))


def setUpModule():
    global lib, supported
    subprocess.run(["make", "-s", "build/libreplay.so"], cwd=ROOT, check=True)
    lib = ct.CDLL(str(ROOT / "build/libreplay.so"))
    lib.ad_supported.argtypes = [ct.c_int]
    lib.ad_supported.restype = ct.c_int
    lib.ad_run.argtypes = [ct.c_int] * 4 + [ct.POINTER(ct.c_int64)] * 2 + [ct.POINTER(ct.c_int)]
    lib.ad_run.restype = ct.c_int
    supported = [isa for isa in range(3) if lib.ad_supported(isa)]


class Kernel(unittest.TestCase):
    def compare(self, length, inputs, budgets):
        batch = len(inputs)
        packed = pack(inputs)
        expected = pack([fixed.evaluate(length, lane) for lane in inputs])
        output = type(expected)()
        stats = (ct.c_int * 4)()
        for isa in (*supported, 3):
            for slots in budgets:
                with self.subTest(isa=isa, length=length, slots=slots, batch=batch):
                    ct.memset(output, 0xA5, ct.sizeof(output))
                    self.assertEqual(lib.ad_run(isa, length, slots, batch, packed, output, stats), 0)
                    if bytes(output) != bytes(expected):
                        self.assertEqual(list(output), list(expected))
                    self.assertEqual(stats[3], max(supported) if isa == 3 else isa)
                    if slots:
                        t = next(j for j in range(length) if comb(slots + j, slots) >= length)
                        self.assertEqual(stats[0], t * length - comb(slots + t, slots + 1))
                        self.assertTrue(1 <= stats[1] <= slots)
                        self.assertEqual(stats[2], t)
                    else:
                        self.assertEqual(stats[:3], [0, length, 0])
        self.assertEqual(bytes(packed), bytes(pack(inputs)))

    def test_all_lengths_and_slots(self):
        inputs = list(fixed.lanes(17))
        for record in fixed.records():
            self.compare(record["length"], inputs + [tuple(record["input"])], range(9))

    def test_vector_tails_and_maximum_batch(self):
        for size in (*range(1, 18), 4096):
            self.compare(17, list(fixed.lanes(size)), (0, 1, 4, 8))

    def test_bad_parameters(self):
        lane = pack(list(fixed.lanes(1)))
        out = type(lane)()
        stats = (ct.c_int * 4)()
        self.assertIn(0, supported)
        for params in ((-1, 1, 0, 1), (4, 1, 0, 1), (0, 0, 0, 1), (0, 129, 0, 1),
                       (0, 1, -1, 1), (0, 1, 9, 1), (0, 1, 1, 0), (0, 1, 1, 4097)):
            self.assertEqual(lib.ad_run(*params, lane, out, stats), 1)
        for buffers in ((None, out, stats), (lane, None, stats), (lane, out, None)):
            self.assertEqual(lib.ad_run(0, 1, 1, 1, *buffers), 1)
        for isa in set(range(3)).difference(supported):
            self.assertEqual(lib.ad_run(isa, 1, 1, 1, lane, out, stats), 2)

    def test_domain_rejection(self):
        out = (ct.c_int64 * 6)()
        stats = (ct.c_int * 4)()
        for i in range(6):
            bad = [fixed.LIMIT + 1, -fixed.LIMIT - 1, -(1 << 63), (1 << 63) - 1]
            if i in (1, 3, 4):
                bad.extend((1, -1, 255))
            for value in bad:
                lane = [0] * 6
                lane[i] = value
                with self.assertRaises(ValueError):
                    fixed.evaluate(1, lane)
                self.assertEqual(lib.ad_run(3, 1, 1, 1, pack([lane]), out, stats), 1)

    def test_fixed_domain(self):
        for length in (0, 129, -1, True):
            with self.assertRaises(ValueError):
                fixed.evaluate(length, (0,) * 6)
        for lane in ((), (0,) * 7, (False,) * 6):
            with self.assertRaises(ValueError):
                fixed.evaluate(1, lane)
        with self.assertRaises(ArithmeticError):
            fixed.encode(1 << 47)


if __name__ == "__main__":
    unittest.main()
