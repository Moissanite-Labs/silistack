"""Cross-language differential tests on independently generated dense inputs."""

import ctypes as ct
import itertools
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from packing import pack

MASKS = tuple(itertools.combinations(range(4), 2))
WIDTHS = (ct.c_int8, ct.c_int16)
SHAPES = tuple((1 + i % 7, k, n)
               for i, k in enumerate((4, 8, 12, 16, 20, 32, 60, 68, 124, 256))
               for n in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65))


def load():
    path = ROOT / "build" / "libnm24.so"
    if not path.exists():
        subprocess.run(["make", "build/libnm24.so"], cwd=ROOT, check=True)
    lib = ct.CDLL(str(path))
    lib.nm24_available.argtypes = [ct.c_int]
    for dtype in WIDTHS:
        a, z = ct.POINTER(dtype), ct.POINTER(ct.c_int64)
        dims = [ct.c_size_t] * 3
        tag = f"i{8 * ct.sizeof(dtype)}"
        getattr(lib, "nm24_" + tag).argtypes = [ct.c_int, *dims, ct.POINTER(ct.c_uint8), a, a, z]
        getattr(lib, "nm24_dense_" + tag).argtypes = [*dims, a, a, z]
    return lib


def inputs(dtype, m, k, n, extreme=False):
    limit = 1 << (8 * ct.sizeof(dtype) - 1)
    rng = Random(70001 * k + 433 * n + m + limit)
    def draw():
        return -limit if extreme else rng.randrange(-limit, limit)

    dense, metadata, values = [], bytearray(), []
    for i in range(m):
        masks = [MASKS[(i + g + n) % len(MASKS)] for g in range(k // 4)]
        row = [draw() if j in mask else 0 for mask in masks for j in range(4)]
        payload = pack(row, masks, 2, 4)
        dense.extend(row)
        metadata.extend(payload.metadata)
        values.extend(payload.values)
    b = [draw() for _ in range(k * n)]
    oracle = [sum(v * z for v, z in zip(dense[i*k:(i+1)*k], b[j::n], strict=True))
              for i in range(m) for j in range(n)]
    if k <= 16 and n <= 4:
        other = [sum(Fraction(dense[i*k+h]) * b[h*n+j] for h in range(k))
                 for i in range(m) for j in range(n)]
        if other != oracle:
            raise ArithmeticError("rational reference mismatch")
    return ((dtype * len(dense))(*dense), (ct.c_uint8 * len(metadata))(*metadata),
            (dtype * len(values))(*values), (dtype * len(b))(*b), oracle)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load()

    def compare(self, dtype, m, k, n, extreme=False):
        dense, metadata, values, b, oracle = inputs(dtype, m, k, n, extreme)
        tag = f"i{8 * ct.sizeof(dtype)}"
        ref = getattr(self.lib, "nm24_dense_" + tag)
        packed = getattr(self.lib, "nm24_" + tag)
        out = (ct.c_int64 * (m*n))()
        self.assertEqual(ref(m, k, n, dense, b, out), 0)
        expected = bytes((ct.c_int64 * (m*n))(*oracle))
        self.assertEqual(bytes(out), expected)
        self.assertEqual(list(out), oracle)
        for isa in range(4):
            ct.memset(out, 0xA5, ct.sizeof(out))
            before = bytes(out)
            status = packed(isa, m, k, n, metadata, values, b, out)
            if self.lib.nm24_available(isa):
                self.assertEqual(status, 0)
                self.assertEqual(bytes(out), expected, f"ISA {isa}")
            else:
                self.assertEqual(status, 2)
                self.assertEqual(bytes(out), before)

    def test_shapes(self):
        for dtype, shape in itertools.product(WIDTHS, SHAPES):
            with self.subTest(dtype=dtype, shape=shape):
                self.compare(dtype, *shape)

    def test_negative_extremes(self):
        for dtype, n in itertools.product(WIDTHS, (1, 33)):
            self.compare(dtype, 3, 132, n, extreme=True)

    def test_reject_all_bad_bytes(self):
        self.assertTrue(self.lib.nm24_available(0))
        self.assertTrue(self.lib.nm24_available(1))
        self.assertFalse(self.lib.nm24_available(4))
        for k in (4, 8):
            _, meta, v, b, _ = inputs(ct.c_int8, 1, k, 1)
            legal = {i + 4*j for i, j in MASKS}
            for byte in range(256):
                meta[0] = byte
                valid = byte % 16 in legal and (byte // 16 in legal if k == 8 else byte < 16)
                out = (ct.c_int64 * 1)(-77)
                status = self.lib.nm24_i8(0, 1, k, 1, meta, v, b, out)
                self.assertEqual(status, 0 if valid else 1)
                if not valid:
                    self.assertEqual(out[0], -77)


if __name__ == "__main__":
    unittest.main()
