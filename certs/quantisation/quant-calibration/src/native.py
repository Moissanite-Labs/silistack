"""Checked ctypes adapter for reusable single-vector calls."""

import ctypes as ct
from math import lcm
from pathlib import Path


BUILD = Path(__file__).resolve().parents[1] / "build"
PATHS = {1: "scalar", 2: "avx2", 4: "avx512f+bmi2"}
I16 = ct.c_int16
I64 = ct.c_int64


def library(name="libternary.so"):
    lib = ct.CDLL(str(BUILD / name))
    lib.ternary_paths.argtypes = []
    lib.ternary_paths.restype = ct.c_uint
    size = ct.c_size_t
    lib.ternary_gemv.argtypes = [ct.c_uint, size, size, ct.c_char_p, size, ct.c_char_p,
                                 size, ct.POINTER(I16), size, ct.POINTER(I16), size,
                                 ct.POINTER(I64), size]
    lib.ternary_gemv.restype = ct.c_int
    vec = ct.POINTER(ct.c_int32)
    lib.lattice_check.argtypes = [size, vec, ct.c_int32, ct.c_int32, vec]
    lib.lattice_check.restype = ct.c_int
    return lib


def check_point(lib, x, k, z):
    """Validate bounded integer inputs before crossing the C ABI."""
    n = len(x)
    if (n not in (4, 8) or len(z) != n or type(k) is not int or k < 1 or
            any(type(a) is not int for a in z)):
        raise ValueError("invalid native point")
    den = lcm(*(v.denominator for v in x))
    nums = [v.numerator * (den // v.denominator) for v in x]
    if max(map(abs, (k, den, *z, *nums))) > 10000:
        raise ValueError("outside native lattice range, use --python-only")
    vec = ct.c_int32 * n
    status = lib.lattice_check(n, vec(*nums), den, k, vec(*z))
    if status:
        raise ValueError(f"lattice_check status {status}")


class Product:
    def __init__(self, lib, packed, scales, x):
        rows, cols = packed.rows, packed.cols
        if type(packed.masks) is not bytes or type(packed.signs) is not bytes:
            raise ValueError("expected byte streams")
        if any(type(n) is not int or not 1 <= n <= 2147483647 for n in (rows, cols)):
            raise ValueError("invalid shape")
        if len(x) != cols or len(scales) != rows*((cols+63)//64):
            raise ValueError("invalid input length")
        if any(type(v) is not int or not -32768 <= v <= 32767 for a in (x, scales) for v in a):
            raise ValueError("expected int16")
        self.call = lib.ternary_gemv
        self.y = (I64 * rows)()
        self.args = (rows, cols, packed.masks, len(packed.masks), packed.signs, len(packed.signs),
                     (I16 * len(scales))(*scales), len(scales), (I16 * cols)(*x), cols,
                     self.y, rows)

    def run(self, path=0):
        if type(path) is not int or path not in (0, *PATHS):
            raise ValueError("unknown path")
        status = self.call(path, *self.args)
        if status:
            raise ValueError(f"ternary_gemv status {status}")
        return self.y
