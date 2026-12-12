"""Integer reference arithmetic and checked bindings for adjacent Q30 blocks."""

import ctypes as ct
import os
from fractions import Fraction
from pathlib import Path

SCALE = 1 << 30
INT_MIN, INT_MAX = -(1 << 31), (1 << 31) - 1


def _integer(value, low=INT_MIN, high=INT_MAX):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("integer outside the permitted range")
    return value


def _nearest(numerator, denominator):
    """Nearest integer with half ties away from zero. Denominator is positive."""
    magnitude = (2 * abs(numerator) + denominator) // (2 * denominator)
    return -magnitude if numerator < 0 else magnitude


def cayley_q30(a):
    """Quantize the first column of Cayley([[0, a], [-a, 0]])."""
    if type(a) not in (int, Fraction):
        raise ValueError("expected an integer or a rational parameter")
    p, q = a.numerator, a.denominator
    d = q * q + p * p
    return _nearest((q * q - p * p) * SCALE, d), _nearest(2 * p * q * SCALE, d)


def _product(c, s, x, y, low, high):
    _integer(c, -SCALE, SCALE)
    _integer(s, -SCALE, SCALE)
    _integer(x, low, high)
    _integer(y, low, high)
    u = _nearest(c * x - s * y, SCALE)
    v = _nearest(s * x + c * y, SCALE)
    return max(low, min(high, u)), max(low, min(high, v))


def apply(c, s, x, y):
    """Apply one Q30 block to two int32 values in any common scale."""
    return _product(c, s, x, y, INT_MIN, INT_MAX)


def fuse(c, s, x, y):
    """Compose two Q30 blocks, round once and clamp each coefficient to ±1."""
    return _product(c, s, x, y, -SCALE, SCALE)


def _tail(blocks, vector):
    if len(blocks) != len(vector) // 2:
        raise ValueError("expected one block per adjacent pair")
    return (_integer(vector[-1]),) if len(vector) % 2 else ()


def apply_vector(blocks, vector):
    """An unpaired last coordinate passes through the identity."""
    tail = _tail(blocks, vector)
    out = []
    for i, (c, s) in enumerate(blocks):
        out.extend(apply(c, s, vector[2 * i], vector[2 * i + 1]))
    return tuple(out) + tail


def _pack(pairs):
    n = len(pairs)
    first, second = (ct.c_int32 * n)(), (ct.c_int32 * n)()
    for i, (a, b) in enumerate(pairs):
        # ctypes would silently narrow integers outside the input range.
        first[i], second[i] = _integer(a), _integer(b)
    return first, second


class Native:
    """Load the shared object on demand and check each result before returning."""

    def __init__(self):
        default = Path(__file__).resolve().parents[1] / "build" / "libblocks.so"
        self.lib = ct.CDLL(str(Path(os.environ.get("OM_LIB", default)).resolve()))
        self.lib.om_available.argtypes = []
        self.lib.om_available.restype = ct.c_uint
        mask = self.lib.om_available()
        names = {1: "scalar", 2: "AVX2", 4: "AVX-512F"}
        self.paths = {bit: name for bit, name in names.items() if mask & bit}
        args = [ct.c_uint, ct.c_size_t] + [ct.POINTER(ct.c_int32)] * 6
        for fn in (self.lib.om_apply, self.lib.om_fuse,
                   self.lib.om_verify, self.lib.om_verify_fuse):
            fn.argtypes = args
            fn.restype = ct.c_int

    def _run(self, kernel, verifier, left, right, isa):
        if type(isa) is not int or (isa != 0 and isa not in self.paths):
            raise ValueError("unsupported instruction set")
        left, right = tuple(left), tuple(right)
        n = len(left)
        if len(right) != n:
            raise ValueError("block counts differ")
        u, v = (ct.c_int32 * n)(), (ct.c_int32 * n)()
        args = (isa, n, *_pack(left), *_pack(right), u, v)
        if kernel(*args):
            raise ValueError("invalid native inputs")
        if verifier(*args):
            raise ArithmeticError("native verification failed")
        return tuple(zip(u, v))

    def apply_vector(self, blocks, vector, isa=0):
        """Apply blocks to consecutive coordinates and preserve an odd tail."""
        tail = _tail(blocks, vector)
        pairs = tuple(zip(vector[::2], vector[1::2]))
        result = self._run(self.lib.om_apply, self.lib.om_verify, blocks, pairs, isa)
        return tuple(x for pair in result for x in pair) + tail

    def fuse(self, left, right, isa=0):
        """Return quantized coefficient pairs in block order."""
        return self._run(self.lib.om_fuse, self.lib.om_verify_fuse, left, right, isa)
