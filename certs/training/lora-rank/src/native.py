"""Typed C bindings and an unbounded integer oracle for synthetic problems."""

from ctypes import (
    CDLL, POINTER, c_int, c_int8, c_int16, c_int32, c_int64, c_size_t, sizeof,
)
from dataclasses import dataclass
from itertools import chain
from operator import mul
from pathlib import Path
from random import Random

ISAS = ("scalar", "AVX2", "AVX-512F")
AUTO = 3
OK, INVALID, UNAVAILABLE, RANGE, MISMATCH = range(5)


def library():
    lib = CDLL(str(Path(__file__).resolve().parents[1] / "build" / "liblora.so"))
    dimensions = [c_size_t] * 3
    weights = [POINTER(c_int8), POINTER(c_int16), POINTER(c_int32)]
    vector = POINTER(c_int16)
    result = POINTER(c_int64)
    signatures = {
        "lora_available": [c_int],
        "lora_fused": [c_int, *dimensions, *weights, vector, result, result],
        "lora_merge": [*dimensions, *weights, result],
        "lora_dense": [c_int, c_size_t, c_size_t, result, vector, result],
        "lora_verify": [*dimensions, *weights, vector, result],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes = arguments
        function.restype = c_int
    return lib


def _matrix(rows, height, width, dtype):
    if len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError("inconsistent input shape")
    entries = list(chain.from_iterable(rows))
    limit = 1 << (sizeof(dtype) * 8 - 1)
    if any(type(v) is not int or not -limit <= v < limit for v in entries):
        raise ValueError("entry outside signed storage range")
    return (dtype * len(entries))(*entries)


def matvec(matrix, x):
    if any(len(row) != len(x) for row in matrix):
        raise ValueError("incompatible matrix-vector dimensions")
    return [sum(map(mul, row, x)) for row in matrix]


@dataclass
class Problem:
    w: list
    a: list
    b: list
    x: list

    @classmethod
    def sample(cls, m, n, r, seed):
        rng = Random(seed)

        def matrix(rows, cols, lo, hi):
            return [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]

        return cls(matrix(m, n, -128, 127), matrix(r, n, -255, 255),
                   matrix(m, r, -65536, 65535), matrix(1, n, -4096, 4095)[0])

    def pack(self):
        """Validate before passing flat row-major buffers through ctypes."""
        m, n, r = len(self.w), len(self.x), len(self.a)
        if min(m, n, r) < 1 or max(m, n, r) >= 2**31:
            raise ValueError("invalid matrix dimensions")
        return (m, n, r, _matrix(self.w, m, n, c_int8), _matrix(self.a, r, n, c_int16),
                _matrix(self.b, m, r, c_int32), _matrix([self.x], 1, n, c_int16))

    def fused(self):
        ax = matvec(self.a, self.x)
        base = matvec(self.w, self.x)
        delta = matvec(self.b, ax)
        return [u + v for u, v in zip(base, delta, strict=True)]

    def merged(self):
        if any(len(row) != len(self.a) for row in self.b):
            raise ValueError("incompatible factor dimensions")
        columns = list(zip(*self.a, strict=True))
        return [[weight + sum(map(mul, left, right))
                 for weight, right in zip(row, columns, strict=True)]
                for left, row in zip(self.b, self.w, strict=True)]
