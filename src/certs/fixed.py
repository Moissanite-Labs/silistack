"""Unbounded integer Q10 reference equations and a thin native test harness."""

import ctypes as ct
from dataclasses import dataclass
from operator import mul
from pathlib import Path


SCALE = 1024
MODES = ("scalar", "avx2", "avx512f", "auto")
LIBRARY = Path(__file__).resolve().parents[2] / "build" / "libkernels.so"


def nearest(numerator, denominator):
    """Round to the nearest integer, resolving half units away from zero."""
    q, r = divmod(abs(numerator), denominator)
    magnitude = q + (2 * r >= denominator)
    return -magnitude if numerator < 0 else magnitude


def spectral(x):
    """Round the exact cubic once, component by component."""
    return [nearest(3 * SCALE**2 * s - s**3, 2 * SCALE**2) for s in x]


def matrix(rows, cols, x):
    """Evaluate X(X^T X) on row-major entries, using a right Gram matrix."""
    if rows <= 0 or cols <= 0 or len(x) != rows * cols:
        raise ValueError("invalid matrix shape")
    vectors = [x[j::cols] for j in range(cols)]
    gram = [[sum(map(mul, column, v)) for v in vectors] for column in vectors]
    result = []
    for i in range(0, len(x), cols):
        row = x[i:i + cols]
        for s, column in zip(row, gram, strict=True):
            cubic = sum(map(mul, row, column))
            result.append(nearest(3 * SCALE**2 * s - cubic, 2 * SCALE**2))
    return result


def lion(w, m, g, eta, b1, b2):
    """Compute momentum from each old state and its gradient independently."""
    params, moments = [], []
    for p, a, b in zip(w, m, g, strict=True):
        difference = a - b
        direction = SCALE * b + b1 * difference
        params.append(p + (eta if direction < 0 else -eta if direction > 0 else 0))
        moments.append(nearest(SCALE * b + b2 * difference, SCALE))
    return params, moments


def load_library(path=LIBRARY):
    lib = ct.CDLL(str(path))
    word = ct.c_int32
    buf = ct.POINTER(word)
    prefix = [ct.c_int, ct.c_size_t]
    lib.cert_supported.argtypes = [ct.c_int]
    lib.cert_spectral.argtypes = prefix + [buf, buf]
    lib.cert_matrix.argtypes = prefix + [ct.c_size_t, buf, buf]
    lib.cert_lion.argtypes = prefix + [buf, buf, buf, word, word, word, buf, buf]
    return lib


@dataclass
class Call:
    """Prepared buffers allow benchmarking without repeatedly packing arrays."""

    function: object
    inputs: tuple
    outputs: tuple

    def __call__(self):
        status = self.function(*self.inputs, *self.outputs)
        if status:
            raise ValueError(f"native call failed with status {status}")

    def result(self):
        if len(self.outputs) == 1:
            return list(self.outputs[0])
        return tuple(map(list, self.outputs))


def _buffer(values):
    if any(type(v) is not int or v < -(1 << 31) or v >= 1 << 31 for v in values):
        raise ValueError("expected signed int32 entries")
    return (ct.c_int32 * len(values))(*values)


def prepare(lib, isa, kernel, *args):
    """Bind the oracle's arguments to checked C signatures."""
    if type(isa) is not int or isa not in range(len(MODES)):
        raise ValueError("invalid ISA")
    if kernel == "spectral":
        x, = args
        return Call(lib.cert_spectral, (isa, len(x), _buffer(x)), ((ct.c_int32 * len(x))(),))
    if kernel == "matrix":
        rows, cols, x = args
        if (type(rows) is not int or type(cols) is not int or
                rows <= 0 or cols <= 0 or len(x) != rows * cols):
            raise ValueError("invalid matrix shape")
        return Call(lib.cert_matrix, (isa, rows, cols, _buffer(x)), ((ct.c_int32 * len(x))(),))
    if kernel == "lion":
        w, m, g, eta, b1, b2 = args
        n = len(w)
        if len(m) != n or len(g) != n:
            raise ValueError("parameter length mismatch")
        constants = _buffer((eta, b1, b2))
        inputs = (isa, n, _buffer(w), _buffer(m), _buffer(g), *constants)
        return Call(lib.cert_lion, inputs, ((ct.c_int32 * n)(), (ct.c_int32 * n)()))
    raise ValueError("unknown kernel")
