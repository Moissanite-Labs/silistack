"""Compare each C path directly with the rational quantisation equations."""

import ctypes as c
from fractions import Fraction as F
from pathlib import Path
from random import Random

N = 64
Packed = c.c_uint8 * (N // 2)
Vector = c.c_int32 * N


class Group(c.Structure):
    _fields_ = [
        ("packed", Packed), ("x", Vector), ("weight", Vector),
        ("scale", c.c_int32), ("bias", c.c_int32), ("threshold", c.c_int32),
    ]


def cases():
    # Codes, activations, weight numerators, scale, bias, threshold, denominator.
    limit = 1 << 20
    yield [15] * N, [127] * N, [-limit] * N, 4096, -65536, limit, 3
    yield [0] * N, [-127] * N, [limit] * N, 1, 65536, 0, 5

    # Force the residual onto and just either side of both shrinkage thresholds.
    q = [i % 16 for i in range(N)]
    offsets = (-8, -7, -6, 0, 6, 7, 8)
    w = [5 * code - 2 + offsets[i % len(offsets)] for i, code in enumerate(q)]
    yield q, list(range(-32, 32)), w, 5, 2, 7, 11

    rng = Random(17)
    for _ in range(125):
        q = [rng.randrange(16) for _ in range(N)]
        x = [rng.randint(-127, 127) for _ in range(N)]
        w = [rng.randint(-limit, limit) for _ in range(N)]
        yield (q, x, w, rng.randint(1, 4096), rng.randint(-65536, 65536),
               rng.randint(1, limit), rng.randint(2, 65537))


def oracle(q, x, weights, scale, bias, threshold, d):
    s, z, cutoff = F(scale, d), F(bias, scale), F(threshold, d)
    w = [F(t, d) for t in weights]
    reconstructed = [s * (code - z) for code in q]
    dot = sum(a * b for a, b in zip(x, reconstructed))
    residual = [a - b for a, b in zip(w, reconstructed)]
    e = [max(r - cutoff, 0) + min(r + cutoff, 0) for r in residual]
    next_z = sum(code - (a - b) / s for code, a, b in zip(q, w, e)) / N
    return dot, residual, e, next_z


def check():
    lib = c.CDLL(str(Path(__file__).resolve().parents[1] / "build/libhqq.so"))
    kernels = []
    for name in ("scalar", "avx2", "avx512f"):
        dot, step = lib[name + "_dot"], lib[name + "_step"]
        dot.restype = step.restype = c.c_int32
        dot.argtypes = [c.POINTER(Group)]
        step.argtypes = [c.POINTER(Group), c.POINTER(c.c_int32), c.POINTER(c.c_int32)]
        kernels.append((name, dot, step))

    for number, case in enumerate(cases(), 1):
        q, x, w, scale, bias, threshold, d = case
        packed = Packed(*(lo | hi << 4 for lo, hi in zip(q[::2], q[1::2])))
        expected = oracle(*case)
        for name, dot, step in kernels:
            group = Group(packed, Vector(*x), Vector(*w), scale, bias, threshold)
            r, e = Vector(), Vector()
            product = dot(c.byref(group))
            update = step(c.byref(group), r, e)
            actual = (F(product, d), [F(t, d) for t in r], [F(t, d) for t in e],
                      F(update, N * scale))
            if actual != expected:
                raise SystemExit(f"{name} disagrees with rational oracle in group {number}")
    print(f"Rational cross-check passed for {number} groups on all three paths")


if __name__ == "__main__":
    check()
