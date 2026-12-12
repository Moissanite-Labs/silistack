"""Compare every supported native path with independently scaled rational sums."""

import ctypes as ct
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microscale import E2M1, E4M3, E8M0

ISA = ("scalar", "AVX2", "AVX-512F", "auto")
I64 = ct.c_int64
I16 = ct.c_int16
U64 = ct.c_uint64


def load():
    subprocess.run(["make", "-s", "build/libmx.so"], cwd=ROOT, check=True, stdout=subprocess.PIPE)
    lib = ct.CDLL(str(ROOT / "build/libmx.so"))
    lib.mx_supported.argtypes = [ct.c_int]
    lib.mx_supported.restype = ct.c_int
    lib.mx_dot.argtypes = [ct.c_int, ct.c_int, ct.c_size_t, *([ct.c_char_p] * 4),
                           ct.POINTER(I64), ct.POINTER(I16)]
    lib.mx_dot.restype = ct.c_int
    lib.mx_reduce.argtypes = [ct.c_size_t, ct.POINTER(I64), ct.POINTER(I16), ct.POINTER(U64)]
    lib.mx_reduce.restype = ct.c_int
    return lib


def pack(fmt, codes):
    if fmt == E4M3:
        return bytes(codes)
    padded = codes + [15]
    return bytes(codes[i] + 16 * padded[i + 1] for i in range(0, len(codes), 2))


def cases(fmt):
    finite = {c: fmt.decode(c) for c in range(1 << fmt.width)
              if fmt.parts(c)[0] != "nan"}
    scale = E8M0.values
    # Isolate every ordered finite pair in a constant full SIMD block.
    for a in finite:
        left = [a] * 32 * len(finite)
        right = [b for b in finite for _ in range(32)]
        sa = bytes((b + a) % 255 for b in finite)
        sb = bytes((b - a) % 255 for b in finite)
        expected = [32 * finite[a] * finite[b] * scale[s] * scale[t]
                    for b, s, t in zip(finite, sa, sb, strict=True)]
        yield left, right, sa, sb, expected

    rng = Random(0xace0 + fmt.width)
    codes = list(finite)
    lengths = [*range(98), 127, 128, 129, 255, 256, 257, 511, 1023, 2048, 4097, 16385]
    for n in lengths:
        a = [rng.choice(codes) for _ in range(n)]
        b = [rng.choice(codes) for _ in range(n)]
        scales = [(0, 0), (254, 254), (0, 254), (127, 127)]
        blocks = (n + 31) // 32
        scales.extend((rng.randrange(255), rng.randrange(255)) for _ in range(blocks))
        sa = bytes(s for s, _ in scales[:blocks])
        sb = bytes(t for _, t in scales[:blocks])
        expected = []
        for k, (s, t) in enumerate(scales[:blocks]):
            start, stop = 32 * k, min(n, 32 * (k + 1))
            expected.append(sum((finite[a[i]] * scale[s]) * (finite[b[i]] * scale[t])
                                for i in range(start, stop)))
        yield a, b, sa, sb, expected


def reduce_exact(lib, mant, exp):
    words = (U64 * 10)()
    if lib.mx_reduce(len(mant), mant, exp, words):
        raise RuntimeError("reduction rejected valid inputs")
    integer = sum(w << (64 * i) for i, w in enumerate(words))
    if words[9] >> 63:
        integer -= 1 << 640
    return Q(integer, 1 << 272)


def compare(lib, fmt, paths):
    vectors = blocks = 0
    for a, b, sa, sb, expected in cases(fmt):
        n, count = len(a), len(expected)
        left, right = pack(fmt, a), pack(fmt, b)
        total = sum(expected)
        units = fmt.values[1] ** 2
        exponents = [s + t - 254 - (units.denominator.bit_length() - 1)
                     for s, t in zip(sa, sb, strict=True)]
        mantissas = [x / Q(2) ** e for x, e in zip(expected, exponents, strict=True)]
        for path in paths:
            mant = (I64 * count)()
            exp = (I16 * count)()
            context = f"{fmt.name} {ISA[path]} vector {vectors}, n={n}"
            if lib.mx_dot(fmt.width, path, n, left, sa, right, sb, mant, exp):
                raise RuntimeError(f"dot failed for {context}")
            if list(exp) != exponents or list(mant) != mantissas:
                raise RuntimeError(f"block mismatch for {context}")
            if reduce_exact(lib, mant, exp) != total:
                raise RuntimeError(f"reduction mismatch for {context}")
        vectors += 1
        blocks += count
    return vectors, blocks


def check_cancellation(lib):
    # The low bit must survive both a huge positive subtotal and a huge negative one.
    peak = (1 << 41) - 1
    for sign in (-1, 1):
        for e in range(-272, 253):
            m = (I64 * 5)(sign * peak, 1, -sign * peak, 13, -13)
            shifts = (I16 * 5)(252, e, 252, -272, -272)
            if reduce_exact(lib, m, shifts) != Q(2) ** e:
                raise RuntimeError(f"cancellation failed at exponent {e}")
    return 2 * 525


def main():
    lib = load()
    paths = [i for i in range(len(ISA)) if lib.mx_supported(i)]
    if 0 not in paths or 3 not in paths:
        raise RuntimeError("missing scalar or auto support")
    print("native paths", ", ".join(ISA[i] for i in paths))
    for fmt in (E2M1, E4M3):
        vectors, blocks = compare(lib, fmt, paths)
        print(f"{fmt.name} {vectors} vectors, {blocks} blocks per path, 0 mismatches")
    print("cancellation checks", check_cancellation(lib))


if __name__ == "__main__":
    main()
