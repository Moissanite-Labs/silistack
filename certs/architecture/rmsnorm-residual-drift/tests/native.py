"""Differential tests for every usable kernel with a standalone integer oracle."""

import ctypes as ct
from collections import Counter
from fractions import Fraction
import json
from math import lcm
from pathlib import Path
import subprocess

I32, I64 = ct.c_int32, ct.c_int64
P32, P64 = ct.POINTER(I32), ct.POINTER(I64)
Size, U32 = ct.c_size_t, ct.c_uint32
ISAS = ("scalar", "AVX2", "AVX-512F", "auto")
OK, INVALID, RANGE, UNSUPPORTED, INEXACT, MISMATCH = range(0, -6, -1)
LIMIT = 32768
ROOT = Path(__file__).resolve().parents[1]


def library():
    path = ROOT / "build" / "libnorm.so"
    if not path.exists():
        subprocess.run(["make", "-s", "build/libnorm.so"], cwd=ROOT, check=True)
    lib = ct.CDLL(str(path))
    lib.ns_supported.argtypes = [ct.c_int]
    lib.ns_stats.argtypes = [ct.c_int, P32, Size, Size, P64]
    lib.ns_rms.argtypes = [ct.c_int, P32, Size, U32, U32, U32, U32]
    lib.ns_prepare.argtypes = [P32, P32, P32, P32, Size, Size, Size, P32, P32]
    lib.ns_project.argtypes = [ct.c_int, P32, P32, Size, Size, Size, P64]
    return lib


def vector(values):
    return (I32 * len(values))(*values)


class Output:
    """Place sentinel words immediately before and after the output."""

    def __init__(self, dtype, expected):
        self.expected = expected
        self.buffer = (dtype * (len(expected) + 2))()
        ct.memset(self.buffer, 0xA5, ct.sizeof(self.buffer))
        self.marker = self.buffer[0]
        self.ptr = ct.cast(ct.byref(self.buffer, ct.sizeof(dtype)), ct.POINTER(dtype))

    def verify(self, label):
        if self.buffer[0] != self.marker or self.buffer[-1] != self.marker:
            raise RuntimeError(f"{label} overwrote a sentinel")
        actual = self.buffer[1:-1]
        if actual != self.expected:
            for i, (got, want) in enumerate(zip(actual, self.expected)):
                if got != want:
                    raise RuntimeError(f"{label} result[{i}] = {got}, expected {want}")


def check(counts, function, status, *args):
    got = function(*args)
    if got != status:
        raise RuntimeError(f"{function.__name__} returned {got}, expected {status}")
    counts[function.__name__] += 1


def moments(row):
    n, total = len(row), sum(row)
    shifted = [v - row[0] for v in row]
    # Direct centering, with the common denominator n cleared before squaring.
    var_numerator = Fraction(sum((n * v - total) ** 2 for v in row), n)
    return [total, sum(v * v for v in row), sum(shifted),
            sum(v * v for v in shifted), var_numerator]


def matrix_case(lib, paths, counts, x, w, gamma, scales):
    dim = len(gamma)
    batch, outputs = len(x) // dim, len(w) // dim
    stats, dots = [], []
    for start in range(0, len(x), dim):
        row = x[start:start + dim]
        stats.extend(moments(row))
        # Evaluate the original network. No division or scale factor appears here.
        for base in range(0, len(w), dim):
            dots.append(sum(v * gamma[i] * w[base + i] for i, v in enumerate(row)))

    xm = Output(I32, [v // scales[i % dim] for i, v in enumerate(x)])
    wm = Output(I32, [v * gamma[i % dim] * scales[i % dim] for i, v in enumerate(w)])
    buffers = [vector(values) for values in (x, w, gamma, scales)]
    check(counts, lib.ns_prepare, OK, *buffers, batch, dim, outputs, xm.ptr, wm.ptr)
    xm.verify("migrated activations")
    wm.verify("folded weights")
    for isa in paths:
        label = f"{ISAS[isa]} {batch}x{dim}x{outputs}"
        out = Output(I64, stats)
        check(counts, lib.ns_stats, OK, isa, buffers[0], batch, dim, out.ptr)
        out.verify(f"{label} moments")
        out = Output(I64, dots)
        check(counts, lib.ns_project, OK, isa, xm.ptr, wm.ptr, batch, dim, outputs, out.ptr)
        out.verify(f"{label} projection")
        xm.verify(label)
        wm.verify(label)
    for actual, expected in zip(buffers, (x, w, gamma, scales)):
        if actual[:] != expected:
            raise RuntimeError("kernel changed an input")
    return len(x) + len(w) + len(paths) * (len(stats) + len(dots))


def matrices(lib, paths, counts):
    elements = 0
    widths = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127,
              128, 129, 255, 256, 257, 511, 512, 513, 768, 1023, 1024, 1025,
              2048, 3072, 4096, 4097, 8192, 16384, LIMIT]
    for j, dim in enumerate(widths):
        batch, outputs = (1, 3, 8)[j % 3], (5, 1, 2, 7)[j % 4]
        scales = [1 + (i * 3 + j) % 8 for i in range(dim)]
        gamma = [(100, -3, 0, 7, -1)[i % 5] for i in range(dim)]
        x = [((i * 2999 + j * 179) % 8191 - 4095) * scales[i % dim]
             for i in range(batch * dim)]
        w = [(i * 41 + i // dim + j) % 63 - 31 for i in range(outputs * dim)]
        elements += matrix_case(lib, paths, counts, x, w, gamma, scales)

    # Worst-case intermediate products, zero variance, a displaced first lane,
    # a large common offset with unit jitter, and pure folding or migration.
    ones = [1] * LIMIT
    high, low = [LIMIT] * LIMIT, [-LIMIT] * LIMIT
    alternating = [LIMIT, -LIMIT] * (LIMIT // 2)
    elements += matrix_case(lib, paths, counts, high + low + alternating + [LIMIT] + low[1:],
                            high + low + alternating, ones, ones)
    elements += matrix_case(lib, paths, counts, [10001, 9999] * 512, [-5] * 1024,
                            [100] + [1] * 1023, [1] * 1024)
    elements += matrix_case(lib, paths, counts, [0, LIMIT, -LIMIT], [-1, 1], [1], [LIMIT])
    return elements


def rms_cases(lib, isa, counts):
    maximum = 2**32 - 1
    cases = [
        ([0], 0, 1, 1, 1),
        ([0] * 8, 4, 9, 2, 3),
        ([1, -7] * 8, 0, 1, 5, 1),
        ([0, 0, 0, -1], 0, 1, 1, 2),
        ([0, -2], 0, 1, 7, 5),
        ([3, -3] * 17, 16, 1, 5, 1),
        ([0, 0, 0, 1], 7, 36, 2, 3),
        ([0] * 24 + [17], 0, 65535, 17, 5),
        ([0] * 17, 65535, 65535, maximum, maximum),
        ([-LIMIT] * LIMIT, 0, 65535, LIMIT * 131071, 131071),
        ([LIMIT] * LIMIT, 65535, 1, maximum, maximum),
    ]
    for row, num, den, p, q in cases:
        square = Fraction(sum(v * v for v in row), len(row)) + Fraction(num, den)
        data = vector(row)
        for claim in (p, p + 1 if p < maximum else p - 1):
            status = OK if Fraction(claim, q) ** 2 == square else MISMATCH
            check(counts, lib.ns_rms, status, isa, data, len(row), num, den, claim, q)


def invalid_cases(lib, paths, counts):
    row, out = vector([1] * 17), (I64 * 5)()
    xm, wm = (I32 * 17)(), (I32 * 17)()
    prepare = [row, row, row, row, 1, 17, 1, xm, wm]
    for function, args, pointers, sizes in (
        (lib.ns_prepare, prepare, (0, 1, 2, 3, 7, 8), (4, 5, 6)),
        (lib.ns_stats, [0, row, 1, 17, out], (1, 4), (2, 3)),
        (lib.ns_project, [0, row, row, 1, 17, 1, out], (1, 2, 6), (3, 4, 5)),
        (lib.ns_rms, [0, row, 17, 0, 1, 1, 1], (1,), (2,)),
    ):
        for index in pointers:
            check(counts, function, INVALID, *args[:index], None, *args[index + 1:])
        for index in sizes:
            for invalid in (0, LIMIT + 1, Size(-1).value):
                check(counts, function, RANGE, *args[:index], invalid, *args[index + 1:])

    for isa in sorted(set(range(4)).difference(paths) | {99}):
        check(counts, lib.ns_stats, UNSUPPORTED, isa, row, 1, 17, out)
        check(counts, lib.ns_rms, UNSUPPORTED, isa, row, 17, 0, 1, 1, 1)
        check(counts, lib.ns_project, UNSUPPORTED, isa, row, row, 1, 17, 1, out)

    for isa in paths:
        for params in ((0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)):
            check(counts, lib.ns_rms, INVALID, isa, row, 17, *params)
        for params in ((65536, 1), (0, 65536)):
            check(counts, lib.ns_rms, RANGE, isa, row, 17, *params, 1, 1)

    # Each lane can independently cause a range failure, including the tail.
    for i in range(17):
        bad = vector([1] * 17)
        bad[i] = -LIMIT - 1 if i % 2 else LIMIT + 1
        for isa in paths:
            check(counts, lib.ns_stats, RANGE, isa, bad, 1, 17, out)
            check(counts, lib.ns_rms, RANGE, isa, bad, 17, 0, 1, 1, 1)
            check(counts, lib.ns_project, RANGE, isa, bad, row, 1, 17, 1, out)
            check(counts, lib.ns_project, RANGE, isa, row, bad, 1, 17, 1, out)

    for index, value, status in (
        (0, -32769, RANGE), (1, 32769, RANGE), (2, -(2**31), RANGE),
        (3, 32769, RANGE), (3, 0, INVALID), (3, -1, INVALID), (3, 2, INEXACT),
    ):
        args = prepare.copy()
        args[index] = vector([1] * 16 + [value])
        check(counts, lib.ns_prepare, status, *args)
    check(counts, lib.ns_prepare, RANGE, vector([LIMIT]), vector([LIMIT]),
          vector([LIMIT]), vector([LIMIT]), 1, 1, 1, xm, wm)


def integer_row(values, dim):
    """Check shape and value before converting certificate inputs to C."""
    row = list(values)
    if len(row) != dim or not 1 <= dim <= LIMIT:
        raise ValueError("invalid witness dimension")
    if any(v.denominator != 1 or abs(v) > LIMIT for v in row):
        raise ValueError("witness outside integer kernel domain")
    return [int(v) for v in row]


def replay_invariance(lib, paths, counts, record):
    x = list(map(Fraction, record["x"]))
    mean = sum(x, Fraction(0)) / len(x)
    # Mean = 3t. Multiplication by 5/t clears both centered and raw inputs.
    factor = 15 / mean
    epsilon = Fraction(record["epsilon"]) * factor**2
    for name, origin in (("rms", 0), ("layer", mean)):
        row = vector(integer_row(((v - origin) * factor for v in x), len(x)))
        for field, eps in (("scale", Fraction(0)), ("damped_scale", epsilon)):
            claim = Fraction(record[name][field]) * factor
            p, q = claim.numerator, claim.denominator
            if not (0 <= eps.numerator <= 65535 and eps.denominator <= 65535
                    and 0 < p < 2**32 - 1 and q < 2**32):
                raise ValueError("invalid rational scale or epsilon")
            for isa in paths:
                args = (isa, row, len(x), eps.numerator, eps.denominator)
                check(counts, lib.ns_rms, OK, *args, p, q)
                check(counts, lib.ns_rms, MISMATCH, *args, p + 1, q)
    return 0


def replay_attention(lib, paths, counts, record):
    dim = len(record["q"])
    heads = []
    for key in ("q", "k"):
        scale = Fraction(record[f"{key}_rms"])
        row = integer_row((Fraction(v) / scale for v in record[key]), dim)
        if scale <= 0 or any(abs(v) != 1 for v in row):
            raise ValueError("expected a head of unit magnitudes")
        heads.append(vector(row))
    for isa in paths:
        out = Output(I64, [Fraction(record["dot"])])
        check(counts, lib.ns_project, OK, isa, *heads, 1, dim, 1, out.ptr)
        out.verify(record["id"])
        squared = Fraction(out.ptr[0]**2, dim)
        if squared != Fraction(record["logit_squared"]) or squared > dim:
            raise RuntimeError("incorrect squared attention logit")
    return len(paths)


def replay_outlier(lib, paths, counts, record):
    dim = len(record["x"])
    x = integer_row(map(Fraction, record["x"]), dim)
    gamma = integer_row(map(Fraction, record["gamma"]), dim)

    # The common denominator of W divides the hidden width.
    def weights(key):
        if len(record[key]) != 2:
            raise ValueError("expected two projection rows")
        return [v for row in record[key]
                for v in integer_row((dim * Fraction(w) for w in row), dim)]

    y = integer_row((dim * Fraction(v) for v in record["output"]), 2)
    xm, wm = Output(I32, x), Output(I32, weights("folded"))
    check(counts, lib.ns_prepare, OK, vector(x), vector(weights("w")), vector(gamma),
          vector([1] * dim), 1, dim, 2, xm.ptr, wm.ptr)
    xm.verify("outlier activations")
    wm.verify("outlier weights")
    for isa in paths:
        out = Output(I64, y)
        check(counts, lib.ns_project, OK, isa, xm.ptr, wm.ptr, 1, dim, 2, out.ptr)
        out.verify(record["id"])
    return 3 * dim + 2 * len(paths)


def replay_smooth(lib, paths, counts, record):
    # Clear a separate denominator per token to stay within the input bounds.
    scales = list(map(Fraction, record["scales"]))
    dim = len(scales)
    batch = len(record["x"])
    if batch != 3 or len(record["output"]) != batch:
        raise ValueError("unexpected migration batch")
    s = vector(integer_row(scales, dim))
    factors = [lcm(*(Fraction(v).denominator for v in row)) for row in record["x"]]

    def activations(key):
        return [v for row, f in zip(record[key], factors, strict=True)
                for v in integer_row((f * Fraction(x) for x in row), dim)]

    def weights(key):
        columns = tuple(zip(*record[key], strict=True))
        if len(columns) != 2:
            raise ValueError("unexpected output width")
        return [v for row in columns for v in integer_row((dim * Fraction(w) for w in row), dim)]

    y = [dim * f * Fraction(y) for row, f in zip(record["output"], factors, strict=True)
         for y in row]
    if len(y) != batch * 2:
        raise ValueError("invalid migration result shape")
    xm, wm = Output(I32, activations("migrated_x")), Output(I32, weights("migrated_w"))
    check(counts, lib.ns_prepare, OK, vector(activations("x")), vector(weights("w")),
          vector([1] * dim), s, batch, dim, 2, xm.ptr, wm.ptr)
    xm.verify("migration input")
    wm.verify("migration weights")
    for isa in paths:
        out = Output(I64, y)
        check(counts, lib.ns_project, OK, isa, xm.ptr, wm.ptr, batch, dim, 2, out.ptr)
        out.verify(record["id"])
    return (batch + 2) * dim + len(paths) * len(y)


def replay_fold(lib, paths, counts, record):
    # Each row of dP is integral. Right multiplication by dP subtracts
    # the row mean after clearing the denominator d.
    gamma = list(map(Fraction, record["gamma"]))
    d = len(gamma)
    if d not in (4, 8):
        raise ValueError("invalid folding width")
    f = lcm(*(v.denominator for v in gamma))
    g = vector(integer_row((f * v for v in gamma), d))
    ones = vector([1] * d)
    centered = vector([d * (i == j) - 1 for i in range(d) for j in range(d)])

    def matrix(name, scale):
        if len(record[name]) != d:
            raise ValueError("invalid weight shape")
        return [v for row in record[name]
                for v in integer_row((scale * Fraction(x) for x in row), d)]

    w = vector(matrix("w", d))
    xm, wd = Output(I32, [1] * d), Output(I32, matrix("wd", d * f))
    check(counts, lib.ns_prepare, OK, ones, w, g, ones, 1, d, d, xm.ptr, wd.ptr)
    xm.verify("unit scales")
    wd.verify("gain fold")
    for isa in paths:
        out = Output(I64, matrix("wdp", d * d * f))
        check(counts, lib.ns_project, OK, isa, wd.ptr, centered, d, d, d, out.ptr)
        out.verify("post-centering gain")
        # Right-multiply W by PD by passing its transpose as kernel weights.
        dp = vector([centered[i] * g[i // d] for i in range(d * d)])
        out = Output(I64, matrix("wpd", d * d * f))
        check(counts, lib.ns_project, OK, isa, w, dp, d, d, d, out.ptr)
        out.verify("pre-centering gain")
    return d + d * d + len(paths) * 2 * d * d


def replay(lib, paths, counts):
    handlers = {"invariance": replay_invariance, "attention": replay_attention,
                "outlier": replay_outlier, "smooth": replay_smooth, "fold": replay_fold}
    seen = Counter()
    elements = 0
    with (ROOT / "data" / "certificates.jsonl").open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            kind = record["kind"]
            if kind in handlers:
                elements += handlers[kind](lib, paths, counts, record)
                seen[kind] += 1
    if seen != {"invariance": 12, "attention": 30, "outlier": 6, "smooth": 4, "fold": 4}:
        raise RuntimeError("incomplete native replay")
    return sum(seen.values()), elements


def main():
    lib = library()
    paths = [isa for isa in range(4) if lib.ns_supported(isa)]
    if 0 not in paths or 3 not in paths or lib.ns_supported(99):
        raise RuntimeError("invalid dispatch capabilities")
    counts = Counter()
    elements = matrices(lib, paths, counts)
    for isa in paths:
        rms_cases(lib, isa, counts)
    invalid_cases(lib, paths, counts)
    records, replay_elements = replay(lib, paths, counts)
    names = ",".join(ISAS[isa] for isa in paths)
    totals = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"native paths={names} calls={sum(counts.values())} {totals} "
          f"records={records} elements={elements + replay_elements} mismatches=0")


if __name__ == "__main__":
    main()
