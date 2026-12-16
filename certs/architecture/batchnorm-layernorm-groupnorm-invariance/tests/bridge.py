"""Read each C evidence field as a rational and check it against the inputs."""

import ctypes as ct
from fractions import Fraction as F
from pathlib import Path


LAYER, GROUP, BATCH, RMS = range(4)
MAX_N = 1024
CASES = (
    # One shift links the two cancellation witnesses, both of variance 11/16.
    (LAYER, [101, 103, 102, 103], 1, 9900, 1),
    (BATCH, [7, 3], 3, -11, 1),
    (LAYER, [11, 17, 9, 3], 2, -20, 1),
    (GROUP, [1, -3, 5, -7] * 4 + [9], 4, 13, 1),
    (GROUP, [6, -5, 0, 2] * 4 + [1], 2, -4, 1),
    (RMS, [0, -3, 4, 5] * 8, 4, 0, 1),
    (RMS, [-3] * 16, 2, 0, 1),
    (LAYER, [-3] * 16, 2, 1, 0),
    (RMS, [0] * 16, 1, 0, 0),
    (BATCH, [-32767, 32767] * (MAX_N // 2), 1, 0, 1),
)


class Moments(ct.Structure):
    _fields_ = [(name, ct.c_int64) for name in ("sum", "energy", "population", "corrected")]


class Evidence(ct.Structure):
    _fields_ = [("input", Moments), ("image", Moments),
                ("residual", (ct.c_int32 * MAX_N) * 2)]


def check_block(xs, moments, residuals, rms, label):
    n = len(xs)
    mean = F(sum(xs), n)
    power = F(sum(x * x for x in xs), n)
    centred = [x - mean for x in xs]
    scatter = sum(d * d for d in centred)
    denominator = n * n * (n - 1)
    actual = (F(moments.sum, n), F(moments.energy, n),
              F(moments.population, denominator), F(moments.corrected, denominator))
    if actual != (mean, power, scatter / n, scatter / (n - 1)):
        raise ValueError(f"{label} moments disagree")
    if residuals[:n] != [n * d for d in centred]:
        raise ValueError(f"{label} residuals disagree")

    # z |z| retains the sign even when the standard deviation is irrational.
    axis = xs if rms else centred
    scale2 = power if rms else scatter / n
    expected = [F(x * abs(x), scale2) for x in axis]
    raw = [d + (moments.sum if rms else 0) for d in residuals[:n]]
    energy = n * moments.energy if rms else F(moments.population, n - 1)
    observed = [F(r * abs(r), energy) for r in raw]
    if observed != expected:
        raise ValueError(f"{label} signed squares disagree")
    return observed


def check(path):
    library = ct.CDLL(str(path))
    vector = ct.POINTER(ct.c_int32)
    for name in ("scalar", "avx2", "avx512f"):
        kernel = getattr(library, name)
        kernel.argtypes = [ct.c_int, ct.c_size_t, ct.c_int, ct.c_int,
                           vector, vector, ct.POINTER(Evidence)]
        kernel.restype = ct.c_int
        for index, (family, xs, gain, shift, valid) in enumerate(CASES, 1):
            label = f"{name} case {index}"
            ys = [gain * x + shift for x in xs]
            block = ct.c_int32 * len(xs)
            out = Evidence()
            result = kernel(family, len(xs), gain, shift, block(*xs), block(*ys), ct.byref(out))
            if result != valid:
                raise ValueError(f"{label} unexpected return value {result}")
            if valid:
                before = check_block(xs, out.input, out.residual[0], family == RMS, label)
                after = check_block(ys, out.image, out.residual[1], family == RMS, label)
                if before != after:
                    raise ValueError(f"{label} failed invariance")
    print(f"Fraction cross-check passed for {len(CASES)} blocks on all three kernels")


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1] / ".build" / "kernels.so")
