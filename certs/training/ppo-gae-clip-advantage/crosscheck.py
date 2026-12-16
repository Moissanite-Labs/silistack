"""Compare every native result with rational arithmetic, including vector tails."""

import ctypes as ct
from fractions import Fraction as Q
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from proofs.advantage import dual_clip, gae, ppo, td


def library():
    lib = ct.CDLL(str(ROOT / "build" / "librollout.so"))
    size, i32, ptr = ct.c_size_t, ct.c_int32, ct.POINTER(ct.c_int32)
    lib.supported.argtypes = []
    lib.supported.restype = ct.c_int
    if lib.supported() != 1:
        raise RuntimeError("the full comparison requires AVX2 and AVX-512F")
    lib.valid.argtypes = [size, size] + [i32] * 5 + [ptr] * 2
    lib.valid.restype = ct.c_int
    for suffix in ("scalar", "avx2", "avx512"):
        backwards = getattr(lib, "gae_" + suffix)
        backwards.argtypes = [size, size, i32, i32, ptr, ptr]
        backwards.restype = None
        objective = getattr(lib, "ppo_" + suffix)
        objective.argtypes = [size, i32, i32, i32] + [ptr] * 7
        objective.restype = None
    return lib


def integer(value):
    if value.denominator != 1 or not -(1 << 31) <= value.numerator < (1 << 31):
        raise ValueError(f"out of range or inexact conversion of {value}")
    return value.numerator


def batch(lib, n, steps, gamma, lam, scale, eps, cap):
    """Make trajectories on a rational lattice and rescale only at the ABI."""
    Array = ct.c_int32 * (n * steps)
    deltas, ratios = Array(), Array()
    p, q = (gamma * lam).as_integer_ratio()
    lo, hi = scale - eps, scale + eps
    cuts = [0, max(0, lo - 1), lo, lo + 1, scale, hi - 1, hi, hi + 1,
            cap - 1, cap, cap + 1, 5 * scale]
    unit = 2 * gamma.denominator
    ref = [[] for _ in range(6)]
    for i in range(n):
        # Include all-zero trajectories and non-zero terminal bootstraps.
        values = [Q((i + t * t) % 3 - 1, 2) if i % 37 else Q(0)
                  for t in range(steps + 1)]
        rewards = [Q((i * 13 + t * 17 + t * i) % 7 - 3, unit) if i % 37 else Q(0)
                   for t in range(steps)]
        d = td(rewards, values, gamma)
        for t, a in enumerate(gae(d, gamma, lam)):
            j = t * n + i
            deltas[j] = integer(unit * d[t])
            ratios[j] = cuts[(i + t * 7) % len(cuts)]
            r, e, c = Q(ratios[j], scale), Q(eps, scale), Q(cap, scale)
            factor = unit * q ** (steps - 1 - t)
            clip = ppo(r, a, e)
            # The strict improvement test is independent of the C sign branches.
            cut = clip < r * a
            corner = (a > 0 and r == 1 + e) or (a < 0 and r == 1 - e)
            row = (integer(factor * a), integer(factor * scale * clip),
                   integer(factor * scale * dual_clip(r, a, e, c)),
                   int(abs(r - 1) > e), int(cut), int(a != 0 and not cut and not corner))
            for column, value in zip(ref, row):
                column.append(value)
    if lib.valid(n, steps, p, q, scale, eps, cap, deltas, ratios) != 1:
        raise ValueError(f"unexpectedly rejected batch {n}, {steps}, {p}/{q}")
    labels = ("GAE", "PPO", "dual", "outside", "clipped", "active")
    for suffix in ("scalar", "avx2", "avx512"):
        out = [Array() for _ in labels]
        getattr(lib, "gae_" + suffix)(n, steps, p, q, deltas, out[0])
        getattr(lib, "ppo_" + suffix)(n * steps, scale, eps, cap, ratios, *out)
        for label, actual, expected in zip(labels, out, ref):
            for i in range(n):
                for t in range(steps):
                    got, want = actual[t * n + i], expected[i * steps + t]
                    if got != want:
                        raise ValueError(f"{suffix} {label} trajectory {i}, t={t}: {got} != {want}")


def main():
    lib = library()
    cases = [
        (1, 1, Q(0), Q(1), 10, 0, 20),
        (7, 5, Q(1), Q(0), 11, 10, 12),
        (8, 3, Q(1), Q(1), 13, 3, 14),
        (15, 4, Q(1, 2), Q(1), 5, 1, 7),
        (16, 8, Q(1), Q(1, 2), 17, 0, 34),
        (17, 3, Q(1, 3), Q(1, 3), 10, 3, 15),
        (1031, 8, Q(3, 4), Q(1), 100, 20, 300),
        (1037, 6, Q(3, 5), Q(2, 3), 64, 16, 128),
        (1039, 9, Q(2, 3), Q(3, 4), 25, 5, 26),
        (1041, 12, Q(1), Q(1), 1000, 0, 1500),
    ]
    for case in cases:
        batch(lib, *case)
    trajectories = sum(case[0] for case in cases)
    samples = sum(case[0] * case[1] for case in cases)
    print(f"Fraction vs all three kernels: {trajectories} trajectories, "
          f"{samples} samples, {samples * 6 * 3} equal integers")


if __name__ == "__main__":
    main()
