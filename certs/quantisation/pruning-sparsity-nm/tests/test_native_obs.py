"""Feed scaled JSONL certificates to C without importing the Python solver."""

import ctypes as ct
import json
import math
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "build" / "libnm24.so"
I64 = ct.c_int64


def integer(value):
    if value.denominator != 1 or not -(1 << 63) <= value < (1 << 63):
        raise ValueError("not representable as int64")
    return int(value)


def clear(values):
    if any(type(v) not in (str, int) for v in values):
        raise ValueError("expected exact entries")
    entries = tuple(map(Fraction, values))
    scale = math.lcm(*(v.denominator for v in entries))
    return scale, [integer(v * scale) for v in entries]


def arguments(record):
    x, w, delta, pruned = (record[k] for k in ("x", "w", "delta", "pruned"))
    n = len(w)
    if not 1 <= n <= 8 or len(delta) != n or len(x) != n or any(len(r) != n for r in x):
        raise ValueError("invalid input shape")
    if (any(type(j) is not int or not 0 <= j < n for j in pruned)
            or sorted(set(pruned)) != pruned):
        raise ValueError("invalid pruning set")
    sx, matrix = clear([v for row in x for v in row])
    sv, vectors = clear(w + delta)
    multiplier = 2 * (sx * sv) ** 2
    energies = [integer(Fraction(record[k]) * multiplier) for k in ("loss", "naive", "gap")]
    return (n, sum(1 << j for j in pruned), (I64 * (n * n))(*matrix),
            (I64 * n)(*vectors[:n]), (I64 * n)(*vectors[n:]), *energies)


class NativeOBS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LIB.is_file():
            subprocess.run(["make", "build/libnm24.so"], cwd=ROOT, check=True)
        cls.check = ct.CDLL(str(LIB)).obs_check
        ptr = ct.POINTER(I64)
        cls.check.argtypes = [ct.c_size_t, ct.c_uint32, ptr, ptr, ptr, I64, I64, I64]
        cls.check.restype = ct.c_int

    def test_all_solutions(self):
        count = 0
        with (ROOT / "data" / "certificates.jsonl").open(encoding="ascii") as handle:
            for line in handle:
                record = json.loads(line)
                if record["kind"] == "obs":
                    args = arguments(record)
                    with self.subTest(case=record["case"], n=args[0], mask=args[1]):
                        self.assertEqual(self.check(*args), 1)
                    count += 1
        self.assertEqual(count, 96)

    def test_infeasible_or_nonstationary(self):
        x, w = (I64 * 4)(1, 1, 1, 0), (I64 * 2)(2, 3)
        self.assertEqual(self.check(2, 1, x, w, (I64 * 2)(-2, 2), 4, 8, 4), 1)
        # Every energy and gap below matches its own update.
        for d, best in [((0, 0), 0), ((-2, 0), 8), ((-2, -2), 20)]:
            self.assertEqual(self.check(2, 1, x, w, (I64 * 2)(*d), best, 8, 8 - best), 0)

    def test_singular_even_when_stationary(self):
        x = (I64 * 4)(1, 1, 2, 2)
        w, delta = (I64 * 2)(2, 3), (I64 * 2)(-2, 2)
        self.assertEqual(self.check(2, 1, x, w, delta, 0, 20, 20), 0)

    def test_invalid_arguments_and_forged_energies(self):
        args = [2, 1, (I64 * 4)(1, 1, 1, 0), (I64 * 2)(2, 3), (I64 * 2)(-2, 2), 4, 8, 4]
        for pos, bad in [(0, 0), (0, 9), (1, 4), (2, None), (3, None), (4, None),
                         (5, 5), (6, 7), (7, 0), (6, -(1 << 63)), (5, (1 << 63) - 1)]:
            with self.subTest(index=pos, value=bad):
                trial = args.copy()
                trial[pos] = bad
                self.assertEqual(self.check(*trial), 0)

    def test_bounds(self):
        one = I64 * 1
        for a in (100, -100):
            for v in (8192, -8192):
                cost = (a * v) ** 2
                self.assertEqual(self.check(1, 1, one(a), one(v), one(-v), cost, cost, 0), 1)
        for big in (-(1 << 63), (1 << 63) - 1, -8193, 8193):
            self.assertEqual(self.check(1, 0, one(1), one(big), one(0), 0, 0, 0), 0)
        for big in (101, -101):
            self.assertEqual(self.check(1, 0, one(big), one(0), one(0), 0, 0, 0), 0)
        for bad in (Fraction(3, 2), 1 << 63, -(1 << 63) - 1):
            with self.assertRaises(ValueError):
                integer(bad)


if __name__ == "__main__":
    unittest.main()
