"""Compare every supported native path with two integer evaluations."""

import sys
import unittest
from ctypes import c_int8, c_int16, c_int32, c_int64
from fractions import Fraction as Q
from itertools import chain
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.certificates import certify
from src.exact import rational, scale
from src.native import (
    AUTO, INVALID, ISAS, MISMATCH, OK, RANGE, UNAVAILABLE, Problem, library, matvec,
)


def cases():
    for r in (4, 8, 16, 32):
        for i, n in enumerate((1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                               127, 128, 129)):
            yield Problem.sample(1 + (i * 13 + r) % 37, n, r, r * 1000 + n)
    for r in (1, 3, 5, 7, 9, 15, 17, 31, 33):
        for n in (17, 32, 65):
            yield Problem.sample(11, n, r, r * 1000 + n)
    yield Problem.sample(67, 257, 32, 1234)
    yield Problem.sample(131, 511, 8, 5678)

    # Large same-sign partial sums cross the signed 32-bit boundary many times.
    n = 8201
    yield Problem([[-128] * n, [127] * n], [[-32768] * n, [32767] * n],
                  [[-262143, 262143], [262143, -262143]], [-32768] * n)
    # Near the conservative int64 limit, with both signs of B and a nonzero base.
    yield Problem([[-128] * 4, [127] * 4], [[-32768] * 4],
                  [[-2**31], [2**31 - 1]], [-32768] * 3 + [-32767])
    # The most negative B value must survive SIMD lanes as well as the tail.
    yield Problem([[127] * 67], [[-3] * 67] * 33, [[-2**31] * 33], [-32768] * 67)
    yield Problem([[-128] * 127], [[-32768] * 127] * 33, [[2**18] * 33], [-32768] * 127)
    yield Problem([[1] * 65], [[3] * 65] * 8, [[1, -1] * 4], [32767] * 65)
    yield Problem([[127] * 17], [[-32768] * 17], [[-2**31]], [0] * 17)
    yield Problem([[-128] * 33], [[0] * 33], [[-2**31]], [-32768] * 33)
    yield Problem([[0]], [[0]], [[0]], [0])


def checked_words(values):
    if any(not -(2**63) <= v < 2**63 for v in values):
        raise ValueError("oracle exceeds int64")
    return (c_int64 * len(values))(*values)


class NativeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = library()
        cls.paths = [k for k in range(AUTO + 1) if cls.lib.lora_available(k)]

    def compare(self, problem):
        m, n, r, w, a, b, x = problem.pack()
        expected = problem.fused()
        if n == 17 and r in (4, 8, 16, 32):
            # Interpret the same integer buffers as a common fixed-point grid.
            # scale(W) = scale(B) * scale(A), scale(y) = scale(W) * scale(x).
            record = certify("lora", w=scale(Q(1, 32), problem.w),
                             a=scale(Q(1, 4), problem.a), b=scale(Q(1, 8), problem.b),
                             x=[Q(v, 16) for v in problem.x])
            exact = [rational(row[0]) for row in record["claims"]["merged"]]
            self.assertEqual(exact, [Q(v, 512) for v in expected])
        merged = problem.merged()
        self.assertEqual(matvec(merged, problem.x), expected)
        target = checked_words(expected)
        intermediate = checked_words(matvec(problem.a, problem.x))
        matrix = checked_words(list(chain.from_iterable(merged)))
        dense = checked_words([~v for v in matrix])
        self.assertEqual(self.lib.lora_merge(m, n, r, w, a, b, dense), OK)
        self.assertEqual(bytes(dense), bytes(matrix))
        self.assertEqual(self.lib.lora_verify(m, n, r, w, a, b, x, target), OK)
        wrong = checked_words(expected)
        wrong[-1] ^= 1
        self.assertEqual(self.lib.lora_verify(m, n, r, w, a, b, x, wrong), MISMATCH)

        for isa in self.paths:
            with self.subTest(isa=isa):
                y = checked_words([~v for v in expected])
                scratch = checked_words([~v for v in intermediate])
                status = self.lib.lora_fused(isa, m, n, r, w, a, b, x, y, scratch)
                self.assertEqual(status, OK)
                self.assertEqual(bytes(scratch), bytes(intermediate))
                self.assertEqual(bytes(y), bytes(target))
                y = checked_words([~v for v in expected])
                self.assertEqual(self.lib.lora_dense(isa, m, n, dense, x, y), OK)
                self.assertEqual(bytes(y), bytes(target))

    def test_bitwise_agreement(self):
        count = outputs = 0
        for i, problem in enumerate(cases()):
            with self.subTest(case=i, m=len(problem.w), n=len(problem.x), r=len(problem.a)):
                self.compare(problem)
            count += 1
            outputs += len(problem.w)
        self.assertEqual((count, outputs), (105, 1820))
        names = [ISAS[k] if k != AUTO else "auto" for k in self.paths]
        print(f"native cases={count} output_words_per_path={outputs} paths={','.join(names)}")

    def test_dispatch(self):
        self.assertIn(0, self.paths)
        self.assertIn(AUTO, self.paths)
        m, n, r, w, a, b, x = Problem.sample(1, 1, 1, 42).pack()
        dense, y, scratch = c_int64(), c_int64(), c_int64()
        for isa in (-1, 0, 1, 2, 3, 4, 99):
            if isa in self.paths:
                continue
            self.assertEqual(self.lib.lora_available(isa), 0)
            self.assertEqual(self.lib.lora_fused(isa, m, n, r, w, a, b, x, y, scratch),
                             UNAVAILABLE)
            self.assertEqual(self.lib.lora_dense(isa, m, n, dense, x, y), UNAVAILABLE)

    def test_invalid_arguments(self):
        m, n, r, w, a, b, x = Problem.sample(1, 1, 1, 7).pack()
        dense, y, scratch = c_int64(), c_int64(), c_int64()
        calls = [
            (self.lib.lora_merge, [m, n, r, w, a, b, dense], 0, 3),
            (self.lib.lora_verify, [m, n, r, w, a, b, x, y], 0, 3),
            (self.lib.lora_fused, [0, m, n, r, w, a, b, x, y, scratch], 1, 4),
            (self.lib.lora_dense, [0, m, n, dense, x, y], 1, 3),
        ]
        for function, args, first, end in calls:
            for i in range(first, len(args)):
                for value in ((0, 2**31) if i < end else (None,)):
                    with self.subTest(call=function.__name__, index=i, value=value):
                        bad = args.copy()
                        bad[i] = value
                        self.assertEqual(function(*bad), INVALID)
        # Individual dimensions fit, but the matrix byte counts do not.
        huge = 2**31 - 1
        self.assertEqual(self.lib.lora_dense(0, huge, huge, dense, x, y), INVALID)
        self.assertEqual(self.lib.lora_merge(huge, huge, 1, w, a, b, dense), INVALID)
        self.assertEqual(self.lib.lora_fused(0, huge, 1, huge, w, a, b, x, y, scratch),
                         INVALID)

    def test_factor_overflow(self):
        # The bound for W + BA alone exceeds INT64_MAX, even with zero x.
        r = 2**17
        a = (c_int16 * r)(*([-32768] * r))
        b = (c_int32 * r)(*([-2**31] * r))
        w, x, y = c_int8(), c_int16(), c_int64()
        self.assertEqual(self.lib.lora_merge(1, 1, r, w, a, b, y), RANGE)
        self.assertEqual(self.lib.lora_verify(1, 1, r, w, a, b, x, y), RANGE)
        for isa in self.paths:
            status = self.lib.lora_fused(isa, 1, 1, r, w, a, b, x, y, (c_int64 * r)())
            self.assertEqual(status, RANGE)

    def test_inference_overflow(self):
        case = Problem([[0] * 4], [[-32768] * 4], [[-2**31]], [-32768] * 4)
        m, n, r, w, a, b, x = case.pack()
        dense, y, scratch = (c_int64 * n)(), c_int64(), c_int64()
        self.assertEqual(self.lib.lora_merge(m, n, r, w, a, b, dense), OK)
        self.assertEqual(self.lib.lora_verify(m, n, r, w, a, b, x, y), RANGE)
        for isa in self.paths:
            self.assertEqual(self.lib.lora_fused(isa, m, n, r, w, a, b, x, y, scratch), RANGE)
            self.assertEqual(self.lib.lora_dense(isa, m, n, dense, x, y), RANGE)

    def test_dense_endpoints(self):
        for isa in self.paths:
            for n, lane in ((1, 0), (16, 7), (17, 16)):
                for value, scale, status in ((2**63 - 1, -1, OK), (-(2**63), -1, RANGE),
                                             (2**63 - 1, 2, RANGE), (-(2**63), 0, OK)):
                    y = c_int64(17)
                    matrix, x = (c_int64 * n)(), (c_int16 * n)()
                    matrix[lane], x[lane] = value, scale
                    code = self.lib.lora_dense(isa, 1, n, matrix, x, y)
                    self.assertEqual(code, status)
                    if code == OK:
                        self.assertEqual(y.value, value * scale)

    def test_binding_rejects_truncation(self):
        for case in (Problem([[128]], [[1]], [[1]], [1]),
                     Problem([[1]], [[1]], [[2**31]], [1]),
                     Problem([[1]], [[1, 1]], [[1]], [1]),
                     Problem([[1]], [[1]], [[1]], [1.0]),
                     Problem([], [], [], [])):
            with self.assertRaises(ValueError):
                case.pack()


if __name__ == "__main__":
    unittest.main()
