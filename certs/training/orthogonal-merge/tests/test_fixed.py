"""Reference facts, cross-path comparisons and failures at the C boundary."""

import ctypes as ct
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fixed import INT_MAX, INT_MIN, SCALE, Native, apply, apply_vector, cayley_q30, fuse

DIMENSIONS = (*range(70), 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4097, 8193)


class IntegerTests(unittest.TestCase):
    def test_cayley(self):
        self.assertEqual(cayley_q30(0), (SCALE, 0))
        self.assertEqual(cayley_q30(1), (0, SCALE))
        self.assertEqual(cayley_q30(-1), (0, -SCALE))
        self.assertEqual(cayley_q30(Fraction(1, 2)), (644245094, 858993459))
        self.assertEqual(cayley_q30(-2), (-644245094, -858993459))
        self.assertEqual(cayley_q30(10**200), (-SCALE, 0))

    def test_half_ties_and_saturation(self):
        half = SCALE // 2
        self.assertEqual(apply(half, 0, 1, -1), (1, -1))
        self.assertEqual(apply(half - 1, 0, 1, -1), (0, 0))
        self.assertEqual(apply(half, half, 1, 1), (0, 1))
        self.assertEqual(fuse(half, half, -1, 1), (-1, 0))
        self.assertEqual(apply(SCALE, SCALE, INT_MAX, INT_MIN), (INT_MAX, -1))
        self.assertEqual(apply(SCALE, SCALE, INT_MIN, INT_MIN), (0, INT_MIN))
        self.assertEqual(apply(-SCALE, SCALE, INT_MIN, INT_MIN), (INT_MAX, 0))
        self.assertEqual(apply(SCALE, SCALE, INT_MIN, INT_MAX), (INT_MIN, -1))
        self.assertEqual(apply(-SCALE, -SCALE, INT_MIN, INT_MIN), (0, INT_MAX))
        self.assertEqual(fuse(SCALE, SCALE, SCALE, -SCALE), (SCALE, 0))
        self.assertEqual(fuse(SCALE, SCALE, -SCALE, SCALE), (-SCALE, 0))
        self.assertEqual(fuse(SCALE, SCALE, SCALE, SCALE), (0, SCALE))
        self.assertEqual(fuse(SCALE, SCALE, -SCALE, -SCALE), (0, -SCALE))

    def test_block_order_and_tail(self):
        self.assertEqual(apply_vector([], []), ())
        self.assertEqual(apply_vector([], [-7]), (-7,))
        blocks = [(SCALE, 0), (0, SCALE)]
        self.assertEqual(apply_vector(blocks, [15, -1, 13, 17, 8]), (15, -1, -17, 13, 8))

    def test_rounding_changes_composition(self):
        block = cayley_q30(Fraction(3, 25))
        self.assertEqual(apply(*fuse(*block, *block), 1, 1), (0, 1))
        self.assertEqual(apply(*block, *apply(*block, 1, 1)), (1, 1))

    def test_input_contract(self):
        for bad in (True, 2.5, "1/2"):
            with self.assertRaises(ValueError):
                cayley_q30(bad)
        for fn, args in [
            (apply, (True, 0, 0, 0)), (apply, (0, 0, INT_MIN - 1, 0)),
            (apply, (0, SCALE + 1, 0, 0)), (fuse, (0, 0, 0, -SCALE - 1)),
            (apply_vector, ([], [1, 2])), (apply_vector, ([], [INT_MAX + 1])),
        ]:
            with self.assertRaises(ValueError):
                fn(*args)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Native()
        cls.paths = (0, *cls.native.paths)
        lib = cls.native.lib
        cls.operations = ((lib.om_apply, lib.om_verify), (lib.om_fuse, lib.om_verify_fuse))

    def test_cayley_vectors_and_fusion(self):
        rng = random.Random(3721)

        def block():
            return cayley_q30(Fraction(rng.randint(-1024, 1024), rng.randint(1, 1024)))

        for dim in DIMENSIONS:
            left = [block() for _ in range(dim // 2)]
            right = [block() for _ in left]
            vector = [rng.randint(INT_MIN, INT_MAX) for _ in range(dim)]
            merged = tuple(fuse(*a, *b) for a, b in zip(left, right))
            expected = apply_vector(merged, vector)
            if dim % 2:
                self.assertEqual(expected[-1], vector[-1])
            for isa in self.paths:
                with self.subTest(dimension=dim, isa=isa):
                    actual = self.native.fuse(left, right, isa)
                    self.assertEqual(actual, merged)
                    self.assertEqual(self.native.apply_vector(actual, vector, isa), expected)

    def test_vector_lanes_and_tail(self):
        # Shift each tie or saturation case through the full SIMD width and tail.
        half = SCALE // 2
        cases = [
            (half - 1, 0, 1, -1), (half, 0, -1, 1), (half + 1, 0, 1, -1),
            (half, half, -1, 1), (0, -half, 3, -3),
            (SCALE, SCALE, -SCALE, SCALE), (SCALE, -SCALE, SCALE, SCALE),
            (SCALE, SCALE, INT_MIN, INT_MIN), (-SCALE, SCALE, INT_MIN, INT_MIN),
            (SCALE, SCALE, INT_MIN, INT_MAX), (SCALE, SCALE, INT_MAX, INT_MIN),
            (SCALE - 1, 1, INT_MAX, INT_MAX), (1, SCALE - 1, INT_MIN, INT_MIN),
        ]
        rows = cases * 4
        for isa in self.paths:
            for shift in range(len(cases)):
                rotated = rows[shift:shift + 35]
                blocks = [row[:2] for row in rotated]
                vector = [x for row in rotated for x in row[2:]]
                out = self.native.apply_vector(blocks, vector, isa)
                self.assertEqual(out, apply_vector(blocks, vector))
            coeffs = [row[:2] for row in cases[:7]] * 5
            rhs = [row[2:] for row in cases[:7]] * 5
            expected = tuple(fuse(*l, *r) for l, r in zip(coeffs, rhs))
            self.assertEqual(self.native.fuse(coeffs, rhs, isa), expected)

    def test_inverse_roundoff_clamped(self):
        c, s = cayley_q30(Fraction(1, 10))
        self.assertEqual(apply(c, s, c, -s), (SCALE + 1, 0))
        self.assertEqual(fuse(c, s, c, -s), (SCALE, 0))
        merged = self.native.fuse([(c, s)], [(c, -s)])
        self.assertEqual(merged, ((SCALE, 0),))
        self.assertEqual(self.native.apply_vector(merged, [1, 1]), (1, 1))

    def test_no_implicit_narrowing(self):
        for bad in (INT_MIN - 1, INT_MAX + 1, 1 << 32, 0.0, False):
            with self.assertRaises(ValueError):
                self.native.apply_vector([(SCALE, 0)], [bad, 0])
        with self.assertRaises(ValueError):
            self.native.fuse([], [(0, 0)])
        with self.assertRaises(ValueError):
            self.native.apply_vector([], [], isa=1 << 32)

    def test_c_dispatch_and_pointers(self):
        self.assertIn(1, self.native.paths)
        self.assertEqual(self.native.lib.om_available() & ~7, 0)
        nulls = [None] * 6
        unsupported = set([1, 2, 3, 4, 8, 0xffffffff]) - set(self.paths)
        for operation in self.operations:
            for fn in operation:
                for isa in unsupported:
                    self.assertEqual(fn(isa, 0, *nulls), -2)
                for isa in self.paths:
                    self.assertEqual(fn(isa, 0, *nulls), 0)
                    buffers = [(ct.c_int32 * 1)() for _ in range(6)]
                    self.assertEqual(fn(isa, ct.c_size_t(-1).value, *buffers), -1)
                    for i in range(6):
                        args = buffers.copy()
                        args[i] = None
                        self.assertEqual(fn(isa, 1, *args), -1)

    def test_invalid_coefficient_before_any_write(self):
        n = 33
        for columns, (kernel, verify) in zip((2, 4), self.operations):
            for isa in self.paths:
                buffers = [(ct.c_int32 * n)(*[73] * n) for _ in range(6)]
                for column in buffers[:columns]:
                    for pos in range(n):
                        for bad in (-SCALE - 1, SCALE + 1, INT_MIN, INT_MAX):
                            column[pos] = bad
                            self.assertEqual(kernel(isa, n, *buffers), -1)
                            self.assertEqual(verify(isa, n, *buffers), -1)
                        column[pos] = 73
                for out in buffers[4:]:
                    self.assertEqual(list(out), [73] * n)

    def test_offsets_and_guard_words(self):
        n = 31
        rng = random.Random(7235)
        rows = [[rng.randint(-SCALE, SCALE) for _ in range(4)] for _ in range(n)]
        for oracle, (kernel, verifier) in zip((apply, fuse), self.operations):
            expected = tuple(zip(*(oracle(*row) for row in rows)))
            for isa in self.paths:
                data = [*zip(*rows), [0] * n, [0] * n]
                buffers = [(ct.c_int32 * (n + 2))(53, *col, 79) for col in data]
                ptrs = [ct.cast(ct.byref(buf, ct.sizeof(ct.c_int32)),
                                ct.POINTER(ct.c_int32)) for buf in buffers]
                self.assertEqual(kernel(isa, n, *ptrs), 0)
                self.assertEqual(verifier(isa, n, *ptrs), 0)
                for col, buf in zip([*data[:4], *expected], buffers):
                    self.assertEqual(list(buf), [53, *col, 79])

    def test_verifier_rejects_each_changed_bit(self):
        n = 17
        for kernel, verify in self.operations:
            for isa in self.paths:
                buffers = [(ct.c_int32 * n)(*[k] * n)
                           for k in (SCALE // 2, -SCALE // 3, 5, -31, 0, 0)]
                self.assertEqual(kernel(isa, n, *buffers), 0)
                self.assertEqual(verify(isa, n, *buffers), 0)
                for out in buffers[4:]:
                    for pos in range(n):
                        saved = out[pos]
                        for bit in range(32):
                            out[pos] = saved ^ (1 << bit)
                            self.assertEqual(verify(isa, n, *buffers), -3)
                        out[pos] = saved


if __name__ == "__main__":
    unittest.main()
