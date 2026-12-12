"""Check integer, dense and spectral updates on every available implementation."""

import ctypes as ct
from fractions import Fraction
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certs import fixed, polar, sign


class FixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = fixed.load_library()
        cls.modes = [k for k in range(len(fixed.MODES)) if cls.lib.cert_supported(k)]

    def compare(self, kernel, *args, expected=None):
        if expected is None:
            expected = getattr(fixed, kernel)(*args)
        for isa in self.modes:
            with self.subTest(kernel=kernel, isa=fixed.MODES[isa]):
                call = fixed.prepare(self.lib, isa, kernel, *args)
                call()
                self.assertEqual(call.result(), expected)

    def test_dispatch(self):
        self.assertIn(0, self.modes)
        self.assertIn(3, self.modes)
        x = (ct.c_int32 * 1)(32)
        for isa in (-1, 1, 2, 4):
            if isa not in self.modes:
                self.assertEqual(self.lib.cert_supported(isa), 0)
                self.assertEqual(self.lib.cert_spectral(isa, 1, x, x), 1)
                self.assertEqual(x[0], 32)

    def test_spectral_whole_domain(self):
        # Every valid Q10 value, negatives in both lane parities and a scalar tail.
        self.compare("spectral", list(range(-32768, 32769)))

    def test_fraction_agreement(self):
        # Cross-check both implementations against the exact matrix polynomial
        # and the exact sign interpolation before final quantization.
        stream = random.Random(116)
        scale = 1024

        def encode(value):
            q = scale * value
            return int(q + (Fraction(1, 2) if q >= 0 else -Fraction(1, 2)))

        def decode(values):
            return tuple(Fraction(x, scale) for x in values)

        x = [stream.randint(-371, 371) for _ in range(16 * 17)]
        rows = tuple(decode(x[i:i + 17]) for i in range(0, len(x), 17))
        expected = [encode(v) for row in polar.CUBIC.apply(rows) for v in row]
        self.assertEqual(fixed.matrix(16, 17, x), expected)
        self.compare("matrix", 16, 17, x, expected=expected)
        params = x[:33]
        m = x[33:66]
        g = x[66:99]
        args = (params, m, g, 7, 905, 991)
        step = sign.descent((1,) * len(params), decode(params), decode(m),
                            *decode(args[3:]), estimate=decode(g))
        expected = ([p - 7*d for p, d in zip(params, step.direction, strict=True)],
                    list(map(encode, step.momentum)))
        self.assertEqual(fixed.lion(*args), expected)
        self.compare("lion", *args, expected=expected)

    def test_rounding(self):
        for n in range(-130, 131):
            for d in range(1, 18):
                q = Fraction(n, d)
                expected = int(q + (Fraction(1, 2) if q >= 0 else -Fraction(1, 2)))
                self.assertEqual(fixed.nearest(n, d), expected)
        # ±1/2 momentum ulps and tiny nonzero direction scores.
        self.compare("lion", [5] * 33, [1, -1, 0] * 11, [0] * 33, 10, 1, 512,
                     expected=([-5, 15, 5] * 11, [1, -1, 0] * 11))

    def test_vector_lengths(self):
        stream = random.Random(193)
        for n in (*range(1, 35), 63, 64, 65, 255, 257, 1009, 16385):
            self.compare("spectral", [stream.randint(-32768, 32768) for _ in range(n)])
            w, m, g = [[stream.randint(-(1 << 20), 1 << 20) for _ in range(n)] for _ in range(3)]
            for eta, b1, b2 in [(3, 0, 0), (0, 1024, 1024), (1 << 20, 921, 1014), (1, 512, 1)]:
                self.compare("lion", w, m, g, eta, b1, b2)

    def test_lion_boundaries(self):
        edge = 1 << 20
        triple = [-edge, edge, 0] * 13
        opposites = [edge, -edge, 0] * 13
        self.compare("lion", triple, triple, opposites, edge, 512, 1024,
                     expected=(triple, triple))
        self.compare("lion", triple, triple, opposites, edge, 0, 0,
                     expected=([2 * v for v in triple], opposites))

    def test_matrix_shapes(self):
        stream = random.Random(331)
        for rows, cols in [(1, 1), (1, 17), (23, 1), (7, 8), (8, 7), (9, 8),
                           (15, 16), (16, 17), (17, 16), (19, 23), (32, 32),
                           (33, 35), (63, 29), (256, 3), (2, 256)]:
            x = [stream.randint(-2048, 2048) for _ in range(rows * cols)]
            self.compare("matrix", rows, cols, x)

    def test_matrix_limit(self):
        # Each Gram entry is 2^30. Test the largest accumulators of both signs.
        for sign in (-1, 1):
            value = sign * 2048
            n = 256 * 256
            self.compare("matrix", 256, 256, [value] * n,
                         expected=[sign * (3072 - (1 << 28))] * n)

    def test_failure_atomicity(self):
        for isa in self.modes:
            for bad in (-(1 << 31), -1_048_577, 1_048_577, (1 << 31) - 1):
                for i in (0, 15, 16, 32):
                    x = [1] * 33
                    x[i] = bad
                    ok = [1] * 33
                    for kernel, args in [("spectral", (x,)), ("matrix", (3, 11, x)),
                                         ("lion", (x, ok, ok, 1, 1, 1)),
                                         ("lion", (ok, x, ok, 1, 1, 1)),
                                         ("lion", (ok, ok, x, 1, 1, 1))]:
                        call = fixed.prepare(self.lib, isa, kernel, *args)
                        before = call.result()
                        with self.assertRaisesRegex(ValueError, "status 3"):
                            call()
                        self.assertEqual(call.result(), before)

    def test_invalid_arguments(self):
        x = [1]
        for isa in self.modes:
            for args in [(-1, 0, 0), (1 << 21, 1, 1), (0, -1, 0), (0, 1025, 0),
                         (0, 0, -1), (0, 0, 1025)]:
                with self.assertRaisesRegex(ValueError, "status 3"):
                    fixed.prepare(self.lib, isa, "lion", x, x, x, *args)()
            with self.assertRaisesRegex(ValueError, "status 2"):
                fixed.prepare(self.lib, isa, "matrix", 257, 1, [0] * 257)()
            self.assertEqual(self.lib.cert_spectral(isa, 1, None, None), 2)
            for kernel, args in [("spectral", ([32769],)), ("matrix", (1, 1, [-2049])),
                                 ("lion", (x, x, [1 << 21], 1, 1, 1))]:
                with self.assertRaisesRegex(ValueError, "status 3"):
                    fixed.prepare(self.lib, isa, kernel, *args)()
        for kernel, args in [("spectral", ([1 << 32],)), ("matrix", (1, 2, x)),
                             ("lion", (x, [], x, 1, 1, 1))]:
            with self.assertRaises(ValueError):
                fixed.prepare(self.lib, 0, kernel, *args)


if __name__ == "__main__":
    unittest.main()
