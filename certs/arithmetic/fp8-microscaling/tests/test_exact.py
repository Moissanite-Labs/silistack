"""Exhaustive boundaries and independent checks of the analytical witnesses."""

import sys
import unittest
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from certify import bounds, smoothing
from microscale import (BLOCKS, FORMATS, E2M1, E2M3, E3M2, E4M3, E5M2, E8M0,
                        MXFP4, MXFP8_E4M3, MXFP8_E5M2, NVFP4, dyadic, floor_log2,
                        hadamard)


class Lattices(unittest.TestCase):
    def test_counts(self):
        for fmt, counts in zip(FORMATS, (
            (2, 2, 12, 0, 0), (2, 14, 48, 0, 0), (2, 6, 56, 0, 0),
            (2, 14, 238, 0, 2), (2, 6, 240, 2, 6), (0, 0, 255, 0, 1)
        ), strict=True):
            kinds = Counter(fmt.parts(c)[0] for c in range(1 << fmt.width))
            self.assertEqual(tuple(kinds[k] for k in ("zero", "subnormal", "normal",
                                                      "inf", "nan")), counts)
            self.assertEqual(list(fmt.values), sorted(set(fmt.values)))

    def test_extrema(self):
        self.assertEqual(E2M1.values, tuple(Q(i, 2) for i in (0, 1, 2, 3, 4, 6, 8, 12)))
        for fmt, minimum, maximum in (
            (E2M3, Q(1, 8), Q(15, 2)), (E3M2, Q(1, 16), 28),
            (E4M3, Q(1, 512), 448), (E5M2, Q(1, 65536), 57344),
        ):
            self.assertEqual((fmt.values[1], fmt.values[-1]), (minimum, maximum))
        self.assertEqual(E8M0.values, tuple(Q(2) ** i for i in range(-127, 128)))

    def test_signed_zero(self):
        for fmt in FORMATS[:-1]:
            self.assertEqual(fmt.decode(fmt.sign), 0)
            self.assertEqual(fmt.rne(0), 0)
            self.assertEqual(fmt.rne(-fmt.values[1] / 2), fmt.sign)
            self.assertEqual(fmt.sr(-fmt.values[1] / 3), (fmt.sign, fmt.sign + 1, Q(1, 3)))

    def test_all_codes(self):
        for fmt in FORMATS:
            for c in range(1 << fmt.width):
                kind, _, _ = fmt.parts(c)
                if kind in ("nan", "inf"):
                    self.assertRaises(ValueError, fmt.decode, c)
                else:
                    x = fmt.decode(c)
                    canonical = c if x else 0
                    self.assertEqual(fmt.rne(x), canonical)
                    self.assertEqual(fmt.sr(x), (canonical, canonical, 0))

    def test_every_interval(self):
        # Straddle every midpoint with rational offsets far below binary64 resolution.
        offset = Q(1, 10**70 + 33)
        for fmt in FORMATS:
            for mask in ((0, fmt.sign) if fmt.sign else (0,)):
                for i in range(len(fmt.values) - 1):
                    lo, hi = mask + i, mask + i + 1
                    a, b = fmt.decode(lo), fmt.decode(hi)
                    for p, nearest in ((Q(1, 2) - offset, lo), (Q(1, 2) + offset, hi),
                                       (Q(1, 2), lo + lo % 2), (Q(13, 47), lo)):
                        x = a + (b - a) * p
                        self.assertEqual(fmt.rne(x), nearest)
                        left, right, chance = fmt.sr(x)
                        self.assertEqual((left, right, chance), (lo, hi, p))
                        self.assertEqual((1 - chance) * a + chance * b, x)

    def test_sampling(self):
        for fmt in FORMATS:
            for mask in ((0, fmt.sign) if fmt.sign else (0,)):
                a, b = fmt.decode(mask), fmt.decode(mask + 1)
                x = (34 * a + 13 * b) / 47
                draws = iter(range(47))

                def randbelow(denominator):
                    self.assertEqual(denominator, 47)
                    return next(draws)

                values = [fmt.decode(fmt.sample(x, randbelow)) for _ in range(47)]
                self.assertEqual(values.count(b), 13)
                self.assertEqual(sum(values) / 47, x)
                self.assertEqual(fmt.sample(b, randbelow), mask + 1)
                self.assertRaises(ValueError, fmt.sample, x, lambda d: d)

    def test_outside_hull(self):
        for fmt in FORMATS:
            for sign in ((1, -1) if fmt.sign else (1,)):
                peak = sign * fmt.values[-1]
                self.assertRaises(ValueError, fmt.sr, 2 * peak)
                self.assertEqual(fmt.decode(fmt.rne(2 * peak)), peak)
        self.assertRaises(ValueError, E8M0.sr, 0)
        self.assertRaises(ValueError, E8M0.rne, -1)
        self.assertEqual(E8M0.rne(0), 0)

    def test_overflow_transitions(self):
        tiny = Q(1, 10**50)
        for sign, mask in ((1, 0), (-1, 128)):
            for fmt, x, last in ((E4M3, 464, 126), (E5M2, 61440, 123)):
                self.assertEqual(fmt.rne(sign * (x - tiny), saturate=False), mask + last)
                self.assertEqual(fmt.rne(sign * x, saturate=False), mask + last + last % 2)
                self.assertEqual(fmt.rne(sign * (x + tiny), saturate=False), mask + last + 1)
                self.assertEqual(fmt.rne(sign * (x + tiny)), mask + last)
        self.assertRaises(OverflowError, E2M1.rne, 7, saturate=False)

    def test_invalid_inputs(self):
        for fmt in FORMATS:
            for bad in (-1, 1 << fmt.width, False, Q(2), "1"):
                self.assertRaises(ValueError, fmt.decode, bad)
            for bad in (True, 1.5, "3/4", None):
                self.assertRaises(TypeError, fmt.sr, bad)
                self.assertRaises(TypeError, fmt.rne, bad)

    def test_double_rounding(self):
        x = Q(81, 64)
        self.assertEqual(E2M1.rne(x), 3)
        self.assertEqual(E2M1.rne(E4M3.decode(E4M3.rne(x))), 2)
        self.assertEqual(E2M1.rne(-x), 11)
        self.assertEqual(E2M1.rne(E4M3.decode(E4M3.rne(-x))), 10)


class Blocks(unittest.TestCase):
    def test_every_positive_scale_transition(self):
        for spec in BLOCKS:
            vmax = spec.element.values[-1]
            scales = spec.scale.values
            for code, s in enumerate(scales):
                if s > 0:
                    self.assertEqual(spec.scale_code(s * vmax), code)
                    if code + 1 < len(scales):
                        self.assertEqual(spec.scale_code((s + scales[code + 1]) * vmax / 2),
                                         code + 1)
            self.assertRaises(OverflowError, spec.scale_code, scales[-1] * vmax + 1)

    def test_zero_blocks(self):
        for spec in BLOCKS:
            data = spec.encode([0] * spec.size)
            self.assertEqual(spec.factor(data[0]), 1)
            self.assertFalse(any(data[1:]))
            self.assertEqual(spec.decode(data), (0,) * spec.size)

    def test_packing(self):
        for spec in BLOCKS:
            fmt = spec.element
            codes = [c for c in range(1 << fmt.width)
                     if fmt.parts(c)[0] not in ("nan", "inf") and c != fmt.sign]
            for start in range(0, len(codes), spec.size):
                lanes = (codes * (1 + spec.size))[start:start + spec.size]
                xs = tuple(fmt.decode(c) for c in lanes)
                packed = spec.encode(xs, scale_code=spec.scale.rne(1))
                bits = "".join(f"{c:0{fmt.width}b}" for c in reversed(lanes))
                self.assertEqual(int.from_bytes(packed[1:], "little"), int(bits, 2))
                self.assertEqual(spec.decode(packed), xs)

    def test_bad_blocks(self):
        for spec in BLOCKS:
            zeros = [0] * spec.size
            packed = spec.encode(zeros)
            self.assertRaises(ValueError, spec.decode, packed[:-1])
            self.assertRaises(ValueError, spec.decode, packed + b"\0")
            self.assertRaises(ValueError, spec.encode, zeros[:-1])
            self.assertRaises(ValueError, spec.encode, zeros, scale_code=255)
            self.assertRaises(ValueError, spec.scale_code, -1)
            self.assertRaises(ValueError, spec.scale_code, 0, "unknown")
            self.assertRaises(ValueError, spec.encode, zeros, scale_code=1, policy="ocp")
        for code in (0, 127, 128, 129, 255):
            self.assertRaises(ValueError, NVFP4.decode, bytes([code]) + bytes(8))
        self.assertRaises(ValueError, NVFP4.scale_code, 2, "ocp")
        for spec, code in ((MXFP8_E4M3, 127), (MXFP8_E5M2, 124), (MXFP8_E5M2, 255)):
            self.assertRaises(ValueError, spec.decode, bytes([127, code]) + bytes(31))

    def test_log2(self):
        for n in range(-140, 140):
            value = dyadic(1, n)
            self.assertEqual(floor_log2(value), n)
            self.assertEqual(floor_log2(value * (1 - Q(1, 10**80))), n - 1)
        self.assertRaises(ValueError, floor_log2, Q(0))

    def test_reference_scaling_and_clipping(self):
        for spec in BLOCKS[:-1]:
            self.assertEqual(spec.scale_code(0, "ocp"), 127)
            self.assertEqual(spec.scale_code(dyadic(1, -200), "ocp"), 0)
            self.assertEqual(spec.scale_code(dyadic(1, 200), "ocp"), 254)
            for e in range(-127, 128):
                self.assertEqual(spec.scale_code(spec.element.values[-1] * dyadic(1, e),
                                                 "ocp"), 127 + e)
        data = MXFP4.encode([7] * 32, policy="ocp")
        self.assertEqual(data, bytes([127] + [119] * 16))
        self.assertEqual(MXFP4.decode(data), (6,) * 32)

    def test_sharp_error(self):
        for spec in (MXFP4, NVFP4):
            for scale in (Q(1, 2), Q(1), Q(2)):
                for normal, x, absolute, relative in (
                    (True, 5, 1, Q(1, 5)), (False, Q(1, 4), Q(1, 4), 1)
                ):
                    limits = bounds(E2M1, normal)
                    self.assertEqual((limits["absolute"], limits["relative"]),
                                     (absolute, relative))
                    xs = [6 * scale] + [x * scale] * (spec.size - 1)
                    error = abs(spec.decode(spec.encode(xs))[1] - xs[1])
                    self.assertEqual(error, absolute * scale)
                    self.assertEqual(error / xs[1], relative)

    def test_adaptive_order_reversal(self):
        for e in range(-127, 127):
            s = dyadic(1, e)
            a = MXFP4.encode([6 * s] + [3 * s / 8] * 31)
            b = MXFP4.encode([49 * s / 8] + [7 * s / 16] * 31)
            self.assertEqual(b[0], a[0] + 1)
            self.assertEqual(MXFP4.decode(a)[1:], (s / 2,) * 31)
            self.assertEqual(MXFP4.decode(b)[1:], (0,) * 31)


class Transform(unittest.TestCase):
    def test_basis(self):
        for j in range(32):
            col = tuple(int(i == j) for i in range(32))
            hx = hadamard(col)
            self.assertEqual(hx, tuple((-1) ** (i & j).bit_count() for i in range(32)))
            self.assertEqual(hadamard(hx), tuple(32 * x for x in col))
        for n in (0, 3, 31, 33):
            self.assertRaises(ValueError, hadamard, [1] * n)

    def test_spike(self):
        case = smoothing(5, Q(0))
        self.assertEqual((case["lost"], case["raw_sse"], case["inverse_sse"]), (0, 1, 1))
        self.assertEqual(case["transformed_energy_variance"], 0)
        self.assertEqual(smoothing(5, Q(0), Q(3, 16))["ratio"], 9)

    def test_small_tails(self):
        case = smoothing(6, Q(2, 31))
        self.assertEqual(case["lost"], 31)
        self.assertEqual(case["raw_sse"], Q(4, 31))
        self.assertEqual(case["inverse_sse"], Q(1, 248))
        self.assertEqual(case["ratio"], 32)
        self.assertLess(case["transformed_energy_variance"], case["raw_energy_variance"])


if __name__ == "__main__":
    unittest.main()
