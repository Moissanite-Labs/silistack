"""Exact finite lattices, rounding and packed microscaling blocks."""

from bisect import bisect_left
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property


def rational(x: int | Fraction) -> Fraction:
    """Disallow implicit conversions from binary floats and text."""
    if type(x) not in (int, Fraction):
        raise TypeError("expected int or Fraction")
    return Fraction(x)


def dyadic(m: int, e: int) -> Fraction:
    return Fraction(m << max(e, 0), 1 << max(-e, 0))


@dataclass(frozen=True)
class Format:
    name: str
    ebits: int
    mbits: int
    bias: int

    @property
    def sign(self) -> int:
        return 1 << (self.ebits + self.mbits) if self.mbits else 0

    @property
    def width(self) -> int:
        return self.ebits + self.mbits + bool(self.sign)

    def parts(self, code: int) -> tuple[str, int, int]:
        """Return class, signed significand and exponent. Specials have no value."""
        if type(code) is not int or not 0 <= code < 1 << self.width:
            raise ValueError("invalid code")
        if not self.sign:
            if code == 255:
                return "nan", 0, 0
            return "normal", 1, code - self.bias

        mag = code & (self.sign - 1)
        unit = 1 << self.mbits
        field, tail = divmod(mag, unit)
        if self.name == "E4M3" and mag == 127:
            return "nan", 0, 0
        if self.name == "E5M2" and field == 31:
            return ("inf" if tail == 0 else "nan"), 0, 0
        if mag == 0:
            return "zero", 0, 0
        sign = -1 if code & self.sign else 1
        if field == 0:
            return "subnormal", sign * tail, 1 - self.bias - self.mbits
        return "normal", sign * (unit + tail), field - self.bias - self.mbits

    def decode(self, code: int) -> Fraction:
        kind, m, e = self.parts(code)
        if kind in ("inf", "nan"):
            raise ValueError(f"{self.name} code {code} is {kind}")
        return dyadic(m, e)

    @cached_property
    def values(self) -> tuple[Fraction, ...]:
        """Nonnegative finite values indexed by magnitude code."""
        return tuple(self.decode(i) for i in range(self.sign or 256)
                     if self.parts(i)[0] not in ("inf", "nan"))

    def sr(self, x: int | Fraction) -> tuple[int, int, Fraction]:
        """Return nearer-to-zero code, farther code and probability of the latter."""
        x = rational(x)
        if not self.sign and x < 0:
            raise ValueError("negative scale")
        y = abs(x)
        v = self.values
        hi = bisect_left(v, y)
        if hi == len(v) or y < v[0]:
            raise ValueError("unbiased rounding impossible outside finite hull")
        mask = self.sign if x < 0 else 0
        if v[hi] == y:
            return mask | hi, mask | hi, Fraction(0)
        lo = hi - 1
        probability = (y - v[lo]) / (v[hi] - v[lo])
        return mask | lo, mask | hi, probability

    def sample(self, x: int | Fraction, randbelow: Callable[[int], int]) -> int:
        """Sample SR using a supplied uniform integer draw on [0, denominator)."""
        lo, hi, p = self.sr(x)
        if lo == hi:
            return lo
        draw = randbelow(p.denominator)
        if type(draw) is not int or not 0 <= draw < p.denominator:
            raise ValueError("invalid uniform draw")
        return hi if draw < p.numerator else lo

    def rne(self, x: int | Fraction, *, saturate: bool = True) -> int:
        """Round by distance. At midpoints choose the even low code bit."""
        x = rational(x)
        if not self.sign and x < 0:
            raise ValueError("negative scale")
        v = self.values
        mask = self.sign if x < 0 else 0
        if abs(x) > v[-1]:
            last = len(v) - 1
            if saturate:
                return mask | last
            if self.name not in ("E4M3", "E5M2"):
                raise OverflowError("no overflow encoding")
            # Extend the last binade by one step before classifying overflow.
            threshold = v[-1] + (v[-1] - v[-2]) / 2
            up = abs(x) > threshold or (abs(x) == threshold and last & 1)
            return mask | (last + int(up))
        if x < v[0] and not self.sign:
            return 0
        lo, hi, p = self.sr(x)
        if 2 * p == 1:
            return hi if lo & 1 else lo
        return hi if 2 * p > 1 else lo


E2M1 = Format("E2M1", 2, 1, 1)
E2M3 = Format("E2M3", 2, 3, 1)
E3M2 = Format("E3M2", 3, 2, 3)
E4M3 = Format("E4M3", 4, 3, 7)
E5M2 = Format("E5M2", 5, 2, 15)
E8M0 = Format("E8M0", 8, 0, 127)
FORMATS = E2M1, E2M3, E3M2, E4M3, E5M2, E8M0


def floor_log2(x: Fraction) -> int:
    if x <= 0:
        raise ValueError("logarithm requires a positive argument")
    candidate = x.numerator.bit_length() - x.denominator.bit_length()
    return candidate - (x < dyadic(1, candidate))


@dataclass(frozen=True)
class BlockFormat:
    """One scale byte followed by consecutive little-endian element bits."""

    name: str
    element: Format
    scale: Format
    size: int

    def scale_code(self, peak: int | Fraction, policy: str = "cover") -> int:
        peak = rational(peak)
        if peak < 0:
            raise ValueError("negative block maximum")
        if policy == "ocp" and self.scale == E8M0:
            if not peak:
                return self.scale.bias
            shift = floor_log2(peak) - floor_log2(self.element.values[-1])
            return min(254, max(0, shift + self.scale.bias))
        if policy != "cover":
            raise ValueError("unsupported scaling policy")
        if not peak:
            return self.scale.rne(1)
        code = bisect_left(self.scale.values, peak / self.element.values[-1])
        if code == len(self.scale.values):
            raise OverflowError("no scale can cover the block")
        return code

    def factor(self, scale_code: int) -> Fraction:
        scale = self.scale.decode(scale_code)
        if scale <= 0:
            raise ValueError("scale must be positive and finite")
        return scale

    def encode(self, xs: Iterable[int | Fraction], *, policy: str = "cover",
               scale_code: int | None = None) -> bytes:
        """An explicit scale fixes the grid and permits saturating conversion."""
        xs = tuple(map(rational, xs))
        if len(xs) != self.size:
            raise ValueError("incorrect block length")
        if scale_code is None:
            scale_code = self.scale_code(max(map(abs, xs)), policy)
        elif policy != "cover":
            raise ValueError("explicit scale conflicts with policy")
        scale = self.factor(scale_code)
        width = self.element.width
        word = sum(self.element.rne(x / scale) << (width * i)
                   for i, x in enumerate(xs))
        return bytes([scale_code]) + word.to_bytes(self.size * width // 8, "little")

    def decode(self, block: bytes) -> tuple[Fraction, ...]:
        width = self.element.width
        if type(block) is not bytes or len(block) != 1 + self.size * width // 8:
            raise ValueError("invalid packed block")
        scale = self.factor(block[0])
        word = int.from_bytes(block[1:], "little")
        mask = (1 << width) - 1
        return tuple(scale * self.element.decode((word >> (width * i)) & mask)
                     for i in range(self.size))


MXFP4 = BlockFormat("MXFP4", E2M1, E8M0, 32)
MXFP6_E2M3 = BlockFormat("MXFP6-E2M3", E2M3, E8M0, 32)
MXFP6_E3M2 = BlockFormat("MXFP6-E3M2", E3M2, E8M0, 32)
MXFP8_E4M3 = BlockFormat("MXFP8-E4M3", E4M3, E8M0, 32)
MXFP8_E5M2 = BlockFormat("MXFP8-E5M2", E5M2, E8M0, 32)
NVFP4 = BlockFormat("NVFP4", E2M1, E4M3, 16)
BLOCKS = MXFP4, MXFP6_E2M3, MXFP6_E3M2, MXFP8_E4M3, MXFP8_E5M2, NVFP4


def hadamard(xs: Iterable[int | Fraction]) -> tuple[Fraction, ...]:
    """Sylvester transform H in natural order. Its inverse is H / n."""
    work = list(map(rational, xs))
    n = len(work)
    if not n or n & (n - 1):
        raise ValueError("expected a power-of-two length")
    step = 1
    while step < n:
        for start in range(0, n, 2 * step):
            for i in range(start, start + step):
                a, b = work[i], work[i + step]
                work[i], work[i + step] = a + b, a - b
        step *= 2
    return tuple(work)
