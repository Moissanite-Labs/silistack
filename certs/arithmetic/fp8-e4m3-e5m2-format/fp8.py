"""Exact FP8 arithmetic. No host floating-point operations or external tables."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Decoded:
    code: int
    kind: str
    value: Fraction | None
    m: int | None
    e: int | None


def rational(x):
    if type(x) not in (int, Fraction):
        raise TypeError("expected int or Fraction")
    return Fraction(x)


class Format:
    """Generate the nonnegative lattice by walking one spacing at a time."""

    def __init__(self, name, fraction_bits, grid_bits, last, infinity):
        self.name = name
        self.grid_bits = grid_bits
        self.last = last
        self.infinity = infinity
        self.width = 1 << fraction_bits
        self.points = []
        self.exponents = []
        x = Fraction(0)
        e = -grid_bits
        for i in range(last + 1):
            if i > self.width and i % self.width == 0:
                e += 1
            self.points.append(x)
            self.exponents.append(e)
            x += Fraction(2) ** e
        self._coefficients = tuple(int(q * (1 << grid_bits)) for q in self.points)
        # First unavailable magnitude on the unbounded-exponent lattice.
        self.boundary = (self.points[-1] + x) / 2

    def decode(self, code):
        if type(code) is not int or not 0 <= code <= 255:
            raise ValueError("expected one byte")
        i = code & 127
        sign = "-" if code >= 128 else "+"
        if i > self.last:
            kind = sign + "inf" if i == self.infinity else "NaN"
            return Decoded(code, kind, None, None, None)
        value = -self.points[i] if code >= 128 else self.points[i]
        e = self.exponents[i]
        m = value / (Fraction(2) ** e)
        if m.denominator != 1:
            raise ArithmeticError("non-integral significand")
        kind = "subnormal" if i < self.width else "normal"
        return Decoded(code, sign + "0" if i == 0 else kind, value, m.numerator, e)

    def encode(self, x, saturate=True):
        """RTNE. A Decoded input carries the zero sign or special class."""
        if type(saturate) is not bool:
            raise TypeError("saturate must be bool")
        if isinstance(x, Decoded):
            sign = x.code & 128
            if x.kind == "NaN":
                return sign | 127
            if x.value is None:
                return sign | (self.last if saturate else self.infinity or 127)
            if x.value == 0:
                return sign
            x = x.value
        q = rational(x)
        sign = 128 if q < 0 else 0
        q = abs(q)
        hi = bisect_left(self.points, q)
        if hi > self.last:
            overflow = q > self.boundary or (q == self.boundary and self.last & 1)
            if overflow and not saturate:
                return sign | (self.infinity or 127)
            return sign | self.last
        if hi == 0:
            return sign
        dl = q - self.points[hi - 1]
        dr = self.points[hi] - q
        if dl < dr or (dl == dr and hi & 1):
            hi -= 1
        return sign | hi

    def dot(self, a, b, other=None):
        """Exact finite dot using unbounded integers, including mixed formats."""
        other = self if other is None else other
        total = 0
        for left, right in zip(a, b, strict=True):
            total += self.coefficient(left) * other.coefficient(right)
        return Fraction(total, 1 << (self.grid_bits + other.grid_bits))

    def coefficient(self, code):
        if type(code) is not int or not 0 <= code <= 255 or (code & 127) > self.last:
            raise ValueError("dot requires finite byte operands")
        k = self._coefficients[code & 127]
        return -k if code >= 128 else k

    def quantize_blocks(self, values, size):
        """Partition in order. Return (scale, codes, reconstructed) per block."""
        if type(size) is not int or size < 1:
            raise ValueError("block size must be a positive integer")
        xs = [rational(x) for x in values]
        blocks = []
        for start in range(0, len(xs), size):
            block = xs[start:start + size]
            ratio = max(map(abs, block)) / self.points[-1]
            scale = Fraction(1)
            if ratio:
                exponent = ratio.numerator.bit_length() - ratio.denominator.bit_length()
                scale = Fraction(2) ** exponent
                if scale < ratio:
                    scale *= 2
            codes = [self.encode(x / scale) for x in block]
            restored = [self.decode(c).value * scale for c in codes]
            blocks.append((scale, codes, restored))
        return blocks


E4M3FN = Format("E4M3FN", 3, 9, 126, None)
E5M2 = Format("E5M2", 2, 16, 123, 124)
encode_e4m3fn = E4M3FN.encode
encode_e5m2 = E5M2.encode
decode_e4m3fn = E4M3FN.decode
decode_e5m2 = E5M2.decode
