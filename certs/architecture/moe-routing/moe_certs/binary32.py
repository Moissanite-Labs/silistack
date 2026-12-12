"""An integer model of finite binary32 input conversion and biased top-k."""

from dataclasses import dataclass
from fractions import Fraction

from .routing import top_k


def _power(n):
    return Fraction(1 << n) if n >= 0 else Fraction(1, 1 << -n)


def encode(x):
    """Nearest-even bits, preserving the sign of underflow from below zero."""
    if type(x) not in (int, Fraction):
        raise ValueError("expected a rational operand")
    sign = int(x < 0) << 31
    x = abs(Fraction(x))
    if not x:
        return 0
    exp = x.numerator.bit_length() - x.denominator.bit_length()
    exp -= x < _power(exp)
    if exp > 127:
        raise ValueError("binary32 overflow")
    exp = max(-126, exp)
    # The subnormal and first normal binades share the same spacing.
    scaled = x / _power(exp - 23)
    q, r = divmod(scaled.numerator, scaled.denominator)
    if 2 * r > scaled.denominator or (2 * r == scaled.denominator and q % 2):
        q += 1
    # A carry from the significand increments the exponent field.
    word = ((exp + 126) << 23) + q
    if word >= 255 << 23:
        raise ValueError("binary32 overflow")
    return word | sign


def decode(word):
    """Read a finite bit pattern as a rational, identifying both zeros."""
    if type(word) is not int or not 0 <= word < 1 << 32:
        raise ValueError("expected a 32-bit word")
    exp, fraction = divmod(word & 0x7fffffff, 1 << 23)
    if exp == 255:
        raise ValueError("nonfinite operand")
    mantissa = fraction + ((1 << 23) if exp else 0)
    return (-1 if word >> 31 else 1) * mantissa * _power(max(1, exp) - 150)


def rounded(x):
    return decode(encode(x))


@dataclass(frozen=True)
class Stability:
    exact: tuple
    machine: tuple
    gap: Fraction | None
    max_error: Fraction
    protected: bool


def stability(row, bias, k):
    """Compare ordered IDs and give a sufficient test for set stability."""
    exact = top_k((row,), k, bias)[0]
    true = tuple(Fraction(s) + b for s, b in zip(row, bias, strict=True))
    approx = tuple(rounded(rounded(s) + rounded(b)) for s, b in zip(row, bias, strict=True))
    machine = top_k((approx,), k)[0]
    error = max(abs(x - y) for x, y in zip(true, approx, strict=True))
    order = sorted(true, reverse=True)
    gap = None if k == len(order) else order[k-1] - order[k]
    protected = gap is None or gap > 2 * error
    if protected and set(exact) != set(machine):
        raise ArithmeticError("violated rounding bound")
    return Stability(exact, machine, gap, error, protected)
