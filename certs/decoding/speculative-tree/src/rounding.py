"""Exact round-to-nearest, ties-to-even for small nonnegative values."""

from fractions import Fraction


def rounded(x, precision):
    """Both formats use an eight-bit exponent. Include the hidden leading bit."""
    if type(precision) is not int or precision not in (8, 24):
        raise ValueError("precision must be 8 or 24")
    if type(x) not in (int, Fraction) or not 0 <= x <= 2:
        raise ValueError("only the interval [0, 2] is modeled")
    n, d = x.numerator, x.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        e -= n < (d << e)
    else:
        e -= (n << -e) < d
    scale = 1 << (precision - 1 - max(e, -126))
    units, remainder = divmod(n * scale, d)
    if 2 * remainder > d or (2 * remainder == d and units % 2):
        units += 1
    return Fraction(units, scale)


def drift(precision):
    """Naively accumulate ten equal overlap terms in the working format."""
    x = rounded(Fraction(1, 10), precision)
    total = Fraction(0)
    for _ in range(10):
        total = rounded(total + x, precision)
    if total <= 1:
        raise ArithmeticError("expected the rounded sum to exceed unity")
    return {"component": str(x), "beta": str(total), "complement": str(1 - total)}
