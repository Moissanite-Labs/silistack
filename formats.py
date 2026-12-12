"""Finite binary formats as rationals. No host floating-point operations."""

from fractions import Fraction as F


def value(word):
    """Decode a finite binary32 word. The caller retains the sign of zero."""
    if not 0 <= word < (1 << 32):
        raise ValueError("binary32 word")
    exponent, fraction = divmod(word & 0x7fffffff, 1 << 23)
    if exponent == 255:
        raise ValueError("non-finite binary32")
    significand = fraction + ((1 << 23) if exponent else 0)
    return (-1 if word >> 31 else 1) * significand * F(2) ** (max(1, exponent) - 150)


def binary32(x):
    """Round a rational to nearest, ties to even. Reject overflow."""
    sign = (1 << 31) if x < 0 else 0
    n, d = abs(x.numerator), x.denominator
    if n == 0:
        return 0
    # Find floor(log2(n/d)) and clamp the spacing at the subnormal step.
    e = n.bit_length() - d.bit_length()
    if (n << max(-e, 0)) < (d << max(e, 0)):
        e -= 1
    e = max(e, -126)
    n <<= max(23 - e, 0)
    d <<= max(e - 23, 0)
    q, r = divmod(n, d)
    q += int(2*r > d or (2*r == d and q % 2 == 1))
    # The implicit leading one contributes one exponent unit. A carry to
    # bit 24 advances the exponent once more, including across binades.
    bits = ((e + 126) << 23) + q
    if bits >= 0x7f800000:
        raise OverflowError("binary32")
    return sign | bits


def fp8(code):
    """Non-negative finite E4M3, in increasing code order."""
    if not 0 <= code <= 126:
        raise ValueError("scale code")
    exponent, trailing = divmod(code, 8)
    if not exponent:
        return F(trailing, 512)
    return (8 + trailing) * F(2) ** (exponent - 10)


# The published NF4 table and target probabilities are in functional.py:
# https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py#L774-L807
DECIMALS = """
-1 -0.6961928009986877 -0.5250730514526367 -0.39491748809814453
-0.28444138169288635 -0.18477343022823334 -0.09105003625154495 0
0.07958029955625534 0.16093020141124725 0.24611230194568634 0.33791524171829224
0.44070982933044434 0.5626170039176941 0.7229568362236023 1
""".split()
WORDS = tuple(binary32(F(x)) for x in DECIMALS)
LEVELS = tuple(map(value, WORDS))
