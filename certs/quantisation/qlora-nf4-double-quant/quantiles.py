"""Rational enclosures for the standard normal quantiles behind NF4."""

from fractions import Fraction as F
from math import factorial


GRID = 1 << 32
OFFSET = F(9_677_083, 10_000_000) - F(1, 2)
TOLERANCE = F(1, 1 << 23)


def _atan_bounds(n):
    """Odd and even partial sums enclose arctan(1/n) for n > 1."""
    upper = sum(F((-1)**k, (2 * k + 1) * n**(2 * k + 1)) for k in range(13))
    return upper - F(1, 27 * n**27), upper


# Machin's identity gives pi = 16 atan(1/5) - 4 atan(1/239).
_lo5, _hi5 = _atan_bounds(5)
_lo239, _hi239 = _atan_bounds(239)
PI_LO = 16 * _lo5 - 4 * _hi239
PI_HI = 16 * _hi5 - 4 * _lo239

# Integral from 0 to x of exp(-t^2/2), with the factor x taken out.
# Successive absolute terms have ratio x^2(2k+1)/(2(k+1)(2k+3)) < 1
# on [0,2]. Stopping at k=23 gives a lower bound, k=24 an upper.
COEFFICIENTS = tuple(
    F((-1)**k, (2 * k + 1) * 2**k * factorial(k)) for k in range(25)
)


def _integral(tick, last):
    x = F(tick, GRID)
    square = x * x
    value = COEFFICIENTS[last]
    for k in reversed(range(last)):
        value = value * square + COEFFICIENTS[k]
    return value * x


def _targets():
    """Reflect negative levels and measure both tails from the median."""
    for i in range(16):
        if i != 7:
            yield i, abs(i - 7), 7 if i < 7 else 8


def generate(levels):
    """Locate candidate dyadic cells by bisection on a single polynomial."""
    rows = []
    for _, j, d in _targets():
        target = 2 * PI_LO * (OFFSET * j / d)**2
        lo, hi = 0, 2 * GRID
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _integral(mid, 24)**2 < target:
                lo = mid
            else:
                hi = mid
        rows.append([j, d, lo, hi])
    evidence = {"denominator": GRID, "brackets": rows}
    verify(evidence, levels)
    return evidence


def verify(evidence, levels):
    """Check each endpoint directly, including the common normaliser."""
    if (type(evidence) is not dict or set(evidence) != {"denominator", "brackets"}
            or type(evidence["denominator"]) is not int or evidence["denominator"] != GRID
            or type(evidence["brackets"]) is not list or len(evidence["brackets"]) != 15):
        raise ValueError("invalid normal quantile certificate")
    if (len(levels) != 16 or any(type(q) not in (int, F) for q in levels)
            or levels[7] != 0 or levels[0] != -1 or levels[-1] != 1):
        raise ValueError("invalid normalised codebook")

    rows = evidence["brackets"]
    for (i, j, d), row in zip(_targets(), rows):
        if (type(row) is not list or len(row) != 4 or any(type(v) is not int for v in row)
                or row[:2] != [j, d] or not 0 < row[2] < row[3] <= 2 * GRID
                or row[3] != row[2] + 1):
            raise ValueError(f"invalid quantile bracket at level {i}")
        # Phi(x) - 1/2 = integral(x) / sqrt(2*pi). Both sides are
        # positive here, so squaring preserves the strict comparisons.
        target = 2 * (OFFSET * j / d)**2
        left_upper = _integral(row[2], 24)
        right_lower = _integral(row[3], 23)
        if not (left_upper**2 < target * PI_LO and right_lower > 0
                and right_lower**2 > target * PI_HI):
            raise ValueError(f"quantile outside bracket at level {i}")

    _, _, outer_lo, outer_hi = rows[-1]
    for (i, _, _), (_, _, lo, hi) in zip(_targets(), rows):
        magnitude = -levels[i] if i < 7 else levels[i]
        if not (magnitude - TOLERANCE < F(lo, outer_hi)
                and F(hi, outer_lo) < magnitude + TOLERANCE):
            raise ValueError(f"normalised quantile error at level {i}")
