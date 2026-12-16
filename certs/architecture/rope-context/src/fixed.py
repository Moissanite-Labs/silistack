"""Integer reference for a Q14 twiddle table and a rounded, fused score."""

from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import rope

UNIT = 1 << 14
# Cycle through nontrivial frequencies, a signed permutation, and the identity.
BANDS = (Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(1, 5), 1, 0)


def nearest(n, d):
    """Round an integer ratio to nearest, breaking ties away from zero."""
    if type(n) is not int or type(d) is not int or d <= 0:
        raise ValueError("expected integral numerator and positive denominator")
    whole, rem = divmod(abs(n), d)
    result = whole + (2 * rem >= d)
    return -result if n < 0 else result


@lru_cache(maxsize=128)
def _cycle(position):
    table = []
    for band in BANDS:
        c, s, denominator = rope.homogeneous(band, position)
        table.extend((nearest(c * UNIT, denominator), nearest(s * UNIT, denominator)))
    return tuple(table)


def table(d, position):
    if type(d) is not int or d % 2 or not 2 <= d <= 4096:
        raise ValueError("invalid dimension")
    if type(position) is not int or abs(position) > 65536:
        raise ValueError("table position outside supported context")
    cycle = _cycle(position)
    return tuple(cycle[i % len(cycle)] for i in range(d))


def rotate(x, coeff):
    d = len(x)
    if d != len(coeff) or d % 2 or not 2 <= d <= 4096:
        raise ValueError("invalid row width")
    if any(type(v) is not int or abs(v) > 32767 for v in x):
        raise ValueError("activation outside signed symmetric range")
    if any(type(v) is not int or abs(v) > UNIT for v in coeff):
        raise ValueError("coefficient outside Q14 unit interval")
    result = []
    for i in range(0, d, 2):
        a, b = x[i], x[i + 1]
        c, s = coeff[i], coeff[i + 1]
        result.append(nearest(a * c - b * s, UNIT))
        result.append(nearest(a * s + b * c, UNIT))
    return tuple(result)


def score(q, k, cm, cn):
    if len(q) != len(k):
        raise ValueError("mismatched row widths")
    rq = rotate(q, cm)
    rk = rotate(k, cn)
    return rq, rk, sum(x * y for x, y in zip(rq, rk))
