"""Generate rational temperature and entropy bounds and finite angle witnesses."""

from argparse import ArgumentParser
from fractions import Fraction as F
import json
from pathlib import Path

DEST = Path(__file__).resolve().parent / "data" / "bounds.json"
SCALES = (F(4097, 4096), F(5, 4), F(3, 2), 2, F(5, 2), 3, 4, 8, 16, 32, 64)
POSITIONS = (131071, 131072, 131073, 131136, 131137, 131264)


def cell(lo, hi, places):
    """Require a single open decimal grid cell to contain a certified interval."""
    base = 10**places
    index = lo * base // 1
    left, right = F(index, base), F(index + 1, base)
    if not left < lo <= hi < right:
        raise ValueError("insufficient precision for grid cell")
    return [str(left), str(right)]


def log_small(x):
    # Twice the odd series at z, with a geometric majorant on the tail.
    z = F(x - 1, x + 1)
    if not 0 <= z <= F(1, 3):
        raise ValueError("log range reduction")
    power = z
    total = 0
    for j in range(1, 60, 2):
        total += 2 * power / j
        power *= z * z
    return total, total + 2 * power / (61 * (1 - z * z))


def logarithm(x):
    if x < 1:
        raise ValueError("log argument below one")
    k = x.numerator.bit_length() - x.denominator.bit_length()
    k -= x < 2**k
    a, b = log_small(F(x, 2**k))
    c, d = log_small(F(2))
    return a + k * c, b + k * d


def exponential(gap):
    # Positive Taylor series at x <= 1. Enclose the base before powering.
    x = F(gap, 32)
    if not 0 < x <= 1:
        raise ValueError("exp range reduction")
    total = term = F(1)
    for i in range(1, 28):
        term *= x / i
        total += term
    lower, upper = cell(total, total + term * x / (28 - x), 24)
    return F(lower)**32, F(upper)**32


def entropy(length, low, high):
    # One non-zero score. Odds z of all other tokens together.
    zl = (length - 1) / exponential(high)[1]
    zh = (length - 1) / exponential(low)[0]
    # Outward rounding keeps the log series small.
    grid = 10**20
    a, b = F(zl * grid // 1, grid), F(zh * grid // 1 + 1, grid)
    return cell(logarithm(1 + a)[0] + low * a / (1 + a),
                logarithm(1 + b)[1] + high * b / (1 + b), 12)


def temperature(scale):
    a, b = logarithm(F(scale))
    lo, hi = (1 + a / 10)**2, (1 + b / 10)**2
    bounds = cell(lo, hi, 20)
    low, high = map(F, bounds)
    length = scale * 4096
    return {
        "scale": str(scale),
        "log": cell(a, b, 20),
        "inverse_temperature": bounds,
        "extended_entropy": entropy(length, F(12), F(12)),
        "scaled_entropy": entropy(length, 12 * low, 12 * high),
    }


def word(angle, bits, bias):
    """Round a positive normal angle to nearest, ties to even."""
    e = angle.numerator.bit_length() - angle.denominator.bit_length()
    e -= angle < F(2)**e
    units = angle * F(2)**(bits - e)
    q, r = divmod(units.numerator, units.denominator)
    twice = r * 2
    q += twice > units.denominator or (twice == units.denominator and q % 2)
    code = ((e + bias - 1) << bits) + q
    if not 1 <= code >> bits <= 2 * bias:
        raise ValueError("angle outside normal range")
    return code


def witness(i):
    step = F(1, 32 * 2**i)
    angles = [m * step for m in POSITIONS]
    return {
        "pair": i, "step": str(step), "angles": list(map(str, angles)),
        "binary16": [word(a, 10, 15) for a in angles],
        "binary32": [word(a, 23, 127) for a in angles],
    }


def generate():
    data = {
        "original_entropy": entropy(4096, F(12), F(12)),
        "temperature": [temperature(s) for s in SCALES],
        "positions": POSITIONS, "aliases": [witness(i) for i in range(10, 16)],
    }
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("ascii")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = generate()
    if args.write:
        DEST.write_bytes(result)
    elif DEST.read_bytes() != result:
        raise SystemExit("bounds.json differs from regeneration")
    print("PASS bounds generation")
