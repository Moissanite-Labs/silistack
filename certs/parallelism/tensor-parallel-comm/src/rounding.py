"""Finite binary rounding and exhaustive rank-order checks for two logits."""

from fractions import Fraction
from functools import reduce
from itertools import permutations
from math import factorial
from operator import add

PRECISION = {"binary32": 24, "bf16": 8}
SCHEDULES = ("flat", "tree", "ring")


def round_finite(value, fmt):
    """Round a rational to the nearest finite value, breaking ties to even.

    Both formats have normal exponents -126 through 127. Preserve subnormals,
    identify the two zeros, and raise if rounding would yield an infinity.
    """
    if fmt not in PRECISION:
        raise ValueError("unknown floating-point format")
    if type(value) not in (int, Fraction):
        raise TypeError("expected an integer or Fraction")
    if value == 0:
        return Fraction(0)
    bits = PRECISION[fmt]
    n, d = abs(value.numerator), value.denominator
    exponent = n.bit_length() - d.bit_length()
    if (n << max(-exponent, 0)) < (d << max(exponent, 0)):
        exponent -= 1
    if exponent > 127:
        raise OverflowError("exponent out of range")
    # Gradual underflow uses the same spacing as the first normal interval.
    shift = max(exponent, -126) - (bits - 1)
    unit = Fraction(1 << max(shift, 0), 1 << max(-shift, 0))
    denominator = d * unit.numerator
    q, r = divmod(n * unit.denominator, denominator)
    if 2 * r > denominator or (2 * r == denominator and q % 2):
        q += 1
    if exponent == 127 and q == 1 << bits:
        raise OverflowError("rounding carried out of range")
    return (-q if value < 0 else q) * unit


def _blocks(terms, ranks):
    if type(ranks) is not int or not 1 <= ranks <= len(terms):
        raise ValueError("each rank needs at least one term")
    cuts = [r * len(terms) // ranks for r in range(ranks + 1)]
    return [terms[i:j] for i, j in zip(cuts, cuts[1:])]


def _combine(partials, schedule, plus):
    if schedule == "flat":
        return reduce(plus, partials)
    if schedule == "ring":
        # A single chunk starts at rank 1 mod P and finishes at rank 0.
        return reduce(plus, partials[1:] + partials[:1])
    if schedule != "tree":
        raise ValueError("unknown schedule")
    row = list(partials)
    while len(row) > 1:
        pairs = [plus(a, b) for a, b in zip(row[::2], row[1::2])]
        if len(row) % 2:
            pairs.append(row[-1])
        row = pairs
    return row[0]


def rounded_sum(terms, fmt, ranks, schedule):
    """Round each input, each local left-fold addition and each rank addition."""
    def plus(a, b):
        return round_finite(a + b, fmt)

    values = [round_finite(v, fmt) for v in terms]
    partials = [reduce(plus, block) for block in _blocks(values, ranks)]
    return _combine(partials, schedule, plus)


def logits(fmt):
    """Eight paired contributions, with a half-ULP increment at the large value."""
    a = 1 << PRECISION[fmt]
    return [[a, 1, 1, 1, -a, -1, -2, 1], [Fraction(1, 16)] * 8]


def _winner(scores):
    if scores[0] == scores[1]:
        raise ArithmeticError("the witness needs a strict winner")
    return 0 if scores[0] > scores[1] else 1


def fixed_partials(terms, ranks, fractional_bits, width=None):
    """Encode without rounding and bound every possible subset sum."""
    if type(fractional_bits) is not int or fractional_bits < 0:
        raise ValueError("invalid binary scale")
    if width is not None and (type(width) is not int or width < 2):
        raise ValueError("invalid signed width")
    scaled = []
    for term in terms:
        if type(term) not in (int, Fraction):
            raise TypeError("expected an integer or Fraction")
        value = term * (1 << fractional_bits)
        if value.denominator != 1:
            raise ValueError("scale cannot encode term exactly")
        scaled.append(value.numerator)
    if width is not None and sum(map(abs, scaled)) >= 1 << (width - 1):
        raise OverflowError("absolute sum exceeds signed range")
    return [sum(block) for block in _blocks(scaled, ranks)]


def _check_orders(columns, ranks, scores, bits, width):
    """Check all permutations of labeled ranks, including equal-valued ones."""
    difference = 0
    for column, score in zip(columns, scores):
        partials = fixed_partials(column, ranks, bits, width)
        expected = score * (1 << bits)
        if expected.denominator != 1:
            raise ArithmeticError("reference is off grid")
        count = 0
        for order in permutations(partials):
            for schedule in SCHEDULES:
                result = _combine(order, schedule, add)
                difference |= result ^ expected.numerator
            count += 1
        if count != factorial(ranks):
            raise ArithmeticError("incomplete permutation coverage")
    if difference:
        raise ArithmeticError("integer reduction differs from reference")
    return difference


def records():
    """Generate the cancellation and reproducibility certificates."""
    for fmt, precision in PRECISION.items():
        columns = logits(fmt)
        exact = [sum(column, Fraction()) for column in columns]
        if exact != [1, Fraction(1, 2)]:
            raise ArithmeticError("unexpected exact logits")
        for ranks in (1, 2, 4, 8):
            for schedule in SCHEDULES:
                rounded = [rounded_sum(c, fmt, ranks, schedule) for c in columns]
                yield {
                    "kind": "rounding", "format": fmt,
                    "inputs": [list(map(str, c)) for c in columns],
                    "ranks": ranks, "schedule": schedule,
                    "scores": list(map(str, rounded)), "winner": _winner(rounded),
                    "exact": list(map(str, exact)), "exact_winner": _winner(exact),
                }
        # The wide grid uses the format's smallest subnormal as one unit.
        wide_bits = 126 + precision - 1
        for ranks in (1, 2, 3, 4, 8):
            difference = _check_orders(columns, ranks, exact, 4, 64)
            difference |= _check_orders(columns, ranks, exact, wide_bits, None)
            yield {
                "kind": "reproducible", "format": fmt,
                "inputs": [list(map(str, c)) for c in columns],
                "ranks": ranks, "schedules": list(SCHEDULES),
                "orders": factorial(ranks), "int64_fraction_bits": 4,
                "wide_fraction_bits": wide_bits, "bit_difference": difference,
                "scores": list(map(str, exact)), "winner": _winner(exact),
            }
