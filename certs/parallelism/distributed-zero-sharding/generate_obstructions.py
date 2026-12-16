"""Produce cancellation and synchronization witnesses using closed forms."""

from fractions import Fraction
from functools import reduce


def _round_ticks(ticks, precision):
    """Round an integer times 1/8 to a normal binary value in units of 1/8."""
    step = 1 << max(0, abs(ticks).bit_length() - precision)
    significand, remainder = divmod(abs(ticks), step)
    if 2 * remainder > step or (2 * remainder == step and significand % 2):
        significand += 1
    return significand * step * (-1 if ticks < 0 else 1)


def _weight_bits(total, ranks, precision):
    # SGD starts at 1 with rate 1/2. Every update here is exactly representable.
    numerator = 16 * ranks - total
    exponent = numerator.bit_length() - (16 * ranks).bit_length()
    if numerator <= 0 or _round_ticks(numerator, precision) != numerator:
        raise ValueError("weight outside the exact encoding domain")
    leading_bit = 1 << (precision - 1)
    significand = (numerator * leading_bit) >> (numerator.bit_length() - 1)
    word = (127 + exponent) * leading_bit + (significand - leading_bit)
    return format(word, "04x" if precision == 8 else "08x")


def _cancellation(n, precision):
    ticks = [2, 2**24, 1, -(2**24), 1, 1, -1, -1][:n]

    def add(left, right):
        return _round_ticks(left + right, precision)

    # A ring chain starts at the owner's successor. In recursive halving
    # the high-bit partners combine first, yielding one balanced expression.
    ring = [reduce(add, ticks[i:] + ticks[:i]) for i in range(1, n + 1)]
    level = ticks
    while len(level) > 1:
        half = len(level) // 2
        level = list(map(add, level[:half], level[half:]))
    totals = {"ring": ring, "recursive": level * n, "naive": [reduce(add, ticks)] * n}
    words = {name: [_weight_bits(x, n, precision) for x in sums]
             for name, sums in totals.items()}
    choices = ("ring", "recursive", "naive")
    return {
        "kind": "cancellation",
        "ranks": n,
        "format": "binary32" if precision == 24 else "bfloat16",
        "input_ticks": ticks,
        "sum_ticks": totals,
        "updated_bits": words,
        "mixed_replica_bits_0": [words[choices[r % 3]][0] for r in range(n)],
        "fixed_replica_bits_0": [_weight_bits(sum(ticks), n, precision)] * n,
    }


def _synchronization(n):
    # Rank i contributes (i+1)/2. Before the final recursive exchange,
    # owner zero has only the even ranks. Both buffers use the full divisor.
    mean = Fraction(n + 1, 4)
    partial = Fraction(n, 8)
    start = Fraction(1)
    correct = start - mean / 8
    unscaled = start - n * mean / 8

    def moments(g, m=0, v=0):
        return ((9 * m + g) / 10, (999 * v + g * g) / 1000)

    old = Fraction(-3, 4)
    prior = moments(old)
    full = moments(mean, *prior)
    adam = {"prior": [str(old), *map(str, prior)]}
    for key, sample in (("complete", mean), ("half", partial), ("stale", old)):
        m, v = moments(sample, *prior)
        adam[key] = [str(sample), str(m), str(v)]
        if key != "complete":
            adam[key + "_error"] = [str(m - full[0]), str(v - full[1])]
    return {
        "kind": "synchronization",
        "ranks": n,
        "sgd": {
            "correct": str(correct),
            "unscaled": str(unscaled),
            "unscaled_error": str(unscaled - correct),
            "stale_gather_0": [str(correct)] + [str(start)] * (n - 1),
            "stale_error": str(start - correct),
        },
        "adam": adam,
    }


def rows():
    for n in (4, 8):
        yield _cancellation(n, 24)
        yield _cancellation(n, 8)
        yield _synchronization(n)
