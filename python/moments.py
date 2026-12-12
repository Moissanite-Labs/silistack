"""Enumerate the whole sign cube and check both moments and monomial coefficients."""

from fractions import Fraction
from itertools import combinations
from math import comb

from algebra import dot, fwht, matrix, require, stats


def measure(h, values, denominator):
    n = len(h)
    require(len(values) == n and any(values) and denominator > 0, "invalid moment input")
    total = 0
    out = [dot(row, values) for row in h]
    previous = 0
    for step in range(1 << n):
        # Binary-reflected Gray order changes exactly one signed column.
        mask = step ^ (step >> 1)
        if step:
            col = (mask ^ previous).bit_length() - 1
            delta = (-2 if mask >> col & 1 else 2) * values[col]
            out = [a + delta * row[col] for a, row in zip(out, h)]
        previous = mask
        total += sum((v * v) ** 2 for v in out)
    raw = Fraction(total, (1 << n) * denominator**4)
    energy = Fraction(dot(values, values), denominator**2)
    fourth = Fraction(sum(v**4 for v in values), denominator**4)
    require(raw == n * (3 * energy**2 - 2 * fourth), "fourth moment")
    mean = raw / (n * energy**2)
    kappa = stats(values)[1]
    require(mean == 3 - 2 * kappa / n, "expected kurtosis")
    require(1 <= mean <= 3 - Fraction(2, n) < 3, "sharp bounds")
    return raw, mean


def records():
    for n in (4, 8, 12, 16):
        # The Walsh spectrum indexed by S counts sum_D prod_{i in S} D_i.
        # A fourth-degree monomial has 0, 2 or 4 odd multiplicities.
        histogram = [0] * (1 << n)
        for step in range(1 << n):
            histogram[step ^ (step >> 1)] += 1
        spectrum = fwht(histogram)
        require(spectrum[0] == 1 << n and not any(spectrum[1:]), "sign characters")
        h = matrix(n)
        for row in h:
            for a in row:
                require(a**4 == 1, "diagonal coefficient")
            for a, b in combinations(row, 2):
                require(6 * a*a * b*b == 6, "pair coefficient")
        yield f"CUBE {n} {1<<n} {comb(n,2)} {comb(n,4)} {n} {6*n}"
        for kind, x, d in (("flat", list(h[1]), 1),
                           ("mixed", [(i * 7 % 13) - 6 for i in range(n)], 3),
                           ("spike", [1] + [0] * (n - 1), 1)):
            raw, mean = measure(h, x, d)
            if kind == "flat":
                require(mean == 3 - Fraction(2, n), "upper endpoint")
            if kind == "spike":
                require(mean == 1, "lower endpoint")
            yield (f"MEAN {n} {kind} {d} {raw.numerator}/{raw.denominator} "
                   f"{mean.numerator}/{mean.denominator}")
