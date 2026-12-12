"""Emit exact normalization fixtures using known row and column moments."""

import json
from fractions import Fraction
from itertools import product


# Each template is (name, offset, feature vector, mean, deviation, RMS).
# In the last four templates one adjacent pair of rows has opposite scales.
# Swapping their first two entries preserves every column's multiset inside
# each batch. Those entries are antipodes, so row moments survive too.
TEMPLATES = (
    ("positive", 250, (41, -1, 23, 17), 20, 15, 25),
    ("signed", 0, (17, 23, -1, 41), 20, 15, 25),
    ("balanced-first", 196, (1, -1, 49, 31), 20, 21, 29),
    ("balanced-last", -196, (9, -9, 41, 39), 20, 21, 29),
    ("balanced-interior", 76, (9, -9, 105, 7), 28, 45, 53),
    ("negative-mean", -124, (-55, 55, -151, 7), -36, 77, 85),
)


def samples(offset, features):
    # Fixing a prefix of the signs selects a contiguous microbatch.
    for a, b, c, d in product((-100, 100), (-60, 60), (-36, 36), (-27, 27)):
        midpoint = offset + a + b + c
        row = list(features)
        if midpoint == 0:
            row[0], row[1] = row[1], row[0]
        yield midpoint + d, row, (a, b, c, d)


def normalized(norm, m, sample, features, mean, deviation, rms):
    z, row, shifts = sample
    direction = 1 if z > 0 else -1
    if norm == "layer":
        return [Fraction(direction * (v - mean), deviation) for v in row]
    if norm == "rms":
        return [Fraction(direction * v, rms) for v in row]
    if norm == "group":
        # Centering a pair and dividing by its population deviation gives ±1.
        return [direction if v > row[j ^ 1] else -direction for j, v in enumerate(row)]
    # The unfixed signs have zero mean and zero cross moments. Their
    # amplitudes give successively 27², 45², 75² and 125² in total variance.
    scale = {1: 125, 2: 75, 4: 45, 8: 27}[m]
    center = z - sum(shifts[m.bit_length() - 1:])
    return [Fraction(z * val - center * base, scale * abs(base))
            for val, base in zip(row, features, strict=True)]


def affine(column, upstream, gain, shift):
    values = [gain * val + shift for val in column]

    def loss(g, b):
        return sum(u * (g * val + b) for u, val in zip(upstream, column, strict=True))

    # The linear probe is affine in each parameter. A unit forward
    # difference therefore gives its exact derivative without a limit.
    baseline = loss(gain, shift)
    return values, loss(gain + 1, shift) - baseline, loss(gain, shift + 1) - baseline


def strings(matrix):
    return [list(map(str, row)) for row in matrix]


def certificates(index, name, offset, features, mean, deviation, rms):
    rows = list(samples(offset, features))
    x = [[Fraction(z * v, 100 + index) for v in row] for z, row, _ in rows]
    gamma = [Fraction((-1)**j * (j + 2 + index), 5) for j in range(4)]
    beta = [Fraction(2 * j - 3, 7 + index) for j in range(4)]
    dy = [[Fraction((i + 1) * (j + 2) - 13 + (i * j + index) % 7, j + 5)
           for j in range(4)] for i in range(len(rows))]
    for norm, m in product(("layer", "rms", "group", "batch"), (1, 2, 4, 8)):
        unit = [normalized(norm, m, row, features, mean, deviation, rms) for row in rows]
        columns = zip(zip(*unit), zip(*dy), gamma, beta, strict=True)
        y, dg, db = zip(*(affine(*args) for args in columns))
        yield dict(case=name, norm=norm, m=m, x=strings(x), dy=strings(dy),
                   gamma=list(map(str, gamma)), beta=list(map(str, beta)),
                   y=strings(zip(*y)), dgamma=list(map(str, dg)), dbeta=list(map(str, db)))


if __name__ == "__main__":
    for number, template in enumerate(TEMPLATES):
        for record in certificates(number, *template):
            print(json.dumps(record, sort_keys=True, separators=(",", ":")))
