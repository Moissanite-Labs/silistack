"""Exact column and row projections over the rationals."""

import sys
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from collectives import rabenseifner, ring

RANKS = (1, 2, 3, 4, 8)


def shape(matrix):
    """Accept only nonempty rectangular matrices of exact scalars."""
    if not matrix or not matrix[0]:
        raise ValueError("empty matrix")
    n = len(matrix[0])
    for row in matrix:
        if len(row) != n:
            raise ValueError("ragged matrix")
        if any(type(v) not in (int, Fraction) for v in row):
            raise TypeError("expected integers or fractions")
    return len(matrix), n


def multiply(a, b):
    """Row by column contraction. Integer arguments stay integers."""
    if shape(a)[1] != shape(b)[0]:
        raise ValueError("incompatible matrix dimensions")
    columns = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in columns] for row in a]


def partition(widths):
    """Turn positive consecutive shard widths into hidden-axis indices."""
    groups = []
    offset = 0
    for width in widths:
        if type(width) is not int or width <= 0:
            raise ValueError("width must be a positive integer")
        groups.append(list(range(offset, offset + width)))
        offset += width
    if not groups:
        raise ValueError("no shards")
    return groups


def validate(groups, h):
    if not groups or not all(groups):
        raise ValueError("empty shard")
    indices = [j for group in groups for j in group]
    if any(type(j) is not int for j in indices) or sorted(indices) != list(range(h)):
        raise ValueError("shards must partition the hidden axis exactly once")


def partials(x, w1, w2, groups):
    """Use the same ordered indices for the two sides of each shard."""
    k, h = shape(w1)
    if shape(x)[1] != k or shape(w2)[0] != h:
        raise ValueError("incompatible projection dimensions")
    validate(groups, h)
    outputs = []
    for group in groups:
        columns = [[row[j] for j in group] for row in w1]
        rows = [w2[j] for j in group]
        outputs.append(multiply(multiply(x, columns), rows))
    return outputs


def flatten(matrix):
    return [v for row in matrix for v in row]


def sum_partials(parts):
    if not parts or len({shape(matrix) for matrix in parts}) != 1:
        raise ValueError("expected equally shaped rank outputs")
    return [[sum(column) for column in zip(*rows)] for rows in zip(*parts)]


def add_bias(matrix, bias):
    if shape(matrix)[1] != shape([bias])[1]:
        raise ValueError("wrong bias width")
    return [[v + b for v, b in zip(row, bias)] for row in matrix]


def certify(x, w1, w2, groups):
    """Check the dense contraction in both associations and every replica."""
    expected = multiply(multiply(x, w1), w2)
    if multiply(x, multiply(w1, w2)) != expected:
        raise ArithmeticError("dense regrouping failed")
    parts = partials(x, w1, w2, groups)
    if sum_partials(parts) != expected:
        raise ArithmeticError("partial projections disagree")
    for reduce in (ring, rabenseifner):
        ranks = reduce([flatten(part) for part in parts])
        if ranks != [flatten(expected)] * len(groups):
            raise ArithmeticError("collective disagrees with dense projection")
    return expected, parts


def rational_matrix(m, n, seed):
    return [[Fraction((i * i + 13 * i + 7 * seed) % 31 - 15, 2 + (i + seed) % 6)
             for i in range(r * n, (r + 1) * n)] for r in range(m)]


def layouts(h, p):
    q, r = divmod(h, p)
    yield partition([q + (i < r) for i in range(p)])
    if p > 1:
        yield partition([1] * (p - 1) + [h - p + 1])
        yield [list(range(i, h, p))[::-1] for i in reversed(range(p))]


def strings(matrix):
    return [list(map(str, row)) for row in matrix]


def obstructions():
    x = [[1, 2]]
    w1 = [[1, 0], [0, 1]]
    w2 = [[3, -1], [-1, 4]]
    groups = [[0], [1]]
    expected, parts = certify(x, w1, w2, groups)
    bias = [2, -3]
    once = add_bias(expected, bias)
    repeated = sum_partials([add_bias(part, bias) for part in parts])
    stale = sum_partials(partials(x, w1, w2[::-1], groups))
    if repeated == once or stale == expected:
        raise ArithmeticError("obstruction vanished")
    inputs = dict(x=x, w1=w1, w2=w2, p=len(groups), groups=groups)
    yield dict(kind="repeated_bias", **inputs, bias=bias, correct=once, faulty=repeated)
    yield dict(kind="stale_shard", **inputs, row_order=[1, 0], correct=expected, faulty=stale)


def records():
    x = rational_matrix(3, 4, 1)
    w1 = rational_matrix(4, 17, 2)
    w2 = rational_matrix(17, 5, 3)
    for p in RANKS:
        for groups in layouts(len(w2), p):
            expected, parts = certify(x, w1, w2, groups)
            yield dict(kind="projection", p=p, groups=groups, x=strings(x),
                       w1=strings(w1), w2=strings(w2), output=strings(expected),
                       partials=[strings(part) for part in parts], residual="0")
    yield from obstructions()
