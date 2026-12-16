"""Small exact arithmetic primitives for population statistics and linear maps."""

from fractions import Fraction as Q
from math import isqrt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(values):
    xs = tuple(values)
    require(xs and all(type(v) in (int, Q) for v in xs), "expected a nonempty rational vector")
    return tuple(map(Q, xs))


def root(x):
    """Reject irrational roots instead of approximating them."""
    require(type(x) in (int, Q) and x >= 0, "expected a nonnegative rational")
    r = Q(isqrt(x.numerator), isqrt(x.denominator))
    require(r * r == x, "irrational square root")
    return r


def mean(xs):
    xs = vector(xs)
    return sum(xs) / len(xs)


def dot(xs, ys):
    return sum(x * y for x, y in zip(xs, ys, strict=True))


def power(xs):
    return Q(dot(xs, xs), len(xs))


def center(xs):
    xs = tuple(xs)
    m = mean(xs)
    return tuple(x - m for x in xs)


def variance(xs):
    return power(center(xs))


def affine(xs, scale, shift=0):
    return tuple(x * scale + shift for x in xs)


def add(xs, ys):
    return tuple(x + y for x, y in zip(xs, ys, strict=True))


def normalize(values, *, centered=False, epsilon=0):
    """Return (normalized vector, positive denominator), before learned gain."""
    require(type(epsilon) in (int, Q) and epsilon >= 0, "invalid epsilon")
    xs = vector(values)
    if centered:
        xs = center(xs)
    divisor = root(power(xs) + epsilon)
    if not divisor:
        raise ZeroDivisionError("zero normalization denominator")
    return tuple(x / divisor for x in xs), divisor


def transpose(a):
    return tuple(zip(*a, strict=True))


def apply(matrix, xs):
    return tuple(dot(row, xs) for row in matrix)


def product(a, b):
    columns = transpose(b)
    return tuple(apply(columns, row) for row in a)


def diagonal(xs):
    return tuple(tuple(x if i == j else Q(0) for j in range(len(xs)))
                 for i, x in enumerate(xs))


def rank(matrix):
    """Eliminate below each pivot with exact fractions."""
    rows = [list(vector(row)) for row in matrix]
    require(rows and all(len(r) == len(rows[0]) for r in rows), "ragged matrix")
    n = 0
    for j in range(len(rows[0])):
        pivot = next((i for i in range(n, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[n], rows[pivot] = rows[pivot], rows[n]
        for row in rows[n + 1:]:
            factor = row[j] / rows[n][j]
            for k in range(j, len(row)):
                row[k] -= factor * rows[n][k]
        n += 1
    return n


def quantize(matrix):
    """Symmetric tensor-wide INT8 grid. Return decoded values and the step."""
    rows = tuple(vector(row) for row in matrix)
    require(rows and all(len(r) == len(rows[0]) for r in rows), "ragged matrix")
    peak = max(abs(v) for row in rows for v in row)
    step = peak / 127
    if not step:
        return rows, step
    decoded = tuple(tuple(round(v / step) * step for v in row) for row in rows)
    require(all(abs(x - y) <= step / 2 for a, b in zip(rows, decoded, strict=True)
                for x, y in zip(a, b, strict=True)), "rounding exceeds half a step")
    return decoded, step


def channel_errors(a, b):
    return tuple(max(abs(x - y) for x, y in zip(c, d, strict=True))
                 for c, d in zip(transpose(a), transpose(b), strict=True))
