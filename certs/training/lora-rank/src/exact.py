"""Small dense matrices over Q. Rows and columns are nonempty."""

from fractions import Fraction as Q
from math import isqrt, lcm
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational(value):
    """Accept JSON integers and reduced, non-integral p/q strings only."""
    if type(value) is int and value.bit_length() <= 1024:
        return Q(value)
    if type(value) is str and re.fullmatch(r"-?[1-9][0-9]{0,307}/[1-9][0-9]{0,307}", value):
        q = Q(value)
        if str(q) == value:
            return q
    raise ValueError("invalid rational")


def sqrt_q(value):
    require(value >= 0, "negative radicand")
    root = Q(isqrt(value.numerator), isqrt(value.denominator))
    require(root * root == value, "irrational length")
    return root


def matrix(rows):
    require(type(rows) is list and 0 < len(rows) <= 256, "invalid row count")
    require(all(type(row) is list and 0 < len(row) == len(rows[0]) <= 256
                for row in rows), "ragged or empty matrix")
    return [[rational(entry) for entry in row] for row in rows]


def shape(a):
    return len(a), len(a[0])


def transpose(a):
    return [list(row) for row in zip(*a, strict=True)]


def diag(values):
    return [[v if i == j else Q(0) for j in range(len(values))]
            for i, v in enumerate(values)]


def dot(u, v):
    return sum((x * y for x, y in zip(u, v, strict=True)), Q(0))


def mul(a, b):
    require(len(a[0]) == len(b), "incompatible product")
    columns = transpose(b)
    return [[dot(row, col) for col in columns] for row in a]


def scale(s, a):
    return [[s * x for x in row] for row in a]


def add(a, b):
    require(shape(a) == shape(b), "incompatible sum")
    return [[x + y for x, y in zip(u, v)] for u, v in zip(a, b)]


def sub(a, b):
    return add(a, scale(-1, b))


def inner(a, b):
    require(shape(a) == shape(b), "incompatible inner product")
    return sum((dot(u, v) for u, v in zip(a, b)), Q(0))


def norm2(a):
    return inner(a, a)


def rref(a):
    """Return the reduced form and zero-based pivot column indices."""
    rows = [[Q(x) for x in row] for row in a]
    pivots = []
    for j in range(len(a[0])):
        k = len(pivots)
        p = next((i for i in range(k, len(rows)) if rows[i][j]), None)
        if p is None:
            continue
        rows[p], rows[k] = rows[k], rows[p]
        pivot = rows[k][j]
        rows[k] = [x / pivot for x in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[j]:
                rows[i] = [x - row[j] * y for x, y in zip(row, rows[k])]
        pivots.append(j)
    return rows, pivots


def bareiss(a):
    """Determinant after clearing denominators per row, including row swaps."""
    n = len(a)
    require(all(len(row) == n for row in a), "non-square minor")
    t = []
    factor = 1
    for row in a:
        d = lcm(*(q.denominator for q in row))
        t.append([int(q * d) for q in row])
        factor *= d
    if not n:
        return Q(1)
    previous = 1
    for k in range(n - 1):
        p = next((i for i in range(k, n) if t[i][k]), None)
        if p is None:
            return Q(0)
        if p != k:
            t[p], t[k] = t[k], t[p]
            factor = -factor
        pivot = t[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                numerator = t[i][j] * pivot - t[i][k] * t[k][j]
                t[i][j], rem = divmod(numerator, previous)
                require(rem == 0, "inexact Bareiss division")
        previous = pivot
    return Q(t[-1][-1], factor)


def rank_witness(a):
    reduced, cols = rref(a)
    _, rows = rref(transpose(a))
    det = bareiss([[a[i][j] for j in cols] for i in rows])
    require(det != 0, "singular pivot minor")
    return dict(rank=len(cols), rref=reduced, rows=rows, columns=cols, minor=det)
