"""Small dense matrices over the rationals. Vectors are flat lists."""

from fractions import Fraction as Q
from math import lcm


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shape(a):
    require(a and a[0] and all(len(row) == len(a[0]) for row in a), "invalid matrix")
    return len(a), len(a[0])


def order(a):
    m, n = shape(a)
    require(m == n, "expected a square matrix")
    return m


def zeros(m, n):
    return [[0] * n for _ in range(m)]


def diag(v):
    return [[x if i == j else 0 for j in range(len(v))] for i, x in enumerate(v)]


def eye(n):
    return diag([1] * n)


def tr(a):
    shape(a)
    return [list(row) for row in zip(*a)]


def scale(s, a):
    return [[s*x for x in row] for row in a]


def add(a, b):
    require(shape(a) == shape(b), "incompatible sum")
    return [[x+y for x, y in zip(u, v)] for u, v in zip(a, b)]


def sub(a, b):
    return add(a, scale(-1, b))


def dot(u, v):
    require(len(u) == len(v), "incompatible vectors")
    return sum(x*y for x, y in zip(u, v))


def outer(u, v):
    return [[x*y for y in v] for x in u]


def mv(a, v):
    return [dot(row, v) for row in a]


def mm(a, b, *others):
    for mat in (b, *others):
        require(shape(a)[1] == shape(mat)[0], "incompatible product")
        cols = tr(mat)
        a = [[dot(row, col) for col in cols] for row in a]
    return a


def power(a, k):
    require(type(k) is int and k >= 0, "invalid matrix exponent")
    result = eye(order(a))
    while k:
        if k & 1:
            result = mm(result, a)
        k //= 2
        if k:
            a = mm(a, a)
    return result


def vec(a):
    return [x for col in tr(a) for x in col]


def kron(a, b):
    return [[x*y for x in u for y in v] for u in a for v in b]


def inv(a):
    """Gauss–Jordan elimination with exact pivots."""
    n = order(a)
    rows = [row[:] + unit for row, unit in zip(a, eye(n))]
    for i in range(n):
        p = next((k for k in range(i, n) if rows[k][i]), None)
        require(p is not None, "singular matrix")
        rows[i], rows[p] = rows[p], rows[i]
        pivot = rows[i][i]
        rows[i] = [Q(x, pivot) for x in rows[i]]
        for j in range(n):
            if j != i and rows[j][i]:
                c = rows[j][i]
                rows[j] = [x-c*y for x, y in zip(rows[j], rows[i])]
    return [row[n:] for row in rows]


def clear(a):
    """Return d and the integer matrix d A with the least positive d."""
    d = lcm(*(x.denominator for row in a for x in row))
    return d, [[x.numerator * (d // x.denominator) for x in row] for row in a]


def det(a):
    """Bareiss elimination on a common integer scale, with row pivoting."""
    n = order(a)
    d, rows = clear(a)
    sign = prev = 1
    for i in range(n-1):
        if rows[i][i] == 0:
            p = next((k for k in range(i+1, n) if rows[k][i]), None)
            if p is None:
                return Q(0)
            rows[i], rows[p] = rows[p], rows[i]
            sign = -sign
        pivot = rows[i][i]
        for j in range(i+1, n):
            for k in range(i+1, n):
                num = pivot*rows[j][k] - rows[j][i]*rows[i][k]
                rows[j][k], rem = divmod(num, prev)
                require(rem == 0, "inexact elimination")
        prev = pivot
    return Q(sign * rows[-1][-1], d**n)


def minors(a):
    return [det([row[:k] for row in a[:k]]) for k in range(1, order(a)+1)]


def spd(a):
    return a == tr(a) and all(x > 0 for x in minors(a))
