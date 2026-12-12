"""Rational rotary blocks. All equalities are checked before reducing claims."""

from fractions import Fraction as F
from math import gcd

MOD = 1_000_000_007
CASES = (
    (0, 1, 0, 0),
    (1, 1, 2, 3),
    (1, 2, 0, 1),
    (-1, 2, 3, 7),
    (2, 1, 5, 5),
    (2, 3, 11, 3),
    (-3, 4, 63, 127),
    (1, 3, 127, 256),
    (-1, 3, 257, 1024),
    (1, 2, 4097, 8192),
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def circle(t):
    """Return the unit complex number parameterized by the rational t."""
    _require(type(t) in (F, int), "rational parameter required")
    t = F(t)
    return (1 - t*t) / (1 + t*t), 2*t / (1 + t*t)


def _dot(x, y):
    return sum(u * v for u, v in zip(x, y, strict=True))


def _add(x, y):
    return x[0] + y[0], x[1] + y[1]


def _sub(x, y):
    return x[0] - y[0], x[1] - y[1]


def _transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def _matvec(matrix, x):
    return tuple(_dot(row, x) for row in matrix)


def _matmul(left, right):
    columns = _transpose(right)
    return tuple(_matvec(columns, row) for row in left)


def _block(c, s):
    return ((c, -s), (s, c))


def multiple(t, position):
    """R(position * theta) via denominator-cleared Chebyshev recurrences.

    Compare every step with complex multiplication. The recurrence for
    D^j sin(j theta) is the one for D^j sin(theta) U_(j-1)(cos(theta)).
    """
    _require(type(position) is int and abs(position) <= 8192, "bad position")
    c, s = circle(t)
    d = F(t).denominator**2 + F(t).numerator**2
    x, y = (c*d).numerator, (s*d).numerator
    # Starting at j=0 and j=-1 would introduce denominators. Start at 0,1.
    u, v, power = 1, 0, 1
    a, b, next_a, next_b = 1, 0, x, y
    for _ in range(abs(position)):
        u, v, power = x*u - y*v, y*u + x*v, power*d
        a, next_a = next_a, 2*x*next_a - d*d*a
        b, next_b = next_b, 2*x*next_b - d*d*b
        _require((u, v) == (a, b), "Chebyshev recurrence")
    return _block(F(a, power), F(-b if position < 0 else b, power))


def _check_rotation(r):
    _require(_matmul(_transpose(r), r) == ((1, 0), (0, 1)), "orthogonality")
    _require(r[0][0]*r[1][1] - r[0][1]*r[1][0] == 1, "determinant")


def certify_gauge(queries, keys, values, probabilities, gauge):
    """Check QK scores and rotated values for arbitrary rational O(d).

    Queries, keys and values are row vectors of the same width d. Supply
    one normalized row of probabilities per query. Return the original
    logits Q K^T and output P V, after checking both transformed paths.
    """
    q, k, v, p, u = (tuple(tuple(row) for row in matrix)
                     for matrix in (queries, keys, values, probabilities, gauge))
    d = len(u)
    _require(d and q and k and len(k) == len(v) and len(p) == len(q), "gauge rows")
    for matrix, width in ((q, d), (k, d), (v, d), (p, len(k)), (u, d)):
        for row in matrix:
            _require(len(row) == width and all(type(x) in (F, int) for x in row),
                     "rational matrix required")
    _require(all(min(row) >= 0 and sum(row) == 1 for row in p), "probabilities")
    identity = tuple(tuple(int(i == j) for i in range(d)) for j in range(d))
    _require(_matmul(u, _transpose(u)) == identity, "gauge orthogonality")
    logits = _matmul(q, _transpose(k))
    rotated_logits = _matmul(_matmul(q, u), _transpose(_matmul(k, u)))
    _require(rotated_logits == logits, "QK gauge")
    out = _matmul(p, v)
    rotated_out = _matmul(p, _matmul(v, u))
    _require(_matmul(rotated_out, _transpose(u)) == out, "value gauge")
    return logits, out


def _heads(r, m, n):
    # Alternate determinant so that the gauge also exercises O(2) reflections.
    gauge = (r[0], tuple(-x for x in r[1])) if (m+n) % 2 else r
    queries = ((2, -1), (-1, 2), (1, 2), (-2, -1))
    keys = (((1, 0), (-1, 2), (0, -2)), ((0, 1), (1, 1), (-2, 0)))
    values = (((-1, 1), (2, 0), (0, 2)), ((1, -2), (-2, 2), (1, 1)))
    expanded = tuple((k, v) for k, v in zip(keys, values) for _ in range(2))

    def attend(q, ks, vs):
        scores = tuple(_dot(q, k) for k in ks)
        _require(all(F(z).denominator == 1 and -8 <= z <= 8 for z in scores),
                 "head logit")
        weights = tuple(1 << (int(z)+8) for z in scores)
        sums = tuple(sum(w*x for w, x in zip(weights, col)) for col in zip(*vs))
        return scores, weights, (sum(weights), *sums)

    for i, q in enumerate(queries):
        ks, vs = keys[i//2], values[i//2]
        scores, weights, out = attend(q, ks, vs)
        _require((scores, weights, out) == attend(q, *expanded[i]), "head sharing")
        p = tuple(F(w, out[0]) for w in weights)
        logits, normalized = certify_gauge((q,), ks, vs, (p,), gauge)
        _require(logits == (scores,) and
                 normalized[0] == tuple(F(x, out[0]) for x in out[1:]), "head output")
        yield from out


def _claim(value, scale):
    integer = F(value)*scale
    _require(integer.denominator == 1, "rotation denominator")
    return integer.numerator % MOD


def _claims(a, b, m, n):
    d = a*a + b*b
    _require(b > 0 and d <= 25 and gcd(a, b) == 1, "circle parameter")
    _require(0 <= m <= 8192 and 0 <= n <= 8192, "position")
    t = F(a, b)
    rm, rn, delta = (multiple(t, pos) for pos in (m, n, n-m))
    for r in (rm, rn, delta):
        _check_rotation(r)
    _require(_matmul(_transpose(rm), rn) == delta, "rotation composition")
    q, k = (2, -3), (-1, 5)
    relative = _dot(q, _matvec(delta, k))
    _require(_dot(_matvec(rm, q), _matvec(rn, k)) == relative, "relative dot")

    # Work in units of 1/8. Only the additive bias is perturbed.
    x = _matvec(((2, -1), (1, 3)), (5, -2))
    bias, error = (-3, 4), (1, -2)
    y = _add(x, bias)
    full = _matvec(rn, y)
    rotated_bias = _matvec(rn, bias)
    separated = _add(_matvec(rn, x), rotated_bias)
    _require(full == separated, "bias separation")
    _require(_dot(full, full) == _dot(y, y), "rotary norm")
    perturbed = _matvec(rn, _add(y, error))
    residual = _sub(perturbed, full)
    _require(residual == _matvec(rn, error), "bias error rotation")
    _require(_dot(residual, residual) == _dot(error, error), "bias error norm")
    gap = _sub(rotated_bias, bias)
    scale = d**n
    yield _claim(rn[0][0], scale)
    yield _claim(rn[1][0], scale)
    yield _claim(relative, d**abs(n-m))
    yield _claim(_dot(full, full), scale**2)
    yield _claim(_dot(gap, gap), scale**2)
    yield from _heads(_block(*circle(t)), m, n)


def records():
    for case in CASES:
        yield ('R', *case, *_claims(*case))


def verify(fields):
    _require(len(fields) == 21 and all(type(x) is int for x in fields), "R fields")
    _require(tuple(_claims(*fields[:4])) == tuple(fields[4:]), "R claims")
