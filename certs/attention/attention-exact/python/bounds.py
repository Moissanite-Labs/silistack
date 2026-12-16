"""Exact row-wise sparse attention, including sink and extremal witnesses."""

from fractions import Fraction
from typing import NamedTuple


class Bounds(NamedTuple):
    epsilon: Fraction
    full: tuple
    kept: tuple
    error_inf: Fraction
    error_sq: Fraction
    bound_inf: Fraction
    bound_sq: Fraction
    diameter_inf: Fraction
    diameter_sq: Fraction


def _rational(value):
    if type(value) not in (int, Fraction):
        raise ValueError("rational input required")
    return Fraction(value)


def _norms(delta):
    return max(map(abs, delta)), sum(x * x for x in delta)


def _radii(vectors):
    largest = squared = Fraction()
    for vector in vectors:
        inf, sq = _norms(vector)
        largest, squared = max(largest, inf), max(squared, sq)
    return largest, squared


def _difference(left, right):
    return tuple(x - y for x, y in zip(left, right))


def certify(p, values, kept, kind=0):
    """Accept rational probabilities, value rows and an iterable of kept indices.

    Only the wire format limits dimensions and denominators. A zero mass
    complement has no effect. The empty set has radius zero by convention.
    """
    p = tuple(map(_rational, p))
    v = tuple(tuple(map(_rational, row)) for row in values)
    keep = frozenset(kept)
    n = len(p)
    if len(v) != n or not n or not v[0] or any(len(x) != len(v[0]) for x in v):
        raise ValueError("invalid value matrix")
    if any(x < 0 for x in p) or sum(p) != 1:
        raise ValueError("probabilities must belong to the simplex")
    if any(type(i) is not int or not 0 <= i < n for i in keep):
        raise ValueError("invalid kept set")
    if type(kind) is not int or not 0 <= kind <= 4:
        raise ValueError("invalid witness kind")

    evicted = set(range(n)) - keep
    eps = sum((p[i] for i in evicted), Fraction())
    if eps >= 1:
        raise ValueError("kept mass must be positive")
    ratio = eps / (1 - eps)
    columns = range(len(v[0]))
    full = tuple(sum(p[i] * v[i][j] for i in range(n)) for j in columns)
    pruned = tuple(sum(p[i] * v[i][j] for i in keep) / (1 - eps) for j in columns)
    delta = _difference(pruned, full)
    for j in columns:
        rhs = sum(p[i] * (full[j] - v[i][j]) for i in evicted)
        if delta[j] * (1 - eps) != rhs:
            raise ValueError("eviction identity")

    error_inf, error_sq = _norms(delta)
    radius_inf, radius_sq = _radii(_difference(full, v[i]) for i in evicted)
    diam_inf, diam_sq = _radii(_difference(v[i], v[j]) for i in range(n) for j in range(i))
    bound_inf = ratio * radius_inf
    bound_sq = ratio**2 * radius_sq
    if not (error_inf <= bound_inf <= ratio * diam_inf and
            error_sq <= bound_sq <= ratio**2 * diam_sq):
        raise ValueError("eviction radius bound")

    # The difference of the two conditional means is in conv(V) - conv(V).
    tight_inf, tight_sq = eps * diam_inf, eps**2 * diam_sq
    if error_inf > tight_inf or error_sq > tight_sq:
        raise ValueError("eviction diameter bound")
    if kind == 1:
        if (min(p) <= 0 or not error_inf or len({v[i] for i in keep}) != 1
                or len({v[i] for i in evicted}) != 1):
            raise ValueError("two distinct positive clusters required")
        if not (error_inf == bound_inf == tight_inf and error_sq == bound_sq == tight_sq):
            raise ValueError("sharpness")
    if kind >= 2:
        if evicted != {0} or any(v[0]) or min(p) <= 0:
            raise ValueError("expected one zero-value sink")
        if any(x != (1 - p[0]) * y for x, y in zip(full, pruned)):
            raise ValueError("sink scaling")
        if kind == 3:
            if eps != Fraction(19, 20) or not any(full):
                raise ValueError("expected a nonzero sink control")
            if any(x != 19 * y for x, y in zip(delta, full)):
                raise ValueError("sink amplification")
        if kind == 4:
            # One unit sink and four keys of weight 2**(-6). Semantic
            # attention stays uniform after conditioning on semantic keys.
            raw = (Fraction(1),) + (Fraction(1, 64),) * 4
            mass = sum(raw)
            if p != tuple(w / mass for w in raw) or not sum(raw[1:]) < 1 <= mass:
                raise ValueError("uniform negative witness")
            if any(p[i] / (1 - p[0]) != Fraction(1, 4) for i in keep):
                raise ValueError("conditional semantic mixing")
    return Bounds(eps, full, pruned, error_inf, error_sq, bound_inf, bound_sq, diam_inf, diam_sq)


def _claims(kind, n, d, den, scale, mask, probabilities, entries):
    if not (1 <= n <= 32 and 1 <= d <= 16 and 1 <= den <= 512 and 1 <= scale <= 128
            and 0 < mask < 1 << n and all(abs(x) <= 256 for x in entries)):
        raise ValueError("eviction record out of range")
    p = [Fraction(x, den) for x in probabilities]
    values = [[Fraction(x, scale) for x in entries[i:i + d]] for i in range(0, n * d, d)]
    kept = (i for i in range(n) if mask & (1 << i))
    result = certify(p, values, kept, kind)
    claims = (result.epsilon, *result.full, *result.kept, *result[3:])
    return tuple(part for x in claims for part in (x.numerator, x.denominator))


def verify(fields):
    if len(fields) < 6 or any(type(x) is not int for x in fields):
        raise ValueError("malformed eviction record")
    kind, n, d, den, scale, mask = fields[:6]
    end = 6 + n + n * d
    if len(fields) != end + 2 * (7 + 2 * d):
        raise ValueError("wrong eviction record length")
    expected = _claims(kind, n, d, den, scale, mask, fields[6:6 + n], fields[6 + n:end])
    if tuple(fields[end:]) != expected:
        raise ValueError("incorrect eviction certificate")


def _record(kind, masses, scale, mask, *rows):
    args = kind, len(masses), len(rows[0]), sum(masses), scale, mask
    entries = tuple(x for row in rows for x in row)
    return ("E", *args, *masses, *entries, *_claims(*args, masses, entries))


def records():
    """Every nonempty subset of a four-key example, plus boundary witnesses."""
    for mask in range(1, 16):
        yield _record(0, (2, 3, 7, 1), 5, mask, (-2, 0, 3), (1, -7, 4), (2, 3, -6), (9, 0, 2))
    yield _record(0, (1,), 1, 1, (3,))
    yield _record(0, (0, 4, 0), 3, 2, (1,), (1,), (9,))
    yield _record(0, (511, 1), 128, 2, (256, -256), (-256, 256))
    yield _record(0, (1, 1), 1, 2, (-2,), (-2,))
    yield _record(1, (3, 5, 1, 2), 7, 5, (4, -5), (-2, 3), (4, -5), (-2, 3))
    yield _record(2, (3, 1, 5), 3, 6, (0, 0), (3, -2), (-5, 1))
    yield _record(3, (19, 1), 1, 2, (0, 0), (3, -4))
    yield _record(4, (64, 1, 1, 1, 1), 1, 30, (0, 0), (1, 2), (3, 1), (-1, 0), (1, 1))
