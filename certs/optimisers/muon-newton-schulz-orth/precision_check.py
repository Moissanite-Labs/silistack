"""Audit the rotation witness with integer rounding and a scalar exact orbit."""

from fractions import Fraction
from functools import cache


def _nearest(z, p):
    """Integer division of the scaled magnitude exposes halfway cases."""
    n, d = abs(z.numerator), z.denominator
    if not n:
        return Fraction(0)
    # Scale n/d into [2^(p-1), 2^p) and track the reciprocal scale.
    shift = 0
    while n < d << (p - 1):
        n <<= 1
        shift += 1
    while n >= d << p:
        d <<= 1
        shift -= 1
    m, rem = divmod(n, d)
    if 2 * rem > d or (2 * rem == d and m % 2):
        m += 1
    if not -126 <= p - 1 - shift <= 127 or m >= 1 << (128 + shift):
        raise ValueError("rounding witness exceeds normal exponent range")
    return (m if z > 0 else -m) * Fraction(2)**(-shift)


def _synthesis(t):
    # U diag(1,t) V^T. Both columns in each rotation have unit length.
    return ((4092 + 192*t) / 5125, (256 - 3069*t) / 5125,
            (3069 - 256*t) / 5125, (192 + 4092*t) / 5125)


def _diagnostics(x, gram, square, kind, k):
    def matrix(values):
        a, b, c, d = map(str, values)
        return [[a, b], [c, d]]

    def determinant(values):
        a, b, c, d = values
        return a*d - b*c

    # tr((XX^T)^2) = tr(XX^T)^2 - 2 det(X)^2 in dimension two.
    trace = sum(z*z for z in x)
    det = determinant(x)
    error = trace**2 - 2*det**2 - 2*trace + 2
    a, b, c, d = x
    upper = 1023*(4*b + 3*d) - 64*(4*a + 3*c)
    lower = 1023*(4*c - 3*a) + 64*(4*d - 3*b)
    leakage = (upper**2 + lower**2) / 5125**2
    return dict(format=kind, k=k, x=matrix(x), gram=matrix(gram),
                gram_square=matrix(square), det_x=str(det), det_gram=str(determinant(gram)),
                det_square=str(determinant(square)), defect2=str(error), leakage2=str(leakage))


def _exact():
    if 4**2 + 3**2 != 5**2 or 1023**2 + 64**2 != 1025**2:
        raise ValueError("invalid rotations")

    def spectrum(q):
        h = (12 - 12*q)/25
        return ((16 + 9*q)/25, h, h, (9 + 16*q)/25)

    t = Fraction(1, 10000)
    for k in range(4):
        row = _diagnostics(_synthesis(t), spectrum(t*t), spectrum(t**4), "exact", k)
        if (row["leakage2"] != "0" or row["det_x"] != str(t)
                or row["det_square"] != str(t**4) or row["defect2"] != str((1 - t*t)**2)):
            raise ValueError("exact subspace or defect mismatch")
        yield row
        t *= (3 - t*t)/2


def _bounds():
    # On [0,1], p'(s) = 3(1-s^2)/2 >= 0. Enclose p(n/d) on a dyadic grid.
    scale = 1 << 80
    low = high = 1
    d = 10000
    for _ in range(28):
        low = (scale * low * (3*d*d - low*low)) // (2*d**3)
        high = -((-scale * high * (3*d*d - high*high)) // (2*d**3))
        d = scale
        if not 0 < low <= high <= d:
            raise ValueError("endpoint outside monotonicity interval")
    bounds = [Fraction(low, d), Fraction(high, d)]
    defects = [(1 - s*s)**2 for s in reversed(bounds)]
    if not 0 < defects[0] <= defects[1] < Fraction(2, 10**40):
        raise ValueError("insufficient exact contraction")
    return dict(format="exact_bounds", k=28, small=list(map(str, bounds)),
                defect2=list(map(str, defects)))


def _rounded(kind, p, last):
    def r(z):
        return _nearest(z, p)

    def dot(a, b, c, d):
        return r(r(a*c) + r(b*d))

    def gram(a, b, c, d):
        v = dot(a, b, c, d)
        return dot(a, b, a, b), v, v, dot(c, d, c, d)

    def update(old, product):
        return r(r(Fraction(3, 2) * old) - r(product / 2))

    x = tuple(map(r, _synthesis(Fraction(1, 10000))))
    for k in range(last + 1):
        h = gram(*x)
        # h is symmetric, so its row Gram is its square.
        row = _diagnostics(x, h, gram(*h), kind, k)
        if k == 0 and not (Fraction(row["det_x"]) > 0 and Fraction(row["det_gram"]) > 0
                           and Fraction(row["det_square"]) < 0):
            raise ValueError("lost Gram-square sign obstruction")
        if k == last - 1:
            if x == (0, 0, 0, 0) or Fraction(row["leakage2"]) <= 0:
                raise ValueError("expected nonzero state and subspace leakage")
            error = Fraction(row["defect2"])
            if p == 8 and (row["det_x"] != "0" or error <= 1):
                raise ValueError("missing rank loss")
            if p == 24 and (h != (1, 0, 0, 1) or not 0 < error < Fraction(1, 10**14)):
                raise ValueError("missing false orthogonality")
        yield row
        a, b, c, d = x
        e, f, _, g = h
        ax = dot(e, f, a, c), dot(e, f, b, d), dot(f, g, a, c), dot(f, g, b, d)
        successor = tuple(map(update, x, ax))
        if k == last - 1 and successor != x:
            raise ValueError("rounded iteration has not stabilized")
        x = successor


@cache
def _oracle():
    return (*_exact(), *_rounded("bf16", 8, 2), *_rounded("binary32", 24, 29), _bounds())


def check(records):
    """Check every field, the checkpoint schedule and all witness conditions."""
    expected = _oracle()
    if type(records) is not list or len(records) != len(expected):
        raise ValueError("wrong number of precision records")
    for i, (row, ref) in enumerate(zip(records, expected)):
        if type(row) is not dict or type(row.get("k")) is not int or row != ref:
            raise ValueError(f"incorrect precision record {i}")
