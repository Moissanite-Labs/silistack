"""Nearest D4 and E8 points and radial projections using integer half-coordinates."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt, lcm
import re


def _roots(n):
    # Roots in doubled coordinates. All have squared length eight.
    for i, j in combinations(range(n), 2):
        for a, b in product((-2, 2), repeat=2):
            r = [0] * n
            r[i], r[j] = a, b
            yield tuple(r)
    if n == 8:
        for r in product((-1, 1), repeat=8):
            if sum(r) % 4 == 0:
                yield r


ROOTS = {n: tuple(_roots(n)) for n in (4, 8)}


def _squared(v):
    return sum(a * a for a in v)


def _coset(x, shift):
    # Round independently, then repair odd parity at minimum additional cost.
    z = [round(t - shift) for t in x]
    if sum(z) % 2:
        residual = [t - shift - a for t, a in zip(x, z)]
        i = max(range(len(z)), key=lambda j: abs(residual[j]))
        z[i] += 1 if residual[i] >= 0 else -1
    return [2 * a + int(2 * shift) for a in z]


def nearest(x, k=1):
    """Return 2c for a nearest point kc to x on the scaled lattice."""
    if (type(k) is not int or k <= 0 or len(x) not in ROOTS
            or any(type(t) not in (Q, int) for t in x)):
        raise ValueError("expected four or eight rational coordinates and a positive integer")
    u = [Q(t) / k for t in x]
    shifts = (0,) if len(x) == 4 else (0, Q(1, 2))
    candidates = [_coset(u, s) for s in shifts]
    return min(candidates, key=lambda z: (_squared([2*t-a for t, a in zip(u, z)]), z))


def _rational_root(q):
    a, b = isqrt(q.numerator), isqrt(q.denominator)
    return Q(a, b) if a*a == q.numerator and b*b == q.denominator else None


def certify(x, k=1):
    z = nearest(x, k)
    c = [Q(k*a, 2) for a in z]
    d = _squared([t-a for t, a in zip(x, c)])
    gaps = [_squared([t-a-Q(k*b, 2) for t, a, b in zip(x, c, r)]) - d
            for r in ROOTS[len(x)]]
    energy, shell = Q(_squared(x)), _squared(c)
    # Store the positive radial multiplier by its square, even for irrational radii.
    shadow = None
    if shell or not energy:
        ratio = energy / shell if shell else Q(1)
        rho = _rational_root(ratio)
        shadow = {"factor2": str(ratio),
                  "point": None if rho is None else [str(rho*a) for a in c],
                  "squares": [str(ratio*a*a) for a in c]}
    return {"kind": "lattice", "x": list(map(str, x)), "scale": k, "code2": z,
            "distance2": str(d), "energy": str(energy), "shell": str(shell),
            "gap": str(min(gaps)), "ties": gaps.count(0), "shadow": shadow}


def _q(s):
    if type(s) is not str or len(s) > 1024 or not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", s):
        raise ValueError("expected a rational string")
    try:
        q = Q(s)
    except (ValueError, ZeroDivisionError, OverflowError):
        raise ValueError("invalid rational") from None
    if str(q) != s:
        raise ValueError("noncanonical rational")
    return q


def _vector(v, n):
    if type(v) is not list or len(v) != n:
        raise ValueError("bad dimension")
    return [_q(t) for t in v]


def verify(record):
    """Prove optimality by root inequalities without calling the decoder."""
    fields = {"kind", "x", "scale", "code2", "distance2", "energy", "shell",
              "gap", "ties", "shadow"}
    if type(record) is not dict or record.keys() != fields or record["kind"] != "lattice":
        raise ValueError("invalid lattice record")
    z, k = record["code2"], record["scale"]
    if type(k) is not int or k <= 0 or type(z) is not list or len(z) not in ROOTS:
        raise ValueError("bad scale or dimension")
    n = len(z)
    x = _vector(record["x"], n)
    if (any(type(a) is not int for a in z) or sum(z) % 4 or
            len({a % 2 for a in z}) != 1 or (n == 4 and z[0] % 2)):
        raise ValueError("code outside lattice")

    # Clear denominators. u = 2D(x-kc). Every gap is divided by 4D^2.
    den = lcm(*(t.denominator for t in x))
    u = [int(2*den*t) - den*k*a for t, a in zip(x, z)]
    h = den*k
    margins = [8*h*h - 2*h*sum(a*b for a, b in zip(u, r)) for r in ROOTS[n]]
    if min(margins) < 0:
        raise ValueError("strictly closer neighbor")
    if (type(record["ties"]) is not int or record["ties"] != margins.count(0)
            or _q(record["gap"]) * (4*den*den) != min(margins)
            or _q(record["distance2"]) * (4*den*den) != sum(a*a for a in u)):
        raise ValueError("invalid Voronoi statistics")

    energy = _q(record["energy"])
    shell = _q(record["shell"])
    if energy != sum(t*t for t in x) or 4*shell != k*k*sum(a*a for a in z):
        raise ValueError("incorrect energy")
    shadow = record["shadow"]
    if shell == 0 and energy:
        if shadow is not None:
            raise ValueError("zero code has no direction")
        return
    if type(shadow) is not dict or shadow.keys() != {"factor2", "point", "squares"}:
        raise ValueError("missing radial data")
    ratio = _q(shadow["factor2"])
    squares = _vector(shadow["squares"], n)
    if (ratio <= 0 or ratio*shell != energy or (not shell and ratio != 1)
            or sum(squares) != energy
            or any(4*s != ratio*k*k*a*a for s, a in zip(squares, z))):
        raise ValueError("shadow norm mismatch")
    point = shadow["point"]
    p = ratio.numerator * ratio.denominator
    if isqrt(p)**2 != p:
        if point is not None:
            raise ValueError("irrational projection")
    elif any(t*t != s or t*a < 0 for t, s, a in zip(_vector(point, n), squares, z)):
        raise ValueError("wrong radial direction")


def records():
    yield certify([Q(79, 101), Q(119, 101), 0, 0])
    yield certify([1, 0, 0, 0])
    yield certify([Q(-7, 3), 5, 1, Q(2, 7)], 3)
    yield certify([0] * 4, 2)
    yield certify([Q(1, 5)] * 8)
    yield certify([Q(3, 2)] * 8, 3)
    yield certify([Q(1, 4)] * 8)
    yield certify([Q(9, 10), Q(12, 10), 0, 0, 0, 0, 0, 0])
    yield certify([Q(-13, 4), Q(22, 7), -1, 1, Q(17, 6), 1, -1, Q(-3, 4)], 2)
