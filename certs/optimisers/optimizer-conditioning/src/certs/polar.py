"""Odd polynomials in the singular directions of exact thin factorizations."""

from fractions import Fraction as Q
from pathlib import Path
import sys
from typing import NamedTuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certs.kronecker import Matrix, diagonal, identity, matmul, matrix, transpose


def _q(value: int | Q) -> Q:
    if type(value) not in (int, Q):
        raise TypeError("expected an integer or Fraction")
    return Q(value)


class Odd(NamedTuple):
    """Coefficients of s, s³ and s⁵, in that order."""

    a: Q
    b: Q
    c: Q = Q(0)

    def __call__(self, value: Q) -> Q:
        s = _q(value)
        a, b, c = map(_q, self)
        return s * (a + s*s * (b + c*s*s))

    def apply(self, x: Matrix) -> Matrix:
        """Compute aX + bXXᵀX + cXXᵀXXᵀX independently of the factors."""
        x = matrix(x)
        gram = matmul(transpose(x), x)
        cube = matmul(x, gram)
        fifth = matmul(cube, gram)
        a, b, c = map(_q, self)
        return matrix(tuple(a*u + b*v + c*w for u, v, w in zip(r, s, t))
                      for r, s, t in zip(x, cube, fifth))


CUBIC = Odd(Q(3, 2), Q(-1, 2))
QUINTIC = Odd(Q(15, 8), Q(-5, 4), Q(3, 8))
FAST = Odd(Q(6889, 2000), Q(-191, 40), Q(4063, 2000))


def check_cubic_identity() -> None:
    """Compare coefficients of 4(1 - p(s)²) and (1 - s²)²(4 - s²)."""
    def multiply(left, right):
        out = [Q(0)] * (len(left) + len(right) - 1)
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                out[i + j] += a*b
        return out

    p = (0, CUBIC.a, 0, CUBIC.b)
    left = [-4*x for x in multiply(p, p)]
    left[0] += 4
    right = multiply(multiply((1, 0, -1), (1, 0, -1)), (4, 0, -1))
    if CUBIC.c or left != right:
        raise ArithmeticError("cubic coefficient identity failed")


def cubic_error(value: Q) -> Q:
    """Signed next Gram defect. Check strict decay of its magnitude in the basin."""
    s = _q(value)
    y = CUBIC(s)
    e = 1 - s*s
    result = e**2 * (4 - s*s) / 4
    if result != 1 - y*y:
        raise ArithmeticError("incorrect Gram defect")
    if s > 0 and s*s < 3:
        if not 0 < y <= 1 or (s != 1 and abs(result) >= abs(e)):
            raise ArithmeticError("lost positive branch or defect contraction")
    return result


class Basin(NamedTuple):
    """Finite limit and number of sign flips, both absent on escape."""

    limit: int | None
    flips: int | None


def cubic_basin(value: Q) -> Basin:
    """Classify any rational starting value using outward-rounded integer bounds.

    For 3 < s² < 5 the magnitude map t -> t(t²-3)/2 is increasing,
    with ratio at most (s²-3)/2 < 1 along the orbit until entry. Thus
    only finitely many decisions are needed. Rational iterates cannot equal
    either irrational boundary. Increasing precision resolves every decision.
    """
    s = _q(value)
    if s == 0:
        return Basin(0, 0)
    if s*s > 5:
        return Basin(None, None)
    sign = 1 if s > 0 else -1
    if s*s < 3:
        return Basin(sign, 0)
    bits = 32
    while True:
        scale = 1 << bits
        square = scale*scale
        lo, rem = divmod(abs(s.numerator)*scale, s.denominator)
        hi = lo + (rem != 0)
        flips = 0
        while lo > 0 and hi*hi < 5*square:
            if hi*hi < 3*square:
                return Basin(sign if flips%2 == 0 else -sign, flips)
            if lo*lo < 3*square:
                break
            lo = lo*(lo*lo - 3*square) // (2*square)
            hi = -((-hi*(hi*hi - 3*square)) // (2*square))
            flips += 1
        bits *= 2


def check_obstructions() -> None:
    """Verify entry into invariant intervals, without unrolling infinite orbits."""
    start = Q(7, 4)
    y = CUBIC(start)
    if not (start**2 > 3 and y == Q(-7, 128) and -1 < y < 0):
        raise ArithmeticError("wrong orientation witness")
    if cubic_basin(start) != Basin(-1, 1):
        raise ArithmeticError("incorrect basin classification")
    # For 0<t<1, p(t)-t=t(1-t²)/2 > 0 and 1-p(t)=(1-t)²(t+2)/2 > 0.
    # Oddness then gives the limit -1 on (-1,0).
    start = Q(5, 2)
    ratio = (start**2 - 3) / 2
    if not (ratio > 1 and CUBIC(start) == -ratio * start):
        raise ArithmeticError("escape witness failed")
    if cubic_basin(start) != Basin(None, None):
        raise ArithmeticError("expected unbounded magnitude")
    # For |s| >= start this ratio is nondecreasing in |s|, so it stays >= 13/8.


def factorized_steps(u: Matrix, sigma, v: Matrix, poly: Odd, steps: int):
    """Return (signed diagonal, matrix) at initialization and after each step."""
    u, v = matrix(u), matrix(v)
    values = tuple(map(_q, sigma))
    if type(steps) is not int or steps < 0 or not values or min(values) <= 0:
        raise ValueError("need positive singular values and a nonnegative step count")
    for basis in (u, v):
        if matmul(transpose(basis), basis) != identity(len(values)):
            raise ValueError("factors must have orthonormal columns of matching rank")

    def expand(s):
        return matmul(matmul(u, diagonal(s)), transpose(v))

    x = expand(values)
    trace = [(values, x)]
    for _ in range(steps):
        values = tuple(poly(s) for s in values)
        x = poly.apply(x)
        if x != expand(values):
            raise ArithmeticError("matrix iteration disagrees with signed diagonal")
        trace.append((values, x))
    return tuple(trace)


def _scaled(x: Matrix, scale: int) -> tuple[int, ...]:
    values = [scale * entry for row in x for entry in row]
    if any(y.denominator != 1 for y in values):
        raise ArithmeticError("matrix scale is insufficient")
    return tuple(y.numerator for y in values)


def records() -> list[tuple[int, ...]]:
    check_cubic_identity()
    check_obstructions()
    rows = []
    polynomials = (CUBIC, QUINTIC, FAST)
    for kind, poly in enumerate(polynomials, 10):
        for i in range(1, 21 if kind == 10 else 15):
            s = Q(i, 8)
            row = (kind, i, 8, *poly(s).as_integer_ratio())
            if kind == 10:
                row += cubic_error(s).as_integer_ratio()
            rows.append(row)

    u = matrix(tuple(Q(x, 3) for x in row) for row in ((1, 2), (2, 1), (2, -2)))
    v = matrix(((Q(3, 5), Q(-4, 5)), (Q(4, 5), Q(3, 5))))
    for kind, poly in enumerate(polynomials, 10):
        scale = 15 * (2, 8, 2000)[kind-10] * 4**5
        for i in range(1, 7):
            for j in range(1, 7):
                (_, x), (_, y) = factorized_steps(u, (Q(i, 4), Q(j, 4)), v, poly, 1)
                rows.append((13, kind, i, j, *_scaled(x, 60), *_scaled(y, scale)))
    return rows
