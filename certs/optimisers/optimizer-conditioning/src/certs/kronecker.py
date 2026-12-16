"""Exact two-sided preconditioning and an obstruction for a single product."""

from collections.abc import Iterable
from fractions import Fraction
from itertools import accumulate
from math import isqrt
from operator import mul
from typing import NamedTuple

Vector = tuple[Fraction, ...]
Matrix = tuple[Vector, ...]
Rows = Iterable[Iterable[int | Fraction]]


def _rational(value: int | Fraction) -> Fraction:
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    raise TypeError("expected an integer or Fraction")


def matrix(rows: Rows) -> Matrix:
    """Freeze a nonempty rectangular array of exact coefficients."""
    result = tuple(tuple(_rational(x) for x in row) for row in rows)
    if not result or not result[0] or any(len(row) != len(result[0]) for row in result):
        raise ValueError("empty or ragged matrix")
    return result


def transpose(rows: Rows) -> Matrix:
    return tuple(zip(*matrix(rows)))


def matmul(left: Rows, right: Rows) -> Matrix:
    rows, cols = matrix(left), transpose(right)
    if len(rows[0]) != len(cols[0]):
        raise ValueError("inner dimensions must agree")
    return tuple(tuple(sum(map(mul, row, col), Fraction()) for col in cols) for row in rows)


def diagonal(values: Iterable[int | Fraction]) -> Matrix:
    entries = tuple(values)
    return matrix((x if i == j else 0 for j in range(len(entries))) for i, x in enumerate(entries))


def identity(n: int) -> Matrix:
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer dimension")
    return diagonal((1,) * n)


def kron(left: Rows, right: Rows) -> Matrix:
    x, y = matrix(left), matrix(right)
    return tuple(tuple(a * b for a in u for b in v) for u in x for v in y)


def vec(rows: Rows) -> Vector:
    """Stack columns, so that vec(R G L^T) = (L ⊗ R) vec(G)."""
    return tuple(x for col in transpose(rows) for x in col)


def ldl(rows: Rows) -> tuple[Matrix, Vector]:
    """Return unit lower triangular L and positive diagonal d for L diag(d) L^T."""
    a = matrix(rows)
    if a != transpose(a):
        raise ValueError("expected a symmetric matrix")
    n = len(a)
    lower = [list(row) for row in identity(n)]
    pivots = []
    for j in range(n):
        weighted = [lower[j][k] * pivots[k] for k in range(j)]
        pivot = a[j][j] - sum(map(mul, lower[j][:j], weighted))
        if pivot <= 0:
            raise ValueError(f"nonpositive pivot at index {j}")
        pivots.append(pivot)
        for i in range(j + 1, n):
            residual = a[i][j] - sum(map(mul, lower[i][:j], weighted))
            lower[i][j] = residual / pivot
    unit = matrix(lower)
    if matmul(matmul(unit, diagonal(pivots)), transpose(unit)) != a:
        raise ArithmeticError("LDL reconstruction failed")
    return unit, tuple(pivots)


def inverse(rows: Rows) -> Matrix:
    """Invert a positive definite symmetric matrix by triangular solves."""
    a = matrix(rows)
    lower, pivots = ldl(a)
    n = len(a)
    eye = identity(n)
    columns = []
    for rhs in eye:
        x = list(rhs)
        for i in range(n):
            x[i] -= sum(lower[i][j] * x[j] for j in range(i))
        for i in reversed(range(n)):
            x[i] = x[i] / pivots[i] - sum(lower[j][i] * x[j] for j in range(i + 1, n))
        columns.append(x)
    result = transpose(columns)
    if matmul(a, result) != eye:
        raise ArithmeticError("inverse residual is nonzero")
    return result


class Product(NamedTuple):
    left_minors: Vector
    right_minors: Vector
    product_minors: Vector
    action: Vector
    inverse: Matrix
    condition: Fraction


def certify(left: Rows, right: Rows, gradient: Rows) -> Product:
    """Check the product LDL factors, inverse, preconditioned identity and action."""
    left, right, gradient = matrix(left), matrix(right), matrix(gradient)
    lu, ld = ldl(left)
    ru, rd = ldl(right)
    if (len(gradient), len(gradient[0])) != (len(right), len(left)):
        raise ValueError("expected gradient shape (order of R, order of L)")
    curvature = kron(left, right)
    unit, pivots = ldl(curvature)
    if unit != kron(lu, ru) or pivots != tuple(x * y for x in ld for y in rd):
        raise ArithmeticError("inconsistent product factorization")
    preconditioner = kron(inverse(left), inverse(right))
    if preconditioner != inverse(curvature):
        raise ArithmeticError("inverse factors disagree")
    if matmul(preconditioner, curvature) != identity(len(curvature)):
        raise ArithmeticError("preconditioned curvature must be the identity")
    action = vec(matmul(curvature, ((x,) for x in vec(gradient))))
    if action != vec(matmul(matmul(right, gradient), transpose(left))):
        raise ArithmeticError("column vectorization identity failed")
    # Leading principal minors are cumulative products of the LDL pivots.
    return Product(
        tuple(accumulate(ld, mul)), tuple(accumulate(rd, mul)),
        tuple(accumulate(pivots, mul)), action, preconditioner, Fraction(1),
    )


def rearrange(rows: Rows, block_size: int) -> Matrix:
    """Flatten each square block into one row, using row order at both levels."""
    a = matrix(rows)
    if type(block_size) is not int or block_size < 1:
        raise ValueError("expected a positive block size")
    if len(a) != len(a[0]) or len(a) % block_size:
        raise ValueError("block size must divide the order of a square matrix")
    starts = range(0, len(a), block_size)
    return tuple(
        tuple(x for row in a[i:i + block_size] for x in row[j:j + block_size])
        for i in starts for j in starts
    )


class Obstruction(NamedTuple):
    hessian: Matrix
    singular_values: Vector
    nearest: Matrix
    norm: Fraction
    gap_floor: Fraction
    optimum: Fraction


def obstruction(p: int | Fraction = 7, q: int | Fraction = 1) -> Obstruction:
    """Certify diag(p,q,q,p) for p > q > 0 with rational Frobenius norm.

    Rearrangement preserves Frobenius distances and sends the Kronecker
    product of two 2x2 factors to an outer product. On its two active
    directions, the rearranged H has minimum gain s2. Every rank-one approximation
    annihilates a unit vector in their span, so its residual is at least s2.
    The product (s1/2) I attains this distance.

    Let m,M be the generalized eigenvalue extremes of (H,K) for any SPD
    product K. With a=2mM/(m+M), E=I-a H^(-1/2) K H^(-1/2) has spectral
    norm d=(M-m)/(M+m). For h=diag(H), symmetry and 2xy <= x^2+y^2 give

        s2^2 <= ||H-aK||_F^2 = sum h_i h_j E_ij^2
             <= sum h_i^2 (E^2)_ii <= d^2 ||H||_F^2.

    Solving for M/m gives gap_floor. For the sharp bound, the four coordinate
    quotients r_i = h_i/K_ii lie in [m,M]. The diagonal of any product has
    K_00 K_33 = K_11 K_22. Thus (p/q)^2 = r_0 r_3/(r_1 r_2) <= (M/m)^2.
    The nearest product also attains this optimal condition number.
    """
    p, q = _rational(p), _rational(q)
    if not p > q > 0:
        raise ValueError("expected p > q > 0")
    h = diagonal((p, q, q, p))
    ldl(h)
    s1, s2 = p + q, p - q
    basis = matrix(((1, 1), (0, 0), (0, 0), (1, -1)))
    if matmul(transpose(basis), basis) != diagonal((2, 2)):
        raise ArithmeticError("singular directions must be orthogonal")
    decomposition = matmul(matmul(basis, diagonal((s1 / 2, s2 / 2))), transpose(basis))
    if rearrange(h, 2) != decomposition:
        raise ArithmeticError("rearranged singular decomposition failed")

    nearest = kron(diagonal((s1 / 2, s1 / 2)), identity(2))
    distance_sq = sum((x - y) ** 2 for x, y in zip(vec(h), vec(nearest)))
    norm_sq = sum(x * x for x in vec(h))
    if distance_sq != s2**2 or norm_sq != s1**2 + s2**2:
        raise ArithmeticError("incorrect Frobenius residual")
    norm = Fraction(isqrt(norm_sq.numerator), isqrt(norm_sq.denominator))
    if norm**2 != norm_sq:
        raise ValueError("this certificate requires a rational Frobenius norm")
    gap_floor = (norm + s2) / (norm - s2)
    ratios = tuple(h[i][i] / nearest[i][i] for i in range(4))
    optimum = max(ratios) / min(ratios)
    if optimum != p / q or not 1 < gap_floor <= optimum:
        raise ArithmeticError("inconsistent condition bounds")
    return Obstruction(h, (s1, s2, Fraction(), Fraction()), nearest, norm, gap_floor, optimum)


def _integers(*values: int | Fraction) -> tuple[int, ...]:
    if any(x.denominator != 1 for x in values):
        raise ArithmeticError("expected integral record fields")
    return tuple(x.numerator for x in values)


def records() -> list[tuple[int, ...]]:
    """Encode product inverses by their upper triangle with a common divisor."""
    factors = ((2, 1, 3), (4, -1, 2), (1, 0, 5), (3, 2, 4))
    rows = []
    for a, b, d in factors:
        for r, s, t in factors:
            for i, j, k, l in ((1, 2, -3, 4), (-2, 0, 5, 1)):
                proof = certify(((a, b), (b, d)), ((r, s), (s, t)), ((i, k), (j, l)))
                dl, dr = proof.left_minors[-1], proof.right_minors[-1]
                scale = dl * dr
                upper = (scale * proof.inverse[u][v] for u in range(4) for v in range(u, 4))
                rows.append(_integers(
                    20, a, b, d, r, s, t, i, j, k, l, dl, dr, *proof.product_minors,
                    *proof.action, scale, *upper, proof.condition,
                ))
    for p, q in ((7, 1), (17, 7), (23, 7), (31, 17)):
        gap = obstruction(p, q)
        rows.append(_integers(
            21, p, q, *gap.singular_values[:2], gap.norm, gap.nearest[0][0],
            *gap.gap_floor.as_integer_ratio(), *gap.optimum.as_integer_ratio(),
        ))
    return rows
