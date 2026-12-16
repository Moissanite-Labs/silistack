"""Dense rational arithmetic for small orthogonal merge certificates.

A matrix is an immutable tuple of rows. Public functions accept rectangular
iterables of integers or Fractions and raise ValueError on invalid inputs.
"""

from collections.abc import Iterable, Mapping, Set
from fractions import Fraction
from operator import add as plus, sub as minus

Scalar = int | Fraction
Rows = Iterable[Iterable[Scalar]]
Vector = tuple[Fraction, ...]
Matrix = tuple[Vector, ...]


def _q(x: Scalar) -> Fraction:
    if type(x) is Fraction:
        return x
    if type(x) is int:
        return Fraction(x)
    raise ValueError("expected an integer or a Fraction")


def _ordered(values):
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise ValueError("expected an ordered sequence of entries")
    return iter(values)


def matrix(rows: Rows) -> Matrix:
    """Check the shape and normalize every entry to a rational number."""
    try:
        result = tuple(tuple(_q(x) for x in _ordered(row)) for row in _ordered(rows))
    except TypeError as exc:
        raise ValueError("expected an iterable of rows") from exc
    if not result or not result[0] or any(len(row) != len(result[0]) for row in result):
        raise ValueError("expected a nonempty rectangular matrix")
    return result


def _square(rows: Rows) -> Matrix:
    a = matrix(rows)
    if len(a) != len(a[0]):
        raise ValueError("expected a square matrix")
    return a


def eye(n: int) -> Matrix:
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive dimension")
    return tuple(tuple(Fraction(int(i == j)) for j in range(n)) for i in range(n))


def transpose(a: Rows) -> Matrix:
    return tuple(zip(*matrix(a)))


def _combine(a: Rows, b: Rows, op) -> Matrix:
    a, b = matrix(a), matrix(b)
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError("matrix shapes differ")
    return tuple(tuple(map(op, x, y)) for x, y in zip(a, b))


def add(a: Rows, b: Rows) -> Matrix:
    return _combine(a, b, plus)


def sub(a: Rows, b: Rows) -> Matrix:
    return _combine(a, b, minus)


def scale(a: Rows, k: Scalar) -> Matrix:
    k = _q(k)
    return tuple(tuple(k * x for x in row) for row in matrix(a))


def mul(a: Rows, b: Rows) -> Matrix:
    a, bt = matrix(a), transpose(b)
    if len(a[0]) != len(bt[0]):
        raise ValueError("inner dimensions differ")
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in bt) for row in a)


def gram(a: Rows) -> Matrix:
    """Return AᵀA, whose eigenvalues are the squared singular values."""
    a = matrix(a)
    return mul(transpose(a), a)


def frob2(a: Rows) -> Fraction:
    return sum(x * x for row in matrix(a) for x in row)


def trace(a: Rows) -> Fraction:
    return sum(row[i] for i, row in enumerate(_square(a)))


def _eliminate(a: Matrix, *, invert: bool) -> tuple[Fraction, Matrix]:
    """Accumulate determinant pivots. Augment by I for Gauss–Jordan inversion."""
    n = len(a)
    rows = [list(row) for row in a]
    if invert:
        for row, extra in zip(rows, eye(n)):
            row.extend(extra)
    product = Fraction(1)
    for j in range(n):
        pivot = next((i for i in range(j, n) if rows[i][j]), None)
        if pivot is None:
            if invert:
                raise ValueError("singular matrix")
            return Fraction(0), ()
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], rows[j]
            product = -product
        p = rows[j][j]
        product *= p
        rows[j] = [x / p for x in rows[j]]
        for i in range(0 if invert else j + 1, n):
            factor = rows[i][j]
            if i != j and factor:
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[j])]
    return product, tuple(tuple(row[n:]) for row in rows) if invert else ()


def det(a: Rows) -> Fraction:
    return _eliminate(_square(a), invert=False)[0]


def inverse(a: Rows) -> Matrix:
    return _eliminate(_square(a), invert=True)[1]


def plane(n: int, i: int, j: int, a: Scalar) -> Matrix:
    """Return the skew matrix with A[i,j] = a and A[j,i] = -a."""
    if any(type(k) is not int for k in (n, i, j)) or not (0 <= i < n and 0 <= j < n) or i == j:
        raise ValueError("expected two distinct indices in range")
    rows = [[Fraction(0)] * n for _ in range(n)]
    rows[i][j], rows[j][i] = _q(a), -_q(a)
    return tuple(map(tuple, rows))


def _orthogonal(q: Rows) -> Matrix:
    q = _square(q)
    if gram(q) != eye(len(q)):
        raise ValueError("expected an orthogonal matrix")
    return q


def _transform(x: Matrix) -> Matrix:
    identity = eye(len(x))
    return mul(sub(identity, x), inverse(add(identity, x)))


def cayley(a: Rows) -> Matrix:
    """Compute (I-A)(I+A)⁻¹. For real skew A, I+A has trivial kernel."""
    a = _square(a)
    if transpose(a) != scale(a, -1):
        raise ValueError("expected a skew-symmetric matrix")
    return _transform(a)


def uncayley(q: Rows) -> Matrix:
    """Recover A from Q, rejecting the excluded eigenvalue -1."""
    return _transform(_orthogonal(q))


def angle_add(a: Scalar, b: Scalar) -> Fraction:
    """Compose rational tangent half-angles in one oriented plane."""
    a, b = _q(a), _q(b)
    if a * b == 1:
        raise ValueError("half-turn lies outside the Cayley chart")
    return (a + b) / (1 - a * b)


def holonomy(a: Rows, b: Rows) -> tuple[Matrix, Fraction]:
    """Return Q₁Q₂ − Q₂Q₁ and the squared gap from the Cayley mean to Q₁Q₂."""
    a, b = _square(a), _square(b)
    q1, q2 = cayley(a), cayley(b)
    product = mul(q1, q2)
    mean = cayley(scale(add(a, b), Fraction(1, 2)))
    return sub(product, mul(q2, q1)), frob2(sub(mean, product))


class _NotPSD(ValueError):
    def __init__(self, direction: Vector):
        super().__init__("negative quadratic form")
        self.direction = direction


def _lift(lower: list[list[Fraction]], j: int, v: list[Fraction]) -> Vector:
    """Solve Lᵀx = v using the first j completed columns of unit lower L."""
    for k in reversed(range(j)):
        v[k] -= sum(lower[i][k] * v[i] for i in range(k + 1, len(v)))
    return tuple(v)


def ldl(s: Rows) -> tuple[Matrix, Vector]:
    """Certify S = L diag(d) Lᵀ with d ≥ 0, including singular PSD matrices."""
    s = _square(s)
    if transpose(s) != s:
        raise ValueError("expected a symmetric matrix")
    n = len(s)
    lower = [list(row) for row in eye(n)]
    residual = [list(row) for row in s]
    diagonal = []
    for j in range(n):
        p = residual[j][j]
        diagonal.append(p)
        if p < 0:
            v = [Fraction(0)] * n
            v[j] = Fraction(1)
            raise _NotPSD(_lift(lower, j, v))
        if p == 0:
            # A PSD Schur complement must vanish in this whole column.
            for i in range(j + 1, n):
                b = residual[i][j]
                if b:
                    # The two-coordinate quadratic form is 2 b v_j + S_ii = -1.
                    v = [Fraction(0)] * n
                    v[i] = Fraction(1)
                    v[j] = -(1 + residual[i][i]) / (2 * b)
                    raise _NotPSD(_lift(lower, j, v))
            continue
        for i in range(j + 1, n):
            lower[i][j] = residual[i][j] / p
            for k in range(j + 1, n):
                residual[i][k] -= lower[i][j] * residual[j][k]
    return tuple(map(tuple, lower)), tuple(diagonal)


def negative_direction(s: Rows) -> Vector:
    """Return a rational v with vᵀSv < 0 for symmetric non-PSD S."""
    try:
        ldl(s)
    except _NotPSD as failure:
        return failure.direction
    raise ValueError("positive semidefinite matrix has no negative direction")


def score(m: Rows, u: Rows) -> Fraction:
    return trace(mul(transpose(_square(u)), _square(m)))


def polar(m: Rows, u: Rows) -> tuple[Matrix, Matrix, Vector]:
    """Certify a global maximizer over O(n) and return S = UᵀM, L and d."""
    s = mul(transpose(_orthogonal(u)), _square(m))
    lower, diagonal = ldl(s)
    return s, lower, diagonal


def improve(m: Rows, u: Rows) -> Matrix:
    """Construct an orthogonal V with a strictly higher score, or reject an optimum."""
    u = _orthogonal(u)
    s = mul(transpose(u), _square(m))
    n = len(u)
    for i in range(n):
        for j in range(i + 1, n):
            skew = s[j][i] - s[i][j]
            if skew:
                # The score gain is 2t(skew - t*total)/(1+t²), strictly positive.
                total = s[i][i] + s[j][j]
                t = skew / (1 + abs(total))
                return mul(u, cayley(plane(n, i, j, t)))

    # Reflecting along v gains exactly -2 vᵀSv / (vᵀv).
    v = matrix((negative_direction(s),))
    reflector = sub(eye(n), scale(gram(v), 2 / frob2(v)))
    return mul(u, reflector)
