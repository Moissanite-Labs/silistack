"""Exact quadratic reconstruction on one row of a structured pruning problem."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations

Vector = tuple[Q, ...]
Matrix = tuple[Vector, ...]


def _rational(value) -> Q:
    if type(value) not in (int, Q):
        raise ValueError("expected an integer or Fraction")
    return value if type(value) is Q else Q(value)


def _entries(values):
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError("expected numeric entries")
    try:
        return iter(values)
    except TypeError as exc:
        raise ValueError("expected iterable entries") from exc


def _vector(v, length=None) -> Vector:
    out = tuple(map(_rational, _entries(v)))
    if not out or (length is not None and len(out) != length):
        raise ValueError("invalid vector length")
    return out


def _matrix(a) -> Matrix:
    rows = tuple(map(_vector, _entries(a)))
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected a nonempty rectangular matrix")
    return rows


def _symmetric(a) -> Matrix:
    h = _matrix(a)
    if h != tuple(zip(*h)):
        raise ValueError("expected a symmetric square matrix")
    return h


def _dot(x, y) -> Q:
    return sum((a * b for a, b in zip(x, y, strict=True)), Q(0))


def matvec(a, v) -> Vector:
    a = _matrix(a)
    v = _vector(v, len(a[0]))
    return tuple(_dot(row, v) for row in a)


def gram(x) -> Matrix:
    columns = tuple(zip(*_matrix(x)))
    return tuple(tuple(_dot(i, j) for j in columns) for i in columns)


def ridge(h, lam) -> Matrix:
    h, lam = _symmetric(h), _rational(lam)
    if lam <= 0:
        raise ValueError("expected a positive ridge")
    return tuple(tuple(v + lam if i == j else v for j, v in enumerate(row))
                 for i, row in enumerate(h))


def ldl(h) -> tuple[Matrix, Vector]:
    """Factor H = L diag(D) L^T. Positive pivots certify strict convexity."""
    h = _symmetric(h)
    n = len(h)
    lower = [[Q(0)] * n for _ in range(n)]
    pivots = []
    for j in range(n):
        lower[j][j] = Q(1)
        weighted = tuple(lower[j][k] * pivots[k] for k in range(j))
        pivot = h[j][j] - _dot(lower[j][:j], weighted)
        if pivot <= 0:
            raise ValueError(f"nonpositive pivot at column {j}")
        pivots.append(pivot)
        for i in range(j + 1, n):
            lower[i][j] = (h[i][j] - _dot(lower[i][:j], weighted)) / pivot
    return tuple(map(tuple, lower)), tuple(pivots)


def _solve(lower, pivots, b) -> Vector:
    n = len(pivots)
    y = []
    for i in range(n):
        y.append(b[i] - _dot(lower[i][:i], y))
    x = [y[i] / pivots[i] for i in range(n)]
    for i in reversed(range(n)):
        x[i] -= sum(lower[j][i] * x[j] for j in range(i + 1, n))
    return tuple(x)


def solve(h, b) -> Vector:
    lower, pivots = ldl(h)
    return _solve(lower, pivots, _vector(b, len(pivots)))


def inverse(h) -> Matrix:
    lower, pivots = ldl(h)
    indices = range(len(pivots))
    columns = (_solve(lower, pivots, tuple(Q(int(i == j)) for i in indices))
               for j in indices)
    return tuple(zip(*columns))


def loss(h, delta) -> Q:
    """Evaluate the half quadratic, also defined on singular Gram matrices."""
    h = _symmetric(h)
    delta = _vector(delta, len(h))
    return _dot(delta, matvec(h, delta)) / 2


@dataclass(frozen=True)
class Result:
    pruned: tuple[int, ...]
    delta: Vector
    gradient: Vector
    loss: Q
    naive: Q

    @property
    def gap(self) -> Q:
        return self.naive - self.loss


def _principal(h, indices) -> Matrix:
    return tuple(tuple(h[i][j] for j in indices) for i in indices)


def _optimum(h, w, pruned) -> Result:
    free = tuple(i for i in range(len(w)) if i not in pruned)
    naive = tuple(-v if i in pruned else Q(0) for i, v in enumerate(w))
    delta = list(naive)
    if free and pruned:
        # Delta = new - old, so delta_S = -w_S and H_FF delta_F = H_FS w_S.
        rhs = tuple(sum(h[i][j] * w[j] for j in pruned) for i in free)
        for i, v in zip(free, solve(_principal(h, free), rhs), strict=True):
            delta[i] = v
    gradient = matvec(h, delta)
    if any(gradient[i] for i in free):
        raise ArithmeticError("nonzero gradient on a survivor")
    return Result(pruned, tuple(delta), gradient, _dot(delta, gradient) / 2,
                  loss(h, naive))


def _problem(h, w) -> tuple[Matrix, Vector]:
    h = _symmetric(h)
    ldl(h)
    return h, _vector(w, len(h))


def obs(h, w, pruned) -> Result:
    """Return the unique minimum for one forced zero or an iterable of indices.

    Every feasible perturbation of this solution vanishes on the pruned
    coordinates. Its cross term with the gradient is zero by stationarity.
    The remaining half quadratic is strictly positive for every nonzero
    perturbation because all pivots of H are positive.
    """
    h, w = _problem(h, w)
    indices = (pruned,) if type(pruned) is int else tuple(_entries(pruned))
    if any(type(i) is not int or not 0 <= i < len(w) for i in indices):
        raise ValueError("invalid pruned index")
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate pruned index")
    return _optimum(h, w, tuple(sorted(indices)))


def single_scores(h, w) -> Vector:
    """Exact cost of removing each coordinate in isolation."""
    inv = inverse(h)
    w = _vector(w, len(inv))
    return tuple(v * v / (2 * inv[i][i]) for i, v in enumerate(w))


def wanda_scores(h, w) -> Vector:
    """Squared channel scores using the diagonal of the calibration Gram."""
    h = _symmetric(h)
    w = _vector(w, len(h))
    if any(row[i] < 0 for i, row in enumerate(h)):
        raise ValueError("negative squared activation norm")
    return tuple(v * v * h[i][i] for i, v in enumerate(w))


def magnitude_scores(w) -> Vector:
    return tuple(v * v for v in _vector(w))


def _count(n, size) -> int:
    if type(n) is not int or not 0 <= n <= size:
        raise ValueError("invalid survivor count")
    return size - n


def select(scores, n) -> tuple[int, ...]:
    """Prune lowest scores first, breaking ties by lowest index, to keep n."""
    scores = _vector(scores)
    count = _count(n, len(scores))
    order = sorted(range(len(scores)), key=scores.__getitem__)
    return tuple(sorted(order[:count]))


def joint(h, w, n) -> Result:
    """Enumerate every fixed support in one group. Ties follow index order."""
    h, w = _problem(h, w)
    masks = combinations(range(len(w)), _count(n, len(w)))
    return min((_optimum(h, w, mask) for mask in masks), key=lambda r: r.loss)


def greedy(h, w, n, *, recompute=True) -> Result:
    """Prune by singleton OBS scores, optionally rescoring after each update."""
    h, w = _problem(h, w)
    steps = _count(n, len(w))
    if not recompute:
        return _optimum(h, w, select(single_scores(h, w), n))
    free = list(range(len(w)))
    current = list(w)
    for _ in range(steps):
        inv = inverse(_principal(h, free))
        costs = [current[i] ** 2 / (2 * inv[j][j]) for j, i in enumerate(free)]
        q = min(range(len(free)), key=costs.__getitem__)
        scale = current[free[q]] / inv[q][q]
        for j, i in enumerate(free):
            current[i] -= scale * inv[j][q]
        free.pop(q)
    result = _optimum(h, w, tuple(i for i in range(len(w)) if i not in free))
    if any(v + d != u for v, d, u in zip(w, result.delta, current, strict=True)):
        raise ArithmeticError("sequential and block updates disagree on a fixed support")
    return result


def greedy_fixture():
    """Opposite coefficients cancel along the common component of columns 1 and 2."""
    return ((1, 0, 0, 0), (0, 2, 2, 0), (0, 0, 1, 0), (0, 0, 0, 1)), (3, 4, -4, 5)


def outlier_fixture():
    """The smallest weight multiplies a column of norm one hundred."""
    return ((100, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 0), (0, 0, 0, 1)), (1, 4, 3, 2)


def singular_fixture():
    """The third calibration column is the sum of the first two."""
    return ((1, 0, 1), (0, 1, 1)), (1, 1, -1), Q(1, 2)
