"""Exact empirical Hessians, ordered OBQ updates and a binary64 contrast.

Rows of x are samples. Factors use elimination order. A step's vectors
use the remaining suffix of that order. Public input and output vectors,
h and inverse use the original feature order.
"""

from fractions import Fraction as Q
from math import sqrt
import re


_MAX_RATIONAL_CHARS = 1024


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    _require(type(value) in (Q, int), "expected an integer or Fraction")
    return Q(value)


def _encode(value):
    if type(value) is dict:
        return {k: _encode(v) for k, v in value.items()}
    if type(value) is list:
        return [_encode(v) for v in value]
    if type(value) is Q:
        encoded = str(value)
        _require(len(encoded) <= _MAX_RATIONAL_CHARS, "rational too long for record")
        return encoded
    return value


def _dot(a, b):
    return sum((u * v for u, v in zip(a, b, strict=True)), Q(0))


def _transpose(a):
    return list(zip(*a, strict=True))


def _gram(x, damping):
    columns = _transpose(x)
    return [[_dot(u, v) + (damping if i == j else 0)
             for j, v in enumerate(columns)] for i, u in enumerate(columns)]


def _design(x, damping):
    _require(type(x) in (list, tuple) and all(type(r) in (list, tuple) for r in x),
             "expected a matrix")
    x = [[_number(v) for v in row] for row in x]
    damping = _number(damping)
    _require(x and x[0] and all(len(row) == len(x[0]) for row in x),
             "empty or ragged design")
    _require(damping >= 0, "negative damping")
    return x, damping, _gram(x, damping)


def _layout(n, order, blocks):
    _require(type(order) is list and all(type(i) is int for i in order)
             and sorted(order) == list(range(n)), "invalid column order")
    _require(type(blocks) is list and all(type(b) is int and b > 0 for b in blocks)
             and sum(blocks) == n, "invalid block partition")
    return [index for index, size in enumerate(blocks) for _ in range(size)]


def _factor(h, order):
    """Root-free Cholesky. The usual lower factor is L diag(sqrt(d))."""
    n = len(h)
    lower = [[Q(i == j) for j in range(n)] for i in range(n)]
    pivots = []
    for j, q in enumerate(order):
        for i in range(j, n):
            r = h[order[i]][q] - sum(lower[i][k] * lower[j][k] * pivots[k]
                                     for k in range(j))
            if i == j:
                _require(r > 0, "nonpositive LDL pivot")
                pivots.append(r)
            else:
                lower[i][j] = r / pivots[j]
    return lower, pivots


def _blocks(lower, pivots, group):
    # T consists of the diagonal blocks of L. Solve B T = L by rows.
    # Then H = B (T diag(d) T^T) B^T with unit block diagonal in B.
    n = len(group)
    t = [[lower[i][j] if group[i] == group[j] else Q(0)
          for j in range(n)] for i in range(n)]
    b = [row[:] for row in lower]
    for row in b:
        for j in reversed(range(n)):
            row[j] -= sum(row[k] * t[k][j] for k in range(j + 1, n))
    diagonal = [[_dot([a * d for a, d in zip(u, pivots)], v) for v in t]
                for u in t]
    return b, diagonal


def _inverse(lower, pivots):
    n = len(pivots)
    inverse = []
    for j in range(n):
        col = [Q(i == j) for i in range(n)]
        for i in range(n):
            col[i] -= _dot(lower[i][:i], col[:i])
        for i in reversed(range(n)):
            col[i] = col[i] / pivots[i] - sum(lower[k][i] * col[k]
                                                for k in range(i + 1, n))
        inverse.append(col)  # Symmetric, so each column also gives a row.
    return inverse


def _binary64(x, damping, weights, grid, order):
    """Instrument ordinary unpivoted Cholesky and refactor each suffix."""
    n = len(order)
    h = [[0.0] * n for _ in order]
    for sample in x:
        for i in range(n):
            for j in range(n):
                h[i][j] += float(sample[i]) * float(sample[j])
    for i in range(n):
        h[i][i] += float(damping)
    result = {"rounded_h": [[Q(v) for v in row] for row in h], "pivots": []}
    w = [float(v) for v in weights]
    step = float(grid)
    for start, q in enumerate(order):
        active = order[start:]
        size = len(active)
        lower = [[0.0] * size for _ in active]
        for i, a in enumerate(active):
            for j in range(i + 1):
                r = h[a][active[j]]
                for k in range(j):
                    r -= lower[i][k] * lower[j][k]
                if i == j:
                    if start == 0:
                        result["pivots"].append(Q(r))
                    if r <= 0:
                        return dict(result, status="breakdown", suffix=start,
                                    index=i, residual=Q(r))
                    lower[i][j] = sqrt(r)
                else:
                    lower[i][j] = r / lower[j][j]
        dual = [1.0] + [0.0] * (size - 1)
        for i in range(size):
            for j in range(i):
                dual[i] -= lower[i][j] * dual[j]
            dual[i] /= lower[i][i]
        for i in reversed(range(size)):
            for j in range(i + 1, size):
                dual[i] -= lower[j][i] * dual[j]
            dual[i] /= lower[i][i]
        rounded = round(w[q] / step) * step
        coefficient = (w[q] - rounded) / dual[0]
        for i, feature in enumerate(active):
            w[feature] -= coefficient * dual[i]
        w[q] = rounded
    return dict(result, status="ok", quantized=[Q(v) for v in w])


def certify(x, damping, weights, order, grid, blocks, *, contrast=False):
    """Produce an exact certificate. Use integer or rational inputs only.

    The grid is uniform without saturation. Ties go to the even index.
    Optional contrasts require a finite binary64 trace.
    """
    x, damping, h = _design(x, damping)
    _require(type(weights) in (list, tuple) and type(contrast) is bool,
             "expected a weight vector and a boolean contrast flag")
    weights = [_number(v) for v in weights]
    grid = _number(grid)
    n = len(h)
    _require(len(weights) == n and grid > 0, "invalid weights or grid")
    group = _layout(n, order, blocks)
    lower, pivots = _factor(h, order)
    block_lower, block_diagonal = _blocks(lower, pivots, group)
    inverse = _inverse(lower, pivots)
    positions = [order.index(i) for i in range(n)]
    result = dict(kind="hessian", status="positive", x=x, damping=damping, h=h,
                  weights=weights, order=order, grid=grid, blocks=blocks,
                  lower=lower, pivots=pivots, block_lower=block_lower,
                  block_diagonal=block_diagonal,
                  inverse=[[inverse[i][j] for j in positions] for i in positions])
    w = weights[:]
    steps = []
    for k, q in enumerate(order):
        before = w[q]
        value = round(before / grid) * grid
        error = before - value
        dual = inverse[0]
        delta = [-error * v / dual[0] for v in dual]
        for j, change in zip(order[k:], delta):
            w[j] += change
        steps.append(dict(column=q, before=before, value=value, dual=dual,
                          delta=delta, loss=error**2 / dual[0]))
        # The inverse of the new principal submatrix is the Schur
        # complement of the first entry in the old inverse.
        inverse = [[a - row[0] * b / dual[0] for a, b in zip(row[1:], dual[1:])]
                   for row in inverse[1:]]
    result.update(steps=steps, quantized=w, binary64=None, loss=sum(s["loss"] for s in steps))
    if contrast:
        try:
            trace = _binary64(x, damping, weights, grid, order)
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("unrepresentable binary64 contrast") from exc
        result["binary64"] = trace
        if n == 2:
            (a, b), (_, c) = trace["rounded_h"]
            if a > 0 and a * c < b * b:
                # Primitive direction proportional to (b,-a).
                ratio = b / a
                trace["negative_direction"] = [Q(ratio.numerator), Q(-ratio.denominator)]
    return _encode(result)


def null_certificate(x, null):
    """Exhibit rank deficiency of an undamped Gram matrix."""
    x, damping, h = _design(x, 0)
    _require(type(null) in (list, tuple), "expected a vector")
    null = [_number(v) for v in null]
    _require(len(null) == len(h) and any(null) and all(_dot(row, null) == 0 for row in x),
             "invalid null vector")
    return _encode(dict(kind="hessian", status="singular", x=x,
                        damping=damping, h=h, null=null))


# Verification uses matrix products and direct stationarity equations.
# It never solves a rational linear system or updates a rational inverse.


def _keys(record, names):
    _require(type(record) is dict and set(record) == set(names), "unexpected fields")


def _rational(value):
    _require(type(value) is str and len(value) <= _MAX_RATIONAL_CHARS and
             re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value),
             "expected a rational string")
    result = Q(value)
    _require(str(result) == value, "noncanonical rational")
    return result


def _vector(values, n):
    _require(type(values) is list and len(values) == n, "vector shape")
    return [_rational(v) for v in values]


def _matrix(rows, n):
    _require(type(rows) is list and len(rows) == n, "matrix shape")
    return [_vector(row, n) for row in rows]


def _product(a, b):
    columns = _transpose(b)
    return [[_dot(row, col) for col in columns] for row in a]


def _check_factors(record, h, order, group):
    n = len(order)
    lower = _matrix(record["lower"], n)
    pivots = _vector(record["pivots"], n)
    block = _matrix(record["block_lower"], n)
    diagonal = _matrix(record["block_diagonal"], n)
    inverse = _matrix(record["inverse"], n)
    _require(all(d > 0 for d in pivots), "nonpositive pivot")
    for i in range(n):
        for j in range(n):
            if i <= j:
                _require(lower[i][j] == (i == j), "non-unit lower factor")
            if group[i] <= group[j]:
                _require(block[i][j] == (i == j), "non-unit block factor")
            if group[i] != group[j]:
                _require(diagonal[i][j] == 0, "off-block entry")
    ordered = [[h[i][j] for j in order] for i in order]
    weighted = [[a * pivots[j] for j, a in enumerate(row)] for row in lower]
    _require(_product(weighted, _transpose(lower)) == ordered, "LDL reconstruction")
    # Congruence by an invertible block factor transfers positive definiteness.
    _require(_product(_product(block, diagonal), _transpose(block)) == ordered,
             "block LDL reconstruction")
    identity = [[int(i == j) for j in range(n)] for i in range(n)]
    _require(_product(h, inverse) == identity, "incorrect inverse")


def _check_updates(record, h, weights, order, grid):
    n = len(order)
    w = weights[:]
    steps = record["steps"]
    _require(type(steps) is list and len(steps) == n, "wrong number of steps")
    total = Q(0)
    for k, step in enumerate(steps):
        _keys(step, ("column", "before", "value", "dual", "delta", "loss"))
        q = order[k]
        _require(type(step["column"]) is int and step["column"] == q, "wrong column")
        _require(_rational(step["before"]) == w[q], "wrong starting weight")
        value = _rational(step["value"])
        index = value / grid
        error = w[q] - value
        _require(index.denominator == 1 and
                 (2 * abs(error) < grid or (2 * abs(error) == grid and index % 2 == 0)),
                 "incorrect quantization")
        dual = _vector(step["dual"], n - k)
        delta = _vector(step["delta"], n - k)
        _require(dual[0] > 0 and delta[0] == -error, "pivot or constrained update")
        active = order[k:]
        for j, feature in enumerate(active):
            row = [h[feature][i] for i in active]
            _require(_dot(row, dual) == int(j == 0), "incorrect inverse column")
            _require(_dot(row, delta) == (-error / dual[0] if j == 0 else 0),
                     "violated stationarity")
            w[feature] += delta[j]
        loss = _rational(step["loss"])
        _require(loss * dual[0] == error**2, "incorrect step loss")
        total += loss
    _require(w == _vector(record["quantized"], n), "wrong final weights")
    change = [b - a for a, b in zip(weights, w)]
    energy = _dot(change, [_dot(row, change) for row in h])
    _require(energy == total == _rational(record["loss"]), "total loss mismatch")


def _same(value, target):
    if type(value) is not type(target):
        return False
    if type(target) is dict:
        return value.keys() == target.keys() and all(
            _same(value[k], v) for k, v in target.items())
    if type(target) is list:
        return len(value) == len(target) and all(_same(x, y) for x, y in zip(value, target))
    return value == target


def _check_trace(trace, x, damping, weights, grid, order):
    if trace is None:
        return
    _require(type(trace) is dict, "invalid floating-point trace")
    trace = trace.copy()
    try:
        expected = _binary64(x, damping, weights, grid, order)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("unrepresentable binary64 contrast") from exc
    h = expected["rounded_h"]
    if len(h) == 2 and h[0][0] > 0 and h[0][0] * h[1][1] < h[0][1] ** 2:
        v = _vector(trace.pop("negative_direction", None), 2)
        _require(_dot(v, [_dot(row, v) for row in h]) < 0, "no negative curvature")
    _require(_same(trace, _encode(expected)), "incorrect floating-point trace")


def verify(record):
    """Raise ValueError unless all claimed identities hold."""
    common = ("kind", "status", "x", "damping", "h")
    _require(type(record) is dict and record.get("kind") == "hessian", "wrong family")
    status = record.get("status")
    _require(status in ("singular", "positive"), "invalid status")
    positive = ("weights", "order", "grid", "blocks", "lower", "pivots",
                "block_lower", "block_diagonal", "inverse", "steps", "quantized",
                "loss", "binary64")
    _keys(record, common + (("null",) if status == "singular" else positive))
    raw = record["x"]
    _require(type(raw) is list and raw and type(raw[0]) is list and raw[0], "empty design")
    n = len(raw[0])
    x = [_vector(row, n) for row in raw]
    damping = _rational(record["damping"])
    _require(damping >= 0, "negative damping")
    h = _matrix(record["h"], n)
    gram = _product(_transpose(x), x)
    for i in range(n):
        gram[i][i] += damping
    _require(gram == h, "incorrect empirical Hessian")
    if status == "singular":
        v = _vector(record["null"], n)
        _require(damping == 0 and any(v) and all(_dot(row, v) == 0 for row in h),
                 "not an undamped null vector")
        return
    order = record["order"]
    group = _layout(n, order, record["blocks"])
    grid = _rational(record["grid"])
    _require(grid > 0, "nonpositive grid")
    weights = _vector(record["weights"], n)
    _check_factors(record, h, order, group)
    _check_updates(record, h, weights, order, grid)
    _check_trace(record["binary64"], x, damping, weights, grid, order)


def records():
    """Small exact examples including three distinct binary64 failures."""
    yield certify([[2, 1, 3, 0], [-1, 4, Q(1, 3), 2], [0, 5, 2, 1]],
                  Q(1, 8), [Q(2, 3), Q(-1, 4), Q(7, 4), Q(-5, 6)],
                  [2, 0, 3, 1], Q(1, 2), [2, 2])
    yield certify([[2, -1, 0], [2, 0, -1], [3, 1, 2], [0, 0, 1]],
                  0, [Q(-1, 2), Q(3, 2), Q(2, 5)], [0, 1, 2], 1, [1, 2])
    m = 2**27
    weights = [Q(1, 4), Q(5, 4)]
    # A single outlier amid small samples. Exact damping is lost on conversion.
    yield certify([[2*m, 2*m], [1, -1]] + [[0, 0]] * 14, 1, weights,
                  [0, 1], 1, [1, 1], contrast=True)
    # Both pivots stay positive, but rounding pushes the second weight to a tie.
    yield certify([[m, m], [0, 2]], 1, weights, [0, 1], 1, [1, 1], contrast=True)
    # Exact determinant one. The binary64 Gram has a negative direction.
    yield certify([[m, m + 1], [1, 1]], 0, weights, [0, 1], 1, [1, 1], contrast=True)
    yield null_certificate([[1, 2, 0], [3, 6, -1]], [2, -1, 0])
