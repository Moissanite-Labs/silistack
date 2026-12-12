"""Exact thin SVD certificates for a matrix of cache rows.

For any competitor of rank at most r, let P project onto its row space.
Its squared error is at least ||K - KP||². The energy retained by KP is
sum_i sigma_i² ||P v_i||². Each coefficient lies in [0,1] and their
sum is at most r by orthonormality. This gives the leading r terms as
an upper bound on retained energy. The checked truncation attains it.
"""

import re
from fractions import Fraction


def _number(value):
    if type(value) is not str or not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value):
        raise ValueError("expected a rational string")
    x = Fraction(value)
    if str(x) != value:
        raise ValueError("noncanonical rational")
    return x


def _vector(values, width=None):
    if type(values) is not list or not values or (width is not None and len(values) != width):
        raise ValueError("invalid vector width")
    return [_number(v) for v in values]


def _matrix(rows, width=None):
    if type(rows) is not list or not rows:
        raise ValueError("expected a nonempty matrix")
    first = _vector(rows[0], width)
    return [first] + [_vector(row, len(first)) for row in rows[1:]]


def _strings(rows):
    return [[str(x) for x in row] for row in rows]


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _transpose(a):
    return [list(col) for col in zip(*a, strict=True)]


def _product(a, b):
    cols = _transpose(b)
    return [[_dot(row, col) for col in cols] for row in a]


def _scale_columns(a, scales):
    return [[x * s for x, s in zip(row, scales, strict=True)] for row in a]


def _identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def _residual(a, b):
    return [[x - y for x, y in zip(row, other, strict=True)]
            for row, other in zip(a, b, strict=True)]


def _logits(queries, keys, truncated, errors):
    squared, bounds, slack = [], [], []
    norms = [_dot(row, row) for row in errors]
    for q in queries:
        q2 = _dot(q, q)
        changes = [_dot(q, k) - _dot(q, kr)
                   for k, kr in zip(keys, truncated, strict=True)]
        limits = [q2 * norm for norm in norms]
        gaps = []
        for change, limit, e in zip(changes, limits, errors, strict=True):
            gap = limit - change ** 2
            # A division-free sum of squares also works for the zero query.
            orthogonal = [q2 * x - change * y for x, y in zip(e, q, strict=True)]
            if gap < 0 or q2 * gap != _dot(orthogonal, orthogonal):
                raise ValueError("failed logit bound")
            gaps.append(gap)
        squared.append([change ** 2 for change in changes])
        bounds.append(limits)
        slack.append(gaps)
    return {"logit_squared": _strings(squared), "bound_squared": _strings(bounds),
            "slack": _strings(slack)}


def certify(inputs):
    """Validate K = U diag(sigma) V^T and return exact claims for the given queries.

    Supply matrices by rows, with canonical rational strings for entries
    and an integer rank between zero and the number of singular values.
    A zero matrix is excluded because its captured fraction is undefined.
    """
    if type(inputs) is not dict or set(inputs) != {"K", "U", "sigma", "V", "rank", "queries"}:
        raise ValueError("invalid spectrum inputs")
    k = _matrix(inputs["K"])
    sigma = _vector(inputs["sigma"])
    s = len(sigma)
    r = inputs["rank"]
    if type(r) is not int or not 0 <= r <= s:
        raise ValueError("invalid truncation rank")
    if sigma[-1] < 0 or sigma != sorted(sigma, reverse=True):
        raise ValueError("expected descending nonnegative singular values")
    m, n = len(k), len(k[0])
    u, v = _matrix(inputs["U"], s), _matrix(inputs["V"], s)
    queries = _matrix(inputs["queries"], n)
    if len(u) != m or len(v) != n or s > min(m, n):
        raise ValueError("invalid thin factor dimensions")
    vt = _transpose(v)
    identity = _identity(s)
    if _product(_transpose(u), u) != identity or _product(vt, v) != identity:
        raise ValueError("singular vectors must be orthonormal")
    if _product(_scale_columns(u, sigma), vt) != k:
        raise ValueError("factorization does not reconstruct the cache")

    # Associate K^T (K V) to avoid forming the full channel Gram matrix.
    spectrum = [x ** 2 for x in sigma]
    kv = _product(k, v)
    if _product(_transpose(k), kv) != _scale_columns(v, spectrum):
        raise ValueError("invalid Gram eigenpairs")
    truncated = _product(_scale_columns(u, sigma[:r] + [0] * (s - r)), vt)
    projection = [[_dot(row[:r], col[:r]) for col in v] for row in kv]
    if truncated != projection:
        raise ValueError("truncation differs from the projected cache")
    errors = _residual(k, truncated)
    total, tail = sum(spectrum), sum(spectrum[r:])
    if not total:
        raise ValueError("zero cache energy")
    for matrix, expected in ((k, total), (truncated, total - tail), (errors, tail)):
        if sum(_dot(row, row) for row in matrix) != expected:
            raise ValueError("incorrect Frobenius energy")
    return {
        "gram_spectrum": [str(x) for x in spectrum] + ["0"] * (n - s),
        "truncation": _strings(truncated),
        "total_energy": str(total),
        "tail_energy": str(tail),
        "capture": str((total - tail) / total),
        **_logits(queries, k, truncated, errors),
    }


def verify(record):
    """Check the supplied rational factors and every claimed value."""
    if (type(record) is not dict or set(record) != {"kind", "name", "inputs", "claims"}
            or record["kind"] != "spectrum" or type(record["name"]) is not str
            or not record["name"]):
        raise ValueError("invalid spectrum record")
    if certify(record["inputs"]) != record["claims"]:
        raise ValueError("incorrect spectrum claims")


def _basis(size, width, offset):
    """Compose rational plane rotations from the Cayley parameter t."""
    rows = _identity(size)
    for i in reversed(range(size - 1)):
        t = (Fraction(1, 2), Fraction(1, 3), Fraction(2, 3))[(i + offset) % 3]
        a, b = (1 - t**2) / (1 + t**2), 2 * t / (1 + t**2)
        for j in range(size):
            x, y = rows[i][j], rows[i + 1][j]
            rows[i][j], rows[i + 1][j] = a * x - b * y, b * x + a * y
    return [row[:width] for row in rows]


def _example(name, m, n, diagonal, rank):
    sigma = list(map(Fraction, diagonal))
    s = len(sigma)
    u, v = _basis(m, s, 0), _basis(n, s, 1)
    k = [[sum(x[i] * sigma[i] * y[i] for i in range(s)) for y in v] for x in u]
    # If any energy is dropped, align the first query with token zero's
    # residual. Tilt the second by a perpendicular component for strictness.
    start = rank if rank < s else 0
    q = [sum(u[0][i] * sigma[i] * y[i] for i in range(start, s)) for y in v]
    tilted = [q[0] - q[1], q[1] + q[0], *q[2:]]
    inputs = {"K": _strings(k), "U": _strings(u), "V": _strings(v),
              "sigma": list(map(str, sigma)), "rank": rank, "queries": _strings([q, tilted])}
    return {"kind": "spectrum", "name": name, "inputs": inputs, "claims": certify(inputs)}


def records():
    """Deterministic rectangular, tied, thin and endpoint examples."""
    return [
        _example("tall", 4, 3, [5, 3, 1], 1),
        _example("wide", 3, 5, [4, "3/2", "1/2"], 2),
        _example("tied", 4, 4, [3, 2, 2, 0], 2),
        _example("thin", 5, 4, ["7/3", 1], 1),
        _example("rank-zero", 3, 2, [3, 1], 0),
        _example("full-rank", 2, 3, ["5/2", "1/2"], 2),
    ]
