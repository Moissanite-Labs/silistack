"""Replay matrix certificates in singular coordinates and via the right Gram matrix."""

import json
from copy import deepcopy
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path


# Coverage is part of the certificate. Do not infer it from the file under test.
CASES = (
    (1, 1, [1]), (1, 3, [Q(7, 5)]), (4, 1, [2]),
    (2, 2, [1, Q(1, 10000)]), (3, 2, [Q(4, 5), Q(3, 5)]), (3, 4, [2, 2, 2]),
    (4, 3, [Q(5, 2), Q(9, 5), 1]), (2, 4, [Q(3, 2), 0]), (3, 3, [1, Q(1, 3), 0]),
    (4, 3, [0, 0, 0]), (3, 5, [Q(5, 4), Q(3, 4), 0]), (4, 4, [1, 1, 1, 1]),
)
COEFFICIENTS = {
    "cubic": (Q(3, 2), Q(-1, 2), Q(0)),
    "pade5": (Q(15, 8), Q(-5, 4), Q(3, 8)),
    "muon": (Q(6889, 2000), Q(-191, 40), Q(4063, 2000)),
    "custom": (Q(2, 7), Q(3, 7), Q(-5, 7)),
}
FIELDS = {"shape", "sigma", "u", "v", "x", "polar", "frob2", "nuclear"} | set(COEFFICIENTS)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rational(token):
    require(type(token) is str, "rational must be a string")
    value = Q(token)
    require(str(value) == token, "noncanonical rational")
    return value


def matrix(entries, m, n):
    require(type(entries) is list and len(entries) == m, "row count")
    require(all(type(row) is list and len(row) == n for row in entries), "column count")
    return [[rational(x) for x in row] for row in entries]


def transpose(a):
    return list(zip(*a))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mul(a, b):
    cols = transpose(b)
    return [[dot(row, col) for col in cols] for row in a]


def inner(a, b):
    return sum(dot(x, y) for x, y in zip(a, b, strict=True))


def diag(m, n, values):
    return [[values[i] if i == j else 0 for j in range(n)] for i in range(m)]


def rank(a):
    # Eliminate without normalizing pivots. This check uses the original coordinates.
    rows = a[:]
    for j in range(len(a[0])):
        pivot = next((row for row in rows if row[j]), None)
        if pivot is not None:
            rows.remove(pivot)
            rows = [[pivot[j] * x - row[j] * y for x, y in zip(row, pivot)]
                    for row in rows]
    return len(a) - len(rows)


def bases(u, v):
    m, n = len(u), len(v)
    require(mul(transpose(u), u) == diag(m, m, [1] * m), "U orthogonality")
    require(mul(transpose(v), v) == diag(n, n, [1] * n), "V orthogonality")
    # Recover the defining equations without forming either inverse.
    w = [k if k % 2 else -k for k in range(1, m + 1)]
    for i in range(m):
        for j in range(m):
            require((int(i == j) - u[i][j]) * dot(w, w) == 2 * w[i] * w[j],
                    "Householder equation")
    # (n + 1)(I - V) = S(I + V), S_ij = i - j.
    plus = [[v[i][j] + int(i == j) for j in range(n)] for i in range(n)]
    minus = [[2 * int(i == j) - plus[i][j] for j in range(n)] for i in range(n)]
    skew = [[i - j for j in range(n)] for i in range(n)]
    require(mul(skew, plus) == [[(n + 1) * x for x in row] for row in minus],
            "Cayley equation")


def optimality(row, x, polar, sigma, u, v, r):
    m, n = len(u), len(v)
    nuclear = rational(row["nuclear"])
    f2 = rational(row["frob2"])
    require(nuclear == sum(sigma) == inner(x, polar), "polar pairing")
    require(f2 == inner(x, x) == dot(sigma, sigma), "squared Frobenius norm")
    support = [int(s > 0) for s in sigma]
    coordinates = mul(mul(transpose(u), polar), v)
    require(coordinates == diag(m, n, support), "polar partial isometry")
    require(rank(polar) == r, "polar rank")

    # Drop one active mode at full rank, or fill a missing one at deficient rank.
    # A rectangular diagonal with entries in {0,1} is a contraction.
    competitor = support[:]
    full = r == min(m, n)
    competitor[r - 1 if full else r] = int(not full)
    alt = mul(mul(u, diag(m, n, competitor)), transpose(v))
    require(alt != polar, "distinct admissible competitor")
    loss = nuclear - inner(x, alt)
    require(loss == (sigma[-1] if full else 0), "competitor pairing")
    if not r:
        require(f2 == nuclear == 0, "zero gradient")
        return

    squares = [s * s / f2 for s in sigma]
    require(sum(squares) == 1 and 0 < max(squares) <= 1 < 3, "normalization")
    require((max(squares) == 1) == (r == 1), "rank-one saturation")
    for a, b, c in (COEFFICIENTS[name] for name in ("cubic", "pade5", "muon")):
        require(all(a + y * (b + y * c) > 0 for y in squares), "normalized multiplier")

    # SGD pairing squared is <X,X>^2 / ||X||_F^2 even when ||X||_F is irrational.
    gain2 = nuclear**2 / f2
    require(1 <= gain2 <= r and (gain2 > 1) == (r > 1), "SGD comparison")
    require((gain2 == r) == (sigma[0] == sigma[r - 1]), "equal spectrum")
    norm = Q(isqrt(f2.numerator), isqrt(f2.denominator))
    if norm * norm == f2:
        sgd = [[e / norm for e in line] for line in x]
        require(inner(sgd, sgd) == 1 and inner(x, sgd) == norm, "normalized SGD")


def verify(row, case):
    m, n, expected = case
    require(type(row) is dict and row.keys() == FIELDS, "fields")
    require(row["shape"] == [m, n] and all(type(z) is int for z in row["shape"]), "shape")
    require(type(row["sigma"]) is list, "spectrum type")
    sigma = [rational(s) for s in row["sigma"]]
    require(sigma == expected, "spectrum")
    u, v = matrix(row["u"], m, m), matrix(row["v"], n, n)
    x, polar = matrix(row["x"], m, n), matrix(row["polar"], m, n)
    bases(u, v)
    require(mul(mul(transpose(u), x), v) == diag(m, n, sigma), "SVD")
    r = sum(s > 0 for s in sigma)
    require(rank(x) == r, "input rank")
    optimality(row, x, polar, sigma, u, v, r)

    gram = mul(transpose(x), x)
    for name, (a, b, c) in COEFFICIENTS.items():
        y = matrix(row[name], m, n)
        # Horner form X(aI + (bI + cG)G), G = X^T X.
        mid = [[b * int(i == j) + c * gram[i][j] for j in range(n)] for i in range(n)]
        factor = mul(mid, gram)
        for i in range(n):
            factor[i][i] += a
        require(y == mul(x, factor), f"{name} right Gram evaluation")
        signed = [a * s + b * s**3 + c * s**5 for s in sigma]
        require(mul(mul(transpose(u), y), v) == diag(m, n, signed), f"{name} decoupling")
        require(rank(y) == sum(t != 0 for t in signed) <= r, f"{name} rank")
        # Include the surplus left/right null vectors in rectangular systems.
        require(all(not any(line) for line in mul(transpose(u), y)[r:]), "left kernel")
        require(all(not any(line[r:]) for line in mul(y, v)), "right kernel")


def damaged_fields(fields):
    """Perturb every scalar leaf individually, preserving the original container."""
    for key in sorted(FIELDS):
        value = fields[key]
        if key in {"frob2", "nuclear"}:
            yield key, str(Q(value) + 1)
        elif key in {"shape", "sigma"}:
            for i, entry in enumerate(value):
                changed = value[:]
                changed[i] = entry + 1 if key == "shape" else str(Q(entry) + 1)
                yield key, changed
        else:
            for i, row in enumerate(value):
                for j, entry in enumerate(row):
                    changed = deepcopy(value)
                    changed[i][j] = str(Q(entry) + 1)
                    yield key, changed


def mutations(row, case):
    rejected = 0
    for key, value in damaged_fields(row):
        try:
            verify({**row, key: value}, case)
        except ValueError:
            rejected += 1
        else:
            raise RuntimeError(f"undetected matrix mutation in {key}")
    return rejected


def main():
    path = Path(__file__).resolve().parent / "data" / "matrices.jsonl"
    lines = path.read_bytes().decode("ascii").splitlines(keepends=True)
    require(len(lines) == len(CASES), "matrix coverage")
    rejected = 0
    for line, case in zip(lines, CASES):
        row = json.loads(line)
        require(line == json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n",
                "noncanonical matrix JSON")
        verify(row, case)
        rejected += mutations(row, case)
    print(f"PASS matrices={len(lines)} decouplings={len(lines) * len(COEFFICIENTS)} "
          f"residual=0 mutations_rejected={rejected}")


if __name__ == "__main__":
    main()
