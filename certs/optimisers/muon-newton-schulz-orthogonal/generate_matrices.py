"""Construct exact singular systems and evaluate the polynomial via the left Gram matrix."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def householder(m):
    w = [(-1)**i * (i + 1) for i in range(m)]
    scale = F(2, sum(x * x for x in w))
    return [[int(i == j) - scale * x * y for j, y in enumerate(w)]
            for i, x in enumerate(w)]


def cayley(n):
    """Row-reduce [I + S | I - S], with S skew-symmetric."""
    rows = []
    for i in range(n):
        rows.append([int(i == j) + sign * F(i - j, n + 1)
                     for sign in (1, -1) for j in range(n)])
    # Every leading principal block of I + S has positive definite symmetric part.
    for i in range(n):
        pivot = rows[i][i]
        rows[i] = [x / pivot for x in rows[i]]
        for j in range(n):
            if i != j:
                rows[j] = [x - rows[j][i] * y for x, y in zip(rows[j], rows[i])]
    return [row[n:] for row in rows]


def synthesize(u, values, v):
    return [[sum(s * left[k] * right[k] for k, s in enumerate(values))
             for right in v] for left in u]


def product(a, b):
    return [[sum(val * b[k][j] for k, val in enumerate(row))
             for j in range(len(b[0]))] for row in a]


def pack(matrix):
    return [[str(x) for x in row] for row in matrix]


def record(m, n, spectrum):
    d = list(map(F, spectrum.split()))
    u, v = householder(m), cayley(n)
    x = synthesize(u, d, v)
    q = synthesize(u, [int(s > 0) for s in d], v)
    gram = product(x, list(zip(*x)))
    x3 = product(gram, x)
    x5 = product(gram, x3)

    def evaluate(a, b, c, denom):
        return pack([[(a * x[i][j] + b * x3[i][j] + c * x5[i][j]) / denom
                      for j in range(n)] for i in range(m)])

    return {
        "shape": [m, n], "sigma": list(map(str, d)),
        "u": pack(u), "v": pack(v), "x": pack(x), "polar": pack(q),
        "nuclear": str(sum(d)), "frob2": str(sum(s**2 for s in d)),
        "cubic": evaluate(3, -1, 0, 2), "pade5": evaluate(15, -10, 3, 8),
        "muon": evaluate(34445, -47750, 20315, 10000),
        "custom": evaluate(2, 3, -5, 7),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "matrices.jsonl")
    destination = parser.parse_args().output
    cases = [
        (1, 1, "1"), (1, 3, "7/5"), (4, 1, "2"),
        (2, 2, "1 1/10000"), (3, 2, "4/5 3/5"), (3, 4, "2 2 2"),
        (4, 3, "5/2 9/5 1"), (2, 4, "3/2 0"), (3, 3, "1 1/3 0"),
        (4, 3, "0 0 0"), (3, 5, "5/4 3/4 0"), (4, 4, "1 1 1 1"),
    ]
    with destination.open("w", encoding="ascii", newline="\n") as out:
        for dims in cases:
            out.write(json.dumps(record(*dims), sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
