"""Emit algebra.jsonl from closed forms without simulating the memory stream."""

import json
from fractions import Fraction as Q
from math import comb


def memory(d, m):
    # Reflect the first m coordinate axes across (1, ..., d)^perp and rescale.
    squared = d * (d + 1) * (2 * d + 1) // 6
    scales = [Q(i + 2, i + 3) for i in range(m)]
    keys = [[s * (int(i == j) - Q(2 * (i + 1) * (j + 1), squared))
             for j in range(d)] for i, s in enumerate(scales)]
    old = [[(-1)**(i + a) * Q((i + 1)**(a + 1), a + 2)
            for a in range(3)] for i in range(m)]
    new = [[Q(i + 5, 3), -Q(i + 4, 5), Q(2 * i + 3, 7)] for i in range(m)]

    # The dual keys solve the interpolation problem on the occupied subspace.
    dual = [[x / (s * s) for x in k] for k, s in zip(keys, scales, strict=True)]

    def interpolate(values):
        return [[sum(values[i][a] * dual[i][j] for i in range(m))
                 for j in range(d)] for a in range(3)]

    sums = [[old[i][a] + new[i][a] for a in range(3)] for i in range(m)]
    return dict(kind="memory", keys=keys, beta=[1 / s**2 for s in scales],
                old=old, new=new, first=interpolate(old),
                delta=interpolate(new), hebb=interpolate(sums))


def capacity(d):
    # The d-th finite difference annihilates degrees below d. Remove the
    # common factor x in each sample with the reciprocal factor in c.
    nodes = [Q(i + 1, d + 2) for i in range(d + 1)]
    keys = [[x**p for p in range(1, d + 1)] for x in nodes]
    values = [[x**p for p in range(d + 1, 2 * d + 1)] for x in nodes]
    c = [(-1)**(d - i) * comb(d, i) / x for i, x in enumerate(nodes)]
    residual = [sum(a * x**p for a, x in zip(c, nodes, strict=True))
                for p in range(d + 1, 2 * d + 1)]
    return dict(kind="capacity", keys=keys, values=values, c=c, residual=residual)


def spectrum(d, rate):
    key = [Q((-1)**i * (2 * i + 1), i + 3) for i in range(d)]
    norm2 = sum(x**2 for x in key)
    eigenvalue = 1 - rate
    basis = [key]
    for i in range(1, d):
        row = [Q(0)] * d
        row[i - 1], row[i] = key[i], -key[i - 1]
        basis.append(row)
    h = [[int(i == j) + (eigenvalue - 1) * x * y / norm2
          for j, y in enumerate(key)] for i, x in enumerate(key)]
    record = dict(kind="spectrum", key=key, beta=rate / norm2, H=h,
                  basis=basis, eigenvalue=eigenvalue)
    if rate > 2:
        # Initial state has rows k^T and -2 k^T.
        record["growth_norm2"] = [5 * norm2 * eigenvalue**(2 * t) for t in range(33)]
    return record


def main():
    def emit(record):
        print(json.dumps(record, sort_keys=True, separators=(",", ":"), default=str))

    for d in range(1, 9):
        for m in range(1, d + 1):
            emit(memory(d, m))
        emit(capacity(d))
        for rate in map(Q, ("-1", "0", "1/2", "1", "3/2", "2", "5/2")):
            emit(spectrum(d, rate))


if __name__ == "__main__":
    main()
