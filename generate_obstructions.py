"""Emit exact counterexamples using minors, cofactors and a binary32 trace."""

import itertools
import json
import math
import struct
from fractions import Fraction


def minor(matrix, i, j):
    return [row[:j] + row[j + 1:] for k, row in enumerate(matrix) if k != i]


def determinant(matrix):
    if not matrix:
        return 1
    return sum((-1)**j * a * determinant(minor(matrix, 0, j))
               for j, a in enumerate(matrix[0]))


def pivots(h):
    previous = 1
    result = []
    for k in range(1, len(h) + 1):
        current = determinant([row[:k] for row in h[:k]])
        result.append(str(Fraction(current, previous)))
        if current <= 0:
            break
        previous = current
    return result


def gram(x, ridge):
    return [[2 * sum(a * b for a, b in zip(u, v)) + ridge * (i == j)
             for j, v in enumerate(x)] for i, u in enumerate(x)]


def breakdown(kind, h, ridge, direction, **extras):
    damped = [row.copy() for row in h]
    for i, row in enumerate(damped):
        row[i] += ridge
    return dict(kind=kind, h=h, ridge=ridge, direction=direction,
                pivots=pivots(h), repaired=pivots(damped), **extras)


def ordering(x):
    h = gram(x, 1)
    w = [Fraction(m, 10) for m in (9, 6, 6)]

    def outcome(z):
        diff = [a - b for a, b in zip(w, z)]
        cost = sum(a * b * hij for a, row in zip(diff, h) for b, hij in zip(diff, row))
        return cost, z

    def path(policy):
        free = [0, 1, 2]
        state = w.copy()
        order, errors = [], []
        while free:
            matrix = [[h[i][j] for j in free] for i in free]
            # The determinant cancels in both the ordering and the update.
            cofactor = [[(-1)**(i + j) * determinant(minor(matrix, i, j))
                         for j in range(len(free))] for i in range(len(free))]
            residual = [state[j] - round(state[j]) for j in free]
            if policy is None:
                p = min(range(len(free)), key=lambda i: residual[i]**2 / cofactor[i][i])
            else:
                p = free.index(policy[len(order)])
            for j, q in enumerate(free):
                state[q] -= residual[p] * cofactor[p][j] / cofactor[p][p]
            order.append(free.pop(p))
            errors.append(str(residual[p]))
        cost, z = outcome(list(map(int, state)))
        return dict(order=order, errors=errors, z=z, cost=str(cost))

    routes = [path(p) for p in itertools.permutations(range(3))]
    optimum, z = min(outcome(z) for z in itertools.product(range(-1, 3), repeat=3))
    return dict(kind="order", x=x, h=h, w=list(map(str, w)), ridge=1, paths=routes,
                greedy=path(None)["order"], act=sorted(range(3), key=lambda i: -h[i][i]),
                optimum=dict(z=z, cost=str(optimum)))


def trace(a, b, c):
    words = []

    def narrow(x):
        bits = struct.pack(">f", x)
        words.append(bits.hex())
        return struct.unpack(">f", bits)[0]

    root = narrow(math.sqrt(a))
    off = narrow(b / root)
    square = narrow(off * off)
    last = narrow(c - square)
    if last < 0:
        # Record the invalid square root's class, independent of NaN payload.
        words.append("qNaN")
    else:
        narrow(math.sqrt(last))
    return words


def cancellation():
    # H = (347,348)^T (347,348) + 589 * (1,1)^T (1,1).
    a, b, c = (u * v + 589 for u, v in ((347, 347), (347, 348), (348, 348)))
    h = [[a, b], [b, c]]
    det = determinant(h)
    # kappa = lambda_max^2 / det
    t = a + c
    floor = (t**2 - 2 * det + math.isqrt(t**2 * (t**2 - 4 * det))) // (2 * det)
    return dict(kind="binary32", h=h, det=det, pivots=pivots(h), kappa_floor=floor,
                ridge=1, trace=trace(a, b, c), damped_trace=trace(a + 1, b, c + 1))


def main():
    x = [[-1, 1], [2, -2], [2, 1]]
    y = [[1], [2]]
    indefinite = [[2, 0, 0], [0, 2, 3], [0, 3, 2]]
    rows = [breakdown("singular", gram(y, 0), 1, [2, -1], x=y),
            breakdown("singular", gram(x, 0), 1, [2, 1, 0], x=x),
            breakdown("indefinite", indefinite, 2, [0, 1, -1]),
            ordering(x), cancellation()]
    for row in rows:
        print(json.dumps(row, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
