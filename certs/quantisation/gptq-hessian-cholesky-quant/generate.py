"""Emit exact OBQ certificates as canonical JSON lines, ordered by dimension."""

import json
from fractions import Fraction as F


def design(n, kind):
    if kind == "stiff":
        x = [[(-1)**i * (F(1, 2) + F(int(i == j), 16384)) for j in range(n)]
             for i in range(n)]
        return x, F(1, 2**24)
    if kind == "diagonal":
        x = [[F(i + 1, 2) if i == j else F(0) for j in range(n)] for i in range(n)]
        return x, F(1, 2)
    samples = n + 1 if kind == "dense" else max(1, n // 2)
    # The leading square of 2X reduces to the identity modulo two.
    x = []
    for i in range(n):
        row = []
        for j in range(samples):
            value = ((i + 3) * (j + 2) + i*i + n + j*j) % 11 - 5
            row.append(F(2 * value + (i == j), 2))
        x.append(row)
    return x, F(3, 8) if kind == "dense" else F(1, 16)


def rows(n):
    return [[F(((11*i + 7*n + 13*r) % 35) - 17, 8) for i in range(n)]
            for r in range(3)]


def inverse(h):
    """Gauss-Jordan on [H | I]. Every leading pivot is positive for SPD H."""
    n = len(h)
    a = [row + [F(int(i == j)) for j in range(n)] for i, row in enumerate(h)]
    for j in range(n):
        pivot = a[j][j]
        if pivot <= 0:
            raise ArithmeticError("nonpositive elimination pivot")
        a[j] = [v / pivot for v in a[j]]
        for i, row in enumerate(a):
            if i != j and row[j]:
                a[i] = [v - row[j] * t for v, t in zip(row, a[j])]
    return [row[n:] for row in a]


def factor(g):
    """Compute G = U^T D U by matching entries, one upper row at a time."""
    n = len(g)
    u = [[F(0)] * n for _ in range(n)]
    d = []
    for i in range(n):
        for j in range(i, n):
            t = g[i][j] - sum(d[k] * u[k][i] * u[k][j] for k in range(i))
            if j == i:
                if t <= 0:
                    raise ArithmeticError("nonpositive inverse pivot")
                d.append(t)
            u[i][j] = t / d[i]
    return u, d


def remove(g, q):
    keep = [i for i in range(len(g)) if i != q]
    return [[g[i][j] - g[i][q] * g[q][j] / g[q][q] for j in keep] for i in keep]


def single(h, g, w, q):
    delta = w[q] - round(w[q])
    return dict(q=q, delta=delta,
                step=[-delta * row[q] / g[q][q] for row in g],
                loss=delta**2 / (2 * g[q][q]), rtn=h[q][q] * delta**2 / 2,
                reduced=remove(g, q))


def sweep(g, start):
    """Eager compensation from the shrinking inverse, independent of U and D."""
    states = [start]
    losses = [F(0)] * len(start)
    for q in range(len(g)):
        new = []
        for r, row in enumerate(states[-1]):
            delta = row[q] - round(row[q])
            losses[r] += delta**2 / (2 * g[0][0])
            new.append(row[:q] + [v - delta * c / g[0][0]
                                  for v, c in zip(row[q:], g[0])])
        states.append(new)
        g = remove(g, 0)
    return states, losses


def system(n, kind):
    x, ridge = design(n, kind)
    w = rows(n)
    h = [[2 * sum(a * b for a, b in zip(left, right)) + ridge * (i == j)
          for j, right in enumerate(x)] for i, left in enumerate(x)]
    g = inverse(h)
    u, d = factor(g)
    states, losses = sweep(g, w)
    return dict(n=n, kind=kind, x=x, ridge=ridge, w=w, h=h, inverse=g, u=u, d=d,
                singles=[single(h, g, w[0], q) for q in range(n)],
                states=states, losses=losses)


if __name__ == "__main__":
    for size in range(1, 13):
        for family in ("dense", "thin", "diagonal", "stiff"):
            print(json.dumps(system(size, family), default=str,
                             sort_keys=True, separators=(",", ":")))
