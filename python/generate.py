"""Deterministically emit the reference corpus, independently of either verifier."""

from fractions import Fraction as Q
from itertools import combinations
from sys import stdout


def emit(tag, *fields):
    def flatten(x):
        if isinstance(x, (tuple, list)):
            for part in x:
                yield from flatten(part)
        else:
            z = Q(x)
            if max(abs(z.numerator), z.denominator) >= 2**63:
                raise ValueError("field exceeds format bounds")
            yield str(z)

    line = tag + " " + " ".join(flatten(fields)) + "\n"
    if len(line) > 8192:
        raise ValueError("oversize record")
    stdout.buffer.write(line.encode("ascii"))


def dot(v, w):
    return sum((x * y for x, y in zip(v, w, strict=True)), Q(0))


def gram(x, ridge=0):
    columns = list(zip(*x, strict=True))
    return [[dot(u, v) + ridge * (i == j) for j, v in enumerate(columns)]
            for i, u in enumerate(columns)]


def block(a, b):
    return ([list(row) + [0] * len(b) for row in a]
            + [[0] * len(a) + list(row) for row in b])


def diagonal(d):
    return [[v * (i == j) for j in range(len(d))] for i, v in enumerate(d)]


def solve(h, rhs):
    """Forward elimination on an augmented system, followed by substitution."""
    n = len(h)
    a = [list(map(Q, row)) + [Q(t)] for row, t in zip(h, rhs, strict=True)]
    for i in range(n):
        if a[i][i] <= 0:
            raise ValueError("bad generating matrix")
        for j in range(i + 1, n):
            ratio = a[j][i] / a[i][i]
            a[j] = [x - ratio * y for x, y in zip(a[j], a[i], strict=True)]
    z = [0] * n
    for i in reversed(range(n)):
        z[i] = (a[i][-1] - dot(a[i][i+1:n], z[i+1:])) / a[i][i]
    return z, [row[i] for i, row in enumerate(a)]


def pivots(h):
    return solve(h, [0] * len(h))[1]


def mask(m):
    return sum(1 << i for i in m)


def compensate(h, w, m):
    keep = [i for i in range(len(h)) if i not in m]
    hh = [[h[i][j] for j in keep] for i in keep]
    rhs = [sum(h[i][j] * w[j] for j in m) for i in keep]
    delta = [-t for t in w]
    for i, z in zip(keep, solve(hh, rhs)[0], strict=True):
        delta[i] = z
    loss = dot(delta, [dot(row, delta) for row in h]) / 2
    return delta, loss


def obs(h, w, m, tag="OBS"):
    m = sorted(m)
    if len(set(m)) != len(m) or any(i < 0 or i >= len(w) for i in m):
        raise ValueError("invalid pruning indices")
    d, loss = compensate(h, w, m)
    schur = []
    for i in m:
        unit = [int(j == i) for j in range(len(h))]
        column, _ = compensate(h, unit, m)
        schur.append([-dot(h[j], column) for j in m])
    emit(tag, len(h), mask(m), h, w, pivots(h), d, schur, loss)


PAIRS = list(combinations(range(4), 2))


def pair(h, w, tag="PAIR"):
    # Find the greedy continuation by minimizing total cost conditional on
    # the first deletion. Both verifiers separately execute the downdates.
    costs = {p: compensate(h, w, p)[1] for p in PAIRS}
    best = min(PAIRS, key=costs.get)
    first = min(range(4), key=lambda i: compensate(h, w, [i])[1])
    greedy = min((p for p in PAIRS if first in p), key=costs.get)
    second, = set(greedy) - {first}
    emit(tag, h, w, pivots(h), list(costs.values()), mask(best), first, second,
         costs[greedy])


def independent(h, w):
    costs = {}
    for a in PAIRS:
        for b in PAIRS:
            m = (*a, b[0] + 4, b[1] + 4)
            costs[m] = compensate(h, w, m)[1]
    best = min(costs, key=costs.get)
    emit("BLOCK", h, w, pivots(h), list(costs.values()), mask(best), costs[best])


def ridge(x, v, a, b):
    ha, hb = gram(x, a), gram(x, b)
    basis = diagonal([1] * 4)
    emit("RIDGE", x, gram(x), v, a, b, pivots(ha), pivots(hb),
         [solve(ha, e)[0] for e in basis], [solve(hb, e)[0] for e in basis])


def packed(m, k):
    values = [-32768, 32767, -1, 1, -123, 789, 30000, -30000, 7]
    x = [values[(j * 5) % len(values)] for j in range(k)]
    w, meta, vals = [], [], []
    for row in range(m):
        dense = [0] * k
        codes = [0] * ((k + 7) // 8)
        for group in range(k // 4):
            index = group + row * (k // 4)
            i, j = PAIRS[index % len(PAIRS)]
            codes[group // 2] |= (i + 4 * j) << (4 * (group % 2))
            for t in (i, j):
                z = values[len(vals) % len(values)]
                vals.append(z)
                dense[4 * group + t] = z
        meta.extend(codes)
        w.append(dense)
    emit("PACK", m, k, w, meta, vals, x, [dot(r, x) for r in w])


def main():
    obs([[Q(3, 5)]], [Q(-5, 3)], [])
    obs([[2]], [-3], [0])
    obs([[2, 1], [1, 3]], [2, -1], [1])
    obs([[3, -1], [-1, 2]], [1, 2], [0, 1])
    for t in range(8):
        n = 3 + t % 6
        x = [[((i + 2) * (j + 3) + t) % 7 - 3 for j in range(n)]
             for i in range(3)]
        h = gram(x, Q(t + 1, 2))
        w = [Q((-1)**j * (j + t), t + 2) for j in range(n)]
        obs(h, w, list(range(t % 2, n, 2)))

    weights = [1, 2, 3, 4]
    mag = diagonal([1000, 1000, 1000, 100])
    mag[1][2] = mag[2][1] = 999
    obs(mag, weights, [1], "MAG")
    pair(diagonal([1] * 4), [1, 1, -1, 1])
    pair(diagonal([4, 3, 2, 1]), [0, -2, 0, 3])
    for t in range(10):
        x = [[((t + 2 * j + 1) * (i + 1) + j) % 9 - 4 for j in range(4)]
             for i in range(3)]
        pair(gram(x, Q(t + 1, 3)), [Q(t - 2 * i, i + 1) for i in range(4)])

    gap = gram([[4, 4, -1, 1], [-4, 3, -3, -2]], 1)
    pair(gap, weights, "GAP")
    q = 13840
    ill = gram([[q, q + 1], [1, 1]])
    pair(block(ill, diagonal([2, 3])), weights, "ILL")
    independent(diagonal([1, 2, 3, 4, 4, 3, 2, 1]), weights + weights)
    independent(block(gap, mag), weights + [-2, 5, 3, -4])
    ridge([[1, 2, 3, 4], [0, 1, 1, 0]], [1, 1, -1, 0], Q(1, 4), 2)
    ridge([[1, -1, 1, -1], [2, -2, 2, -2]], [1, 1, 0, 0], Q(1, 64), Q(1, 3))
    ridge([[Q(1, 2), 0, -1, 2], [0, 1, 0, -1]], [2, 0, 1, 0],
          Q(2, 5), Q(7, 4))
    for m, k in [(1, 4), (2, 12), (3, 24), (4, 128)]:
        packed(m, k)


if __name__ == "__main__":
    main()
