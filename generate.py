"""Deterministic certificate producer. Independent verifiers consume JSON only."""

import argparse
import hashlib
import json
import runpy
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CUBIC = (Q(3, 2), Q(-1, 2), Q(0))
CLASSIC = (Q(15, 8), Q(-10, 8), Q(3, 8))
STEEP = (Q(34445, 10000), Q(-47750, 10000), Q(20315, 10000))


def times(a, b):
    return [[sum(x * y for x, y in zip(row, col, strict=True))
             for col in zip(*b)] for row in a]


def transpose(a):
    return list(zip(*a))


def rotate(n, seed):
    """Householder reflection times a chain of adjacent Cayley planes."""
    w = [1 + (seed + i * i + i) % 7 for i in range(n)]
    norm = sum(x * x for x in w)
    h = [[int(i == j) - Q(2 * x * y, norm) for j, y in enumerate(w)]
         for i, x in enumerate(w)]
    for j in range(n - 1):
        t = Q(1 + (seed + j) % 3, 4)
        c, s = (1 - t*t) / (1 + t*t), 2*t / (1 + t*t)
        for row in h:
            x, y = row[j:j+2]
            row[j:j+2] = c*x + s*y, c*y - s*x
    return h


def norm2(a):
    return sum(t*t for row in a for t in row)


def linear(*terms):
    return [[sum(c * a[i][j] for c, a in terms)
             for j in range(len(row))] for i, row in enumerate(terms[0][1])]


def matrices():
    for k in range(48):
        m = 1 + k % 4
        n = m + (k // 4) % 3
        u, v = rotate(m, 5*k + 1), rotate(n, 7*k + 2)
        if k == 0:
            s = [Q(0)]
        elif k < 12:
            s = [Q(m + k - i, m + 2) for i in range(m)]
        elif k < 24:
            s = [Q(k, 15)] * m
        elif k < 36:
            s = [Q(m-i-1, 3) for i in range(m)]
        else:
            s = [Q(1)] + [Q(1, 10 ** (i + 1)) for i in range(1, m)]
        g, polar, support = (
            times([[x * y for x, y in zip(row, diag)] for row in u], transpose(v)[:m])
            for diag in (s, [1]*m, [int(x > 0) for x in s]))
        gram = times(g, transpose(g))
        ag = times(gram, g)
        aag = times(gram, ag)
        f, nuclear = norm2(g), sum(s)
        normalized = linear((Q(3, 2), g), (-1/(2*f), ag)) if f else None
        maps = []
        extra = (Q(k-23, 7), Q(k % 7-3, 11), Q(k % 5-2, 3))
        for a, b, c in (CUBIC, CLASSIC, STEEP, extra):
            y = linear((a, g), (b, ag), (c, aag))
            yy = times(y, transpose(y))
            back = times(transpose(u), times(y, v))
            for i, x in enumerate(s):
                yy[i][i] -= 1
                back[i][i] -= a*x + b*x**3 + c*x**5
            maps.append(dict(coeff=[a, b, c], y=y, defect=norm2(yy), leakage=norm2(back)))
        yield dict(id=k, u=u, v=v, sigma=s, g=g, gram=gram, polar=polar, support=support,
                   nuclear=nuclear, fro2=f, ratio2=nuclear**2 / f if f else None,
                   min2=min(x*x for x in s if x) / f if f else None,
                   normalized=normalized, maps=maps)


def polar_pair(index):
    # A PSD left factor followed by matched row signs and permutations.
    a, b, d = [(1, -2, 4), (2, 1, 3), (3, -1, 2), (3, -1, 7),
               (4, 2, 1), (5, 0, 0), (7, 1, 3), (0, 0, 5)][index % 8]
    factor = [[a, b], [b, d]]
    basis = [[3, -4, 0], [4, 3, 0]]
    perm = list(permutations(range(3)))[index // 8 % 6]
    signs = [(-1)**(index // 48), (-1)**(index // 96)]

    def transform(matrix):
        rows = [[s * row[j] for j in perm] for row, s in zip(matrix, signs)]
        if index >= 192:
            rows.reverse()
        return rows[0] + rows[1]

    product = transform(times(factor, basis))
    if any(x % 5 for x in product):
        raise ValueError("nonintegral numerator")
    return [x // 5 for x in product], transform(basis)


def native():
    """Compute unscaled products directly over integers. D = 5."""
    for k in range(4099):
        if k < 3:
            g, o = [
                ([3, -4, 0, 4, 3, 0], [3, -4, 0, 4, 3, 0]),
                ([3, 0, 0, 0, 0, 4], [5, 0, 0, 0, 0, 5]),
                ([0]*6, [5, 0, 0, 0, 5, 0]),
            ][k]
        elif k < 256:
            g, o = polar_pair(k-3)
        else:
            raw = hashlib.shake_128(str(k).encode("ascii")).digest(12)
            g = [x % 11 - 5 for x in raw[:6]]
            o = [x % 11 - 5 for x in raw[6:]]
        x, y = [g[:3], g[3:]], [o[:3], o[3:]]
        a, b = times(x, transpose(x)), times(y, transpose(y))
        z = times(a, x)
        w = times(a, z)
        fields = g + o + a[0] + a[1]
        for l, h, j in ((75, -1, 0), (9375, -250, 3), (34445*625, -47750*25, 20315)):
            result = linear((l, x), (h, z), (j, w))
            fields.extend(result[0] + result[1])
        b[0][0] -= 25
        b[1][1] -= 25
        yield fields + [norm2(b), sum(i*j for i, j in zip(g, o)), norm2(x)]


def emit(target, sources):
    sums = []
    for name, rows in sorted(sources.items()):
        path = target / "data" / (name + ".jsonl")
        with path.open("wb") as f:
            for row in rows:
                record = json.dumps(row, default=str, separators=(",", ":"), sort_keys=True)
                f.write((record + "\n").encode("ascii"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums.append(f"{digest}  data/{path.name}\n")
    (target / "SHA256SUMS").write_bytes("".join(sums).encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    dest = parser.parse_args().destination
    (dest / "data").mkdir(exist_ok=True, parents=True)
    emit(dest, {"matrices": matrices(), "native": native(),
                "dynamics": runpy.run_path(str(ROOT / "dynamics_gen.py"))["rows"](),
                "precision": runpy.run_path(str(ROOT / "precision_gen.py"))["rows"]()})
