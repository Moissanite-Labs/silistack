"""Construct the exact examples and serialize them in a stable order."""

import argparse
from fractions import Fraction as Q
import hashlib
import json
from math import isqrt
from pathlib import Path
import struct


DATA = Path(__file__).resolve().parent / "data"


def matrix(rows):
    return [list(map(Q, row)) for row in rows]


def transpose(rows):
    return [list(col) for col in zip(*rows, strict=True)]


def product(x, w):
    cols = transpose(w)
    return [[sum(a * b for a, b in zip(row, col, strict=True)) for col in cols]
            for row in x]


def migrate(x, w, s):
    xh = [[v / s[j] for j, v in enumerate(row)] for row in x]
    wh = [[v * s[j] for v in row] for j, row in enumerate(w)]
    return xh, wh


def peak(row):
    return max(map(abs, row))


def root(v):
    result = Q(isqrt(v.numerator), isqrt(v.denominator))
    if result**2 != v:
        raise ValueError("expected a rational square")
    return result


def entry(i, j, n):
    # Keep the first row and column nonzero even in one-dimensional cases.
    k = 17 * i + 23 * j + 13 * n + 7 * i * j
    if i and j and k % 5 == 0:
        return Q(0)
    return (-1)**k * Q(1 + k % 59, 1 + (k * k + n) % 31)


def gauges():
    shapes = [(1, 1, 1), (1, 3, 2), (4, 1, 5), (3, 4, 1), (2, 5, 3),
              (6, 7, 2), (3, 8, 4), (2, 9, 5), (3, 16, 3), (2, 17, 2)]
    for n in range(8):
        for t, d, m in shapes:
            x = [[entry(i, j, n + d) for j in range(d)] for i in range(t)]
            w = [[entry(j, k, n + m + 1) for k in range(m)] for j in range(d)]
            s = [abs(entry(0, j, n + t)) for j in range(d)]
            if n == 0:
                x[0][0] = Q(37**2, 9)
                w[0][0] = Q(11**2, 4)
            if n == 7:
                s[-1] = Q(2**131 + d, 3**83 + t)
                x[-1][-1] = -Q(2**127 - 1, 2**89 - 1)
            xh, wh = migrate(x, w, s)
            yield dict(x=x, w=w, s=s, xh=xh, wh=wh, y=product(x, w))


def minimax():
    for n in range(80):
        p = Q(1 + n % 19, 1 + (5 * n) % 17)
        q = Q(1 + (7 * n) % 31, 1 + n % 13)
        c = Q(1 + n, 1 + (11 * n) % 23)
        a, w = c * p**2, c * q**2
        s = p / q
        delta = Q(1, 2**(71 + n) + 1)
        factors = [Q(1, 19), Q(2, 3), 1 - delta, 1 + delta, Q(5, 4), Q(29)]
        probes = [[v, max(a / v, w * v)] for v in (s * f for f in factors)]
        yield dict(a=a, w=w, s=s, peak=c * p * q, probes=probes)


def fusions():
    for n in range(32):
        d = 1 + (3 * n) % 11
        z = [[entry(i, j, n) for j in range(d)] for i in range(1 + n % 5)]
        gamma = [entry(1, j, n + 5) for j in range(d)]
        beta = [entry(2, j, n + 7) for j in range(d)] if n % 2 else None
        s = [abs(entry(0, j, n + 1)) for j in range(d)]
        gf = [u / v for u, v in zip(gamma, s)]
        bf = [u / v for u, v in zip(beta, s)] if beta is not None else None
        y = [[u * gf[j] + (bf[j] if bf is not None else 0)
              for j, u in enumerate(row)] for row in z]
        yield dict(z=z, gamma=gamma, beta=beta, s=s, gf=gf, bf=bf, y=y)


def dead_channels():
    for n in range(8):
        p, q = Q(3 + n), Q(2 + n, 2)
        x = matrix([[0, -p, 0, p**2, 1], [0, 1, 0, -p, -Q(1, 2)]])
        w = matrix([[q, -1], [0, 0], [0, 0], [q**2, q], [4, -2]])
        s = [Q(1) if not (a and b) else root(a / b)
             for a, b in zip(map(peak, transpose(x)), map(peak, w))]
        yield dict(x=x, w=w, s=s, y=product(x, w))


def drifts():
    def f32(v):
        return struct.unpack(">f", struct.pack(">f", v))[0]

    for s, a, b in [(3, 7, 9), (7, 1, 3), (11, 13, 1),
                    (13, 1, 7), (17, 5, 3), (19, 3, 5)]:
        for x, w in [(a, b), (2 * a, -b)]:
            base = struct.pack(">f", x * w)
            moved = struct.pack(">f", f32(x / s) * f32(s * w))
            yield dict(x=Q(x), w=Q(w), s=Q(s), base=base.hex(), moved=moved.hex())


def code(v, step):
    return min(127, max(-127, round(v / step)))


def clipping():
    # Include exact ties, strict neighbors of half steps, and saturation.
    eps = Q(1, 2**65)
    positive = [Q(b, 2) + d for b in (1, 3, 5, 251, 253, 255)
                for d in (-eps, 0, eps)] + [Q(128), Q(10000)]
    for step in (Q(1), Q(1, 127), Q(128, 127), Q(3, 7), Q(19), Q(1, 2**40)):
        v = [u * step for u in [-p for p in reversed(positive)] + [Q(0)] + positive]
        yield dict(v=v, step=step, codes=[code(u, step) for u in v])


def mse(a, b):
    return sum((u - v)**2 for row, other in zip(a, b)
               for u, v in zip(row, other)) / (len(a) * len(a[0]))


def output_error(xq, wq, target):
    return mse(product(xq, wq), target) * len(target) * len(target[0])


def quantize(rows):
    step = max(map(peak, rows)) / 127
    codes = [[code(v, step) for v in row] for row in rows]
    return step, codes, [[u * step for u in row] for row in codes]


def rowwise(rows):
    return [quantize([row])[2][0] for row in rows]


def point(x, w, target, i):
    # For the quarter grid, only a*w must have a rational fourth root.
    s = []
    for col, row in zip(transpose(x), w):
        a, b = peak(col), peak(row)
        if i == -1:
            s.append(Q(1))
        elif i % 2 == 0:
            s.append(root(a * b)**(i // 2) / b)
        else:
            s.append(root(root(a * b))**i / b)
    xh, wh = migrate(x, w, s)
    dx, cx, xq = quantize(xh)
    dw, cw, wq = quantize(wh)
    xc = transpose(rowwise(transpose(xh)))
    wc = rowwise(wh)
    return dict(i=i, s=s, dx=dx, dw=dw, cx=cx, cw=cw,
                ex=mse(xh, xq), ew=mse(wh, wq), out=output_error(xq, wq, target),
                pcx=mse(xh, xc), pcw=mse(wh, wc), pout=output_error(xc, wc, target))


def experiment(kind, x, w, indices):
    x, w = matrix(x), matrix(w)
    target = product(x, w)
    points = [point(x, w, target, i) for i in indices]
    smallest = min(p["out"] for p in points)
    best = [p["i"] for p in points if p["out"] == smallest]
    return dict(kind=kind, x=x, w=w, points=points, best=best)


def quantization():
    for m in (16, 64, 100, 256):
        yield experiment("compression", [[m, 1], [m // 2, -1]],
                         [[1, 0], [1, Q(1, 2)]], [0, 2])

    # Strict error tradeoff, then a reversal in each measured error.
    yield experiment("frontier", [[16, 1], [8, -1]], [[1, 1], [1, Q(1, 3)]], range(5))
    yield experiment("frontier", [[Q(81, 16), 1], [Q(27, 16), 1]],
                     [[1, 0], [1, Q(1, 3)]], range(5))
    # Vary the output optimum and include a tie.
    for r, a, b in [(2, Q(1, 2), Q(1, 2)), (2, Q(1, 2), Q(1, 3)),
                    (3, Q(1, 3), Q(2, 3)), (2, Q(1, 3), Q(1, 2))]:
        yield experiment("frontier", [[r**4, 1], [a * r**4, 1]],
                         [[1, 0], [1, b]], range(5))
    for p, q in [(Q(3, 2), Q(2)), (Q(2), Q(5, 3))]:
        yield experiment("frontier", [[p**4, 1, -16], [1, -1, 7]],
                         [[-q**4, 1], [1, -1], [1, Q(3, 4)]], range(5))

    # Align ordinary-channel signs in each dot product to avoid cancellation.
    for t, d, m in [(1, 2, 1), (2, 4, 3), (3, 9, 2), (2, 17, 4)]:
        x = [[(-1)**(i + j) * (128 if not j else Q(1, 2)) for j in range(d)]
             for i in range(t)]
        w = [[Q((-1)**(j + k), 2) for k in range(m)] for j in range(d)]
        yield experiment("collapse", x, w, [-1, 0, 2, 4, 6])

    # Tune the outlier weight so that every midpoint entry lies on the grid.
    yield experiment("collapse", [[128, Q(1, 2)]],
                     [[Q(127, 112)**2 / 2], [Q(1, 2)]], [-1, 0, 2, 4, 6])


def artifacts():
    families = dict(gauge=gauges, minimax=minimax, fusion=fusions,
                    dead=dead_channels, drift=drifts, clip=clipping, quant=quantization)
    files = {}
    for name, rows in sorted(families.items()):
        lines = [json.dumps(row, default=str, separators=(",", ":"), sort_keys=True)
                 for row in rows()]
        files[name + ".jsonl"] = ("\n".join(lines) + "\n").encode("ascii")
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                       for name, data in files.items())
    files["SHA256SUMS"] = manifest.encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    files = artifacts()
    if args.check:
        if set(files) != {p.name for p in DATA.iterdir()}:
            raise SystemExit("unexpected set of data files")
        for name, data in files.items():
            if data != (DATA / name).read_bytes():
                raise SystemExit(f"reproduction failed for {name}")
        print("Reproduced all data files and checksums byte for byte.")
    else:
        DATA.mkdir(exist_ok=True)
        for name, data in files.items():
            (DATA / name).write_bytes(data)


if __name__ == "__main__":
    main()
