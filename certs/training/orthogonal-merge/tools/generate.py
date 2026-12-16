"""Construct the reproducible corpus of exact and quantized witnesses."""

import argparse
import json
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import exact as ex
from src import fixed


def groups():
    for n in range(1, 7):
        for seed in (1, 2):
            a = ex.matrix([[F((i - j) * (seed + i + j), 4) for j in range(n)]
                           for i in range(n)])
            q = ex.cayley(a)
            x = ex.matrix([[F(i - seed, 3)] for i in range(n)])
            p = (n + seed) % 6 + 1
            w = ex.matrix([[F((i * 7 + j * 3 + seed) % 11 - 5, 2) for j in range(p)]
                           for i in range(n)])
            yield dict(kind="group", a=a, q=q, det=ex.det(q), x=x, norm2=ex.frob2(x),
                       w=w, qw=ex.mul(q, w), gram=ex.gram(w))


def cartan(params):
    n = 2 * len(params)
    a = ex.scale(ex.eye(n), 0)
    for j, t in enumerate(params):
        a = ex.add(a, ex.plane(n, 2 * j, 2 * j + 1, t))
    return a


def pair(a, b, combined=None):
    h, gap = ex.holonomy(a, b)
    return dict(kind="pair", a=a, b=b, q=ex.cayley(a), r=ex.cayley(b),
                avg=ex.cayley(ex.scale(ex.add(a, b), F(1, 2))),
                defect=h, defect2=ex.frob2(h), gap2=gap, combined=combined)


def pairs():
    for left, right in (
        ([F(1, 2)], [F(1, 3)]),
        ([F(2, 3)], [F(-2, 3)]),
        ([2], [3]),
        ([1, 0], [0, -1]),
        ([F(1, 2), F(-1, 4)], [F(-1, 3), 2]),
        ([1, -1, 2], [2, 3, F(-1, 2)]),
    ):
        combined = [ex.angle_add(a, b) for a, b in zip(left, right)]
        yield pair(cartan(left), cartan(right), cartan(combined))
    for n in (3, 4):
        for t, u in ((1, 1), (F(1, 2), F(1, 3)), (2, -1)):
            a = ex.plane(n, 0, 1, t)
            b = ex.plane(n, 1, 2, u)
            if n == 4:
                a = ex.add(a, ex.plane(n, 2, 3, F(1, 3)))
            yield pair(a, b)


def polars():
    # Form M = US so that the expected cone membership is known by construction.
    examples = (
        ("optimum", [[2, 1], [1, 2]]),
        ("optimum", [[0, 0], [0, 3]]),
        ("optimum", [[1, -2], [-2, 4]]),
        ("optimum", [[4, 2, 2], [2, 3, 1], [2, 1, 2]]),
        ("optimum", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        ("optimum", [[2, 2, 0], [2, 2, 0], [0, 0, 5]]),
        ("indefinite", [[3, 0], [0, -2]]),
        ("indefinite", [[0, 1], [1, 2]]),
        ("indefinite", [[1, 2], [2, 1]]),
        ("indefinite", [[1, 2, 0], [2, 4, 1], [0, 1, 3]]),
        ("asymmetric", [[2, 1], [0, 3]]),
        ("asymmetric", [[-2, 0, 3], [0, 1, 1], [1, 1, 2]]),
    )
    for i, (kind, rows) in enumerate(examples):
        s = ex.matrix(rows)
        n = len(s)
        u = ex.cayley(ex.plane(n, 0, 1, F(1, i % 3 + 1)))
        if i % 2:
            u = u[:-1] + (tuple(-x for x in u[-1]),)
        m = ex.mul(u, s)
        record = dict(kind=kind, m=m, u=u, s=s, score=ex.score(m, u))
        if kind == "optimum":
            _, lower, d = ex.polar(m, u)
            record.update(lower=lower, d=d)
        else:
            v = ex.improve(m, u)
            record.update(better=v, improved=ex.score(m, v))
            if kind == "indefinite":
                record.update(direction=ex.negative_direction(s))
        yield record


def boundaries():
    for kind, a in (("singular", [[-1, 1], [0, 0]]),
                    ("reflection", [[-1, 0], [0, 1]]),
                    ("half_turn", [[-1, 0], [0, -1]])):
        yield dict(kind=kind, matrix=ex.matrix(a), null=ex.matrix([[1], [0]]))


def drift(a, steps):
    # Accumulate one exact complex numerator and a common denominator.
    p, r, d = 1 - a * a, 2 * a, 1 + a * a
    x, y = 1, 0
    c, s = p / d, r / d
    u, v = 1.0, 0.0
    block = fixed.cayley_q30(a)
    packed = (fixed.SCALE, 0)
    for _ in range(steps):
        x, y = p * x - r * y, p * y + r * x
        u, v = c * u - s * v, c * v + s * u
        packed = fixed.fuse(*packed, *block)
    det = u * u + v * v
    h, k = 3 * u + 4 * v, 3 * v - 4 * u
    return dict(kind="drift", a=a, steps=steps, exact=[F(x, d**steps), F(y, d**steps)],
                q30=packed, q30_residual=sum(z*z for z in packed) - fixed.SCALE**2,
                binary64=[u.hex(), v.hex()], det_error=(det - 1).hex(),
                norm2_error=(h * h + k * k - 25).hex(),
                gram_error2=(2 * (det - 1) * (det - 1)).hex())


def blocks():
    for dim in (2, 3, 6, 9, 15, 16, 17, 31, 35, 65):
        left = [F(i + 1, dim) for i in range(dim // 2)]
        right = [F(1 - i, dim + 1) for i in range(dim // 2)]
        x = [(i * 982451653 + dim) % 2**32 - 2**31 for i in range(dim)]
        ab = [fixed.fuse(*fixed.cayley_q30(a), *fixed.cayley_q30(b))
              for a, b in zip(left, right)]
        yield dict(kind="blocks", left=left, right=right, vector=x, fused=ab,
                   result=fixed.apply_vector(ab, x))


def records():
    yield from groups()
    yield from pairs()
    yield from polars()
    yield from boundaries()
    for a, k in ((64, 200), (100, 300), (128, 500)):
        yield drift(a, k)
    yield from blocks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the committed corpus")
    args = parser.parse_args()
    path = ROOT / "data" / "certificates.jsonl"
    payload = b"".join((json.dumps(row, default=str, sort_keys=True,
                                   separators=(",", ":")) + "\n").encode("ascii")
                       for row in records())
    if args.write:
        path.write_bytes(payload)
    if path.read_bytes() != payload:
        raise SystemExit("certificate data differs from the generated corpus")
    print(f"Reproduced {len(payload.splitlines())} records")


if __name__ == "__main__":
    main()
