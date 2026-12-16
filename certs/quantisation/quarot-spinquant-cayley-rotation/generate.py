"""Construct the rational witnesses. By default compare every byte in place."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from math import isqrt
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent


def identity(d):
    return [[int(i == j) for j in range(d)] for i in range(d)]


def transpose(a):
    return list(map(list, zip(*a, strict=True)))


def multiply(a, b):
    cols = transpose(b)
    return [[sum(x * y for x, y in zip(row, col, strict=True))
             for col in cols] for row in a]


def apply(x, a):
    return multiply([x], a)[0]


def tensor(a, b):
    return [[x * y for x in row for y in part] for row in a for part in b]


def inverse_and_det(a):
    """Gauss–Jordan elimination on [A | I], recording the signed pivots."""
    d = len(a)
    rows = [list(map(F, row + unit)) for row, unit in zip(a, identity(d))]
    det = 1
    for j in range(d):
        k = next(i for i in range(j, d) if rows[i][j])
        if k != j:
            rows[j], rows[k] = rows[k], rows[j]
            det = -det
        pivot = rows[j][j]
        det *= pivot
        rows[j] = [x / pivot for x in rows[j]]
        for i in range(d):
            if i != j:
                rows[i] = [x - rows[i][j] * y for x, y in zip(rows[i], rows[j])]
    return [row[d:] for row in rows], det


def skew(d):
    # Strict upper triangle. The order two case gives a 3–4–5 rotation.
    a = [[0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1, d):
            t = F((-1) ** i * (2 * i + j), i + j + 1)
            a[i][j], a[j][i] = t, -t
    return a


def cayley(d):
    a = skew(d)
    plus = [[x + y for x, y in zip(row, unit)] for row, unit in zip(a, identity(d))]
    inverse, det = inverse_and_det(plus)
    q = multiply(transpose(plus), inverse)
    return {"skew": a, "inverse": inverse, "det_plus": det, "rotation": q,
            "det_rotation": inverse_and_det(q)[1]}


def energy(x):
    return sum(t * t for t in x)


def squared_distance(x, y):
    return energy([a - b for a, b in zip(x, y, strict=True)])


def network(q):
    """Keep the shared square root as the square of a positive divisor."""
    d = len(q)
    token = [2, -1, 3]
    out = [[(2 * i + j * j) % 7 - 3 for j in range(d)] for i in range(3)]
    downstream = [[i - 2, 1 + i % 3] for i in range(d)]
    gain = [F(i + 1, d) for i in range(d)]
    folded = [[g * x for x in row] for g, row in zip(gain, downstream)]
    x = apply(token, out)
    new_out = multiply(out, q)
    new_in = multiply(transpose(q), folded)
    rotated = apply(token, new_out)
    eps = F(1, 100000)
    pre = apply(x, folded)
    post = apply(rotated, new_in)
    return {"rotation": q, "upstream": new_out, "downstream": new_in,
            "x": x, "rotated": rotated, "epsilon": eps,
            "divisor2": F(energy(x), d) + eps,
            "rotated_divisor2": F(energy(rotated), d) + eps,
            "numerator": pre, "rotated_numerator": post}


def normalise(x, gain, centre, eps):
    mean = F(sum(x), len(x)) if centre else 0
    z = [v - mean for v in x]
    r = F(energy(z), len(x)) + eps
    scale = F(isqrt(r.numerator), isqrt(r.denominator))
    if scale <= 0 or scale ** 2 != r:
        raise ValueError("these small counterexamples need a rational divisor")
    return [v * g / scale for v, g in zip(z, gain)]


def obstruction(x, q, gain, centre, eps):
    lhs = normalise(apply(x, q), gain, centre, eps)
    rhs = apply(normalise(x, gain, centre, eps), q)
    return {"x": x, "map": q, "gain": gain, "epsilon": eps,
            "normalise_after": lhs, "rotate_after": rhs,
            "defect2": squared_distance(lhs, rhs)}


def residual(r):
    left = tensor(identity(2), r)
    right = tensor(r, identity(2))
    x, z = [1, 0, 0, 0], [1, -2, 4, -1]
    merged = apply([u + v for u, v in zip(x, z)], right)
    mixed = [u + v for u, v in zip(apply(x, left), apply(z, right))]
    return {"skip": left, "branch": right, "x": x, "f": z, "common": merged,
            "mixed": mixed, "defect2": squared_distance(merged, mixed)}


def walsh(d):
    h = [[1]]
    while len(h) < d:
        h = tensor([[1, 1], [1, -1]], h)
    return h


def spread(d, r):
    h = walsh(d)
    q = tensor(identity(d // 2), r)
    tests = []
    for index in (0, 1):
        spike = identity(d)[index]
        dense = apply(spike, h)
        aligned = apply(dense, h)
        alternative = apply(dense, q)
        tests.append({
            "index": index, "dense": dense, "aligned": aligned, "cayley": alternative,
            "spike_ratio": F(max(map(abs, dense)) ** 2, d * energy(spike)),
            "step_reduction2": F(d, max(map(abs, dense)) ** 2),
            "aligned_peak2": F(max(map(abs, aligned)) ** 2, d),
            "cayley_peak2": max(map(abs, alternative)) ** 2,
        })
    root = isqrt(d)
    return {"d": d, "rational_divisor": root if root * root == d else None,
            "examples": tests}


def records():
    group = [cayley(d) for d in (1, 2, 3, 4, 5, 8)]
    r = group[1]["rotation"]
    swap = [[0, 1], [1, 0]]
    orthogonal = [item["rotation"] for item in group]
    orthogonal.extend([swap, [[F(x, 4) for x in row] for row in walsh(16)]])
    return {
        "cayley": group,
        "network": {
            "forward": [network(q) for q in orthogonal],
            "centring": obstruction([1, 1], r, [1, 1], True, F(9, 25)),
            "gain": obstruction([1, -1], swap, [2, 3], True, 0),
            "dilation": obstruction([1, -1], [[2, 0], [0, 2]], [1, 1], False, 0),
            "residual": residual(r),
        },
        "spread": [spread(d, r) for d in (2, 4, 8, 16, 32, 64)],
        "drift": runpy.run_path(str(ROOT / "drift.py"))["generate"](),
    }


def encode(value):
    if isinstance(value, F):
        return value.numerator if value.denominator == 1 else str(value)
    raise TypeError("unexpected certificate value")


def produce(write):
    manifest = []
    payloads = {}
    for name, value in sorted(records().items()):
        path = f"data/{name}.json"
        data = json.dumps(value, default=encode, sort_keys=True, indent=2) + "\n"
        payloads[path] = data.encode("ascii")
        digest = hashlib.sha256(payloads[path]).hexdigest()
        manifest.append(f"{digest}  {path}\n")
    payloads["SHA256SUMS"] = "".join(manifest).encode("ascii")
    if write:
        (ROOT / "data").mkdir(exist_ok=True)
    for path, data in payloads.items():
        if write:
            (ROOT / path).write_bytes(data)
        elif (ROOT / path).read_bytes() != data:
            raise ValueError(f"regeneration mismatch in {path}")
    print("Wrote" if write else "Reproduced", "four certificates and SHA256SUMS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the recorded certificates")
    produce(parser.parse_args().write)
