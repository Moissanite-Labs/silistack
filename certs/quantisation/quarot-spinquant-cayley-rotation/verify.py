"""Check the stored proof obligations without invoking the generator."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from math import isqrt
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
PLANE = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
SWAP = [[0, 1], [1, 0]]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reject_decimal(value):
    raise ValueError(f"non-integer JSON number {value}")


def exact(data):
    """Accept only JSON integers, reduced non-integral fractions and null."""
    if isinstance(data, dict):
        return {k: exact(v) for k, v in data.items()}
    if isinstance(data, list):
        return [exact(x) for x in data]
    if isinstance(data, str):
        number = F(data)
        require(number.denominator > 1 and str(number) == data, "non-canonical fraction")
        return number
    require(data is None or type(data) is int, "expected an integer or null")
    return data


def load(root):
    records = {}
    sums = []
    for name in ("cayley", "drift", "network", "spread"):
        path = f"data/{name}.json"
        raw = (root / path).read_bytes()
        sums.append(hashlib.sha256(raw).hexdigest() + "  " + path + "\n")
        data = json.loads(raw, parse_float=reject_decimal, parse_constant=reject_decimal)
        require((json.dumps(data, indent=2, sort_keys=True) + "\n").encode() == raw,
                f"non-canonical JSON in {path}")
        records[name] = data if name == "drift" else exact(data)
    require((root / "SHA256SUMS").read_bytes() == "".join(sums).encode(), "bad manifest")
    return records


def eye(d, scale=1):
    return [[scale if i == j else 0 for j in range(d)] for i in range(d)]


def tr(m):
    return [list(col) for col in zip(*m, strict=True)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def row(x, m):
    return [dot(x, col) for col in zip(*m, strict=True)]


def product(a, b):
    return [row(x, b) for x in a]


def add(x, y, sign=1):
    return [u + sign * v for u, v in zip(x, y, strict=True)]


def gram(q, factor=1):
    target = eye(len(q), factor)
    require(product(q, tr(q)) == target and product(tr(q), q) == target, "Gram identity")


def det(m):
    """Bareiss elimination. Exact division by the previous pivot."""
    a = [r[:] for r in m]
    sign, previous = 1, 1
    for i in range(len(a) - 1):
        if not a[i][i]:
            k = next((j for j in range(i + 1, len(a)) if a[j][i]), None)
            if k is None:
                return 0
            a[i], a[k] = a[k], a[i]
            sign = -sign
        for j in range(i + 1, len(a)):
            for k in range(i + 1, len(a)):
                a[j][k] = F(a[i][i] * a[j][k] - a[j][i] * a[i][k], previous)
        previous = a[i][i]
    return sign * a[-1][-1]


def check_group(group):
    rotations = []
    for d, item in zip((1, 2, 3, 4, 5, 8), group, strict=True):
        require(set(item) == {"skew", "inverse", "rotation", "det_plus", "det_rotation"},
                "Cayley fields")
        a, b, q = item["skew"], item["inverse"], item["rotation"]
        unit = eye(d)
        require(len(a) == d and all(len(r) == d for r in a), "skew dimensions")
        for i in range(d):
            for j in range(d):
                require(a[i][j] == -a[j][i], "skew symmetry")
                if i < j:
                    require(a[i][j] == F((j + 2 * i) * (-1) ** i, i + j + 1), "skew input")
        plus = [add(x, y) for x, y in zip(unit, a)]
        minus = [add(x, y, -1) for x, y in zip(unit, a)]
        require(det(plus) == item["det_plus"] == det(minus) != 0, "Cayley denominator")
        require(product(plus, b) == product(b, plus) == unit, "inverse")
        require(product(q, plus) == product(plus, q) == minus, "Cayley equation")
        gram(q)
        require(det(q) == item["det_rotation"] == 1, "proper rotation")
        rotations.append(q)
    require(rotations[1] == PLANE, "plane orientation")
    return rotations


def signs(d):
    return [[1 - 2 * ((i & j).bit_count() % 2) for j in range(d)] for i in range(d)]


def check_forward(item, q):
    gram(q)
    d = len(q)
    w = [[(j * j + 2 * i) % 7 - 3 for j in range(d)] for i in range(3)]
    v = [[i - 2, i % 3 + 1] for i in range(d)]
    g = [F(i, d) for i in range(1, d + 1)]
    token = [2, -1, 3]
    x = row(token, w)
    z = row(x, q)
    eps = F(1, 100000)
    divisor2 = F(dot(x, x), d) + eps
    require(dot(x, x) == dot(z, z) and divisor2 > 0, "RMS divisor")
    # Fold the gain into the following projection, checking the full matrices.
    folded = [[a * b for b in part] for a, part in zip(g, v)]
    require(row(token, item["upstream"]) == z, "rotated upstream")
    require(product(q, item["downstream"]) == folded, "gain absorption")
    original = row([a * b for a, b in zip(x, g)], v)
    require(row(z, item["downstream"]) == original, "forward invariance")
    require(item == {
        "rotation": q, "x": x, "rotated": z, "upstream": product(w, q),
        "downstream": product(tr(q), folded), "epsilon": eps,
        "divisor2": divisor2, "rotated_divisor2": divisor2,
        "numerator": original, "rotated_numerator": original,
    }, "forward certificate")


def check_obstruction(item, x, q, g, eps, centre):
    projector = [[F(1, 2), F(-1, 2)], [F(-1, 2), F(1, 2)]] if centre else eye(2)
    gain = [[g[0], 0], [0, g[1]]]

    def normalise(t):
        centred = row(t, projector)
        r = F(dot(centred, centred), 2) + eps
        inverse = F(isqrt(r.denominator), isqrt(r.numerator))
        require(inverse > 0 and inverse ** 2 * r == 1, "normalisation root")
        return [v * inverse for v in row(centred, gain)]

    lhs, rhs = normalise(row(x, q)), row(normalise(x), q)
    delta = add(lhs, rhs, -1)
    require(dot(delta, delta) > 0, "missing normalisation obstruction")
    require(item == {"x": x, "map": q, "gain": g, "epsilon": eps,
                     "normalise_after": lhs, "rotate_after": rhs,
                     "defect2": dot(delta, delta)}, "normalisation counterexample")


def kron(a, b):
    n, m = len(a), len(b)
    return [[a[i // m][j // m] * b[i % m][j % m] for j in range(n * m)]
            for i in range(n * m)]


def check_residual(item):
    u, v = kron(eye(2), PLANE), kron(PLANE, eye(2))
    gram(u)
    gram(v)
    x, f = [1, 0, 0, 0], [1, -2, 4, -1]
    common = row(add(x, f), v)
    mixed = add(row(x, u), row(f, v))
    delta = row(x, [add(a, b, -1) for a, b in zip(u, v)])
    require(delta == add(mixed, common, -1) and dot(delta, delta) == F(32, 25),
            "residual defect")
    require(item == {"skip": u, "branch": v, "x": x, "f": f, "common": common,
                     "mixed": mixed, "defect2": dot(delta, delta)}, "residual witness")
    # A single passing input cannot establish equality of the two maps.
    require(row([1, 0, 0, -1], u) == row([1, 0, 0, -1], v), "coincident merge")


def check_network(records, rotations):
    require(set(records) == {"forward", "centring", "gain", "dilation", "residual"},
            "network fields")
    h = [[F(x, 4) for x in r] for r in signs(16)]
    require(det(SWAP) == -1, "reflection case")
    for item, q in zip(records["forward"], rotations + [SWAP, h], strict=True):
        check_forward(item, q)
    check_obstruction(records["centring"], [1, 1], PLANE, [1, 1], F(9, 25), True)
    check_obstruction(records["gain"], [1, -1], SWAP, [2, 3], 0, True)
    check_obstruction(records["dilation"], [1, -1], eye(2, 2), [1, 1], 0, False)
    check_residual(records["residual"])


def check_spread(items):
    for d, item in zip((2, 4, 8, 16, 32, 64), items, strict=True):
        h = signs(d)
        gram(h, d)
        require(h == tr(h), "Sylvester symmetry")
        for column in tr(h):
            peak2 = max(v * v for v in column)
            require(dot(column, column) == peak2 * d == d, "sharp spike bound")
        expected = []
        for j in (0, 1):
            dense = h[j]
            spike = eye(d, d)[j]
            require(row(dense, h) == spike, "anti-alignment")
            rotated = []
            for a, b in zip(dense[::2], dense[1::2], strict=True):
                rotated.extend([F(3 * a + 4 * b, 5), F(3 * b - 4 * a, 5)])
            require(dot(rotated, rotated) == d and
                    max(x ** 2 for x in rotated) == F(49, 25) < d, "Cayley comparison")
            expected.append({
                "index": j, "dense": dense, "aligned": spike, "cayley": rotated,
                "spike_ratio": F(1, d), "step_reduction2": d,
                "aligned_peak2": d, "cayley_peak2": F(49, 25),
            })
        divisor = isqrt(d) if isqrt(d) ** 2 == d else None
        require(item == {"d": d, "rational_divisor": divisor, "examples": expected},
                "spread certificate")


def check_native(path):
    r = [[3, -4], [4, 3]]
    # The tensor numerator also has a rational skew parameter, with
    # J = [[0,1],[-1,0]] and A = (2/3)(J tensor I + I tensor J).
    j = [[0, 1], [-1, 0]]
    a = [add(u, v) for u, v in zip(kron(j, eye(2)), kron(eye(2), j))]
    plus = [add(u, [2 * x for x in v]) for u, v in zip(eye(4, 3), a)]
    require(product(kron(r, r), plus) == [[25 * x for x in v] for v in tr(plus)],
            "tensor Cayley equation")
    expected = []
    for d in (16, 32, 64):
        x = [(i * 73 + 11) % 251 - 125 for i in range(d)]
        h = row(x, signs(d))
        for scale, m in ((5, kron(eye(d // 2), r)), (25, kron(kron(r, r), eye(d // 4)))):
            gram(m, scale ** 2)
            z = row(x, m)
            expected.append([d, scale] + x + h + z + [
                max(map(abs, h)) ** 2, d * dot(x, x),
                max(map(abs, z)) ** 2, scale ** 2 * dot(x, x)])
    lines = [list(map(int, line.split())) for line in path.read_text("ascii").splitlines()]
    require(lines == expected, "native fixture disagreement")


def verify(records):
    rotations = check_group(records["cayley"])
    check_network(records["network"], rotations)
    check_spread(records["spread"])
    runpy.run_path(str(ROOT / "drift.py"))["verify"](records["drift"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="check exported kernel results too")
    args = parser.parse_args()
    verify(load(ROOT))
    print("Verified 6 Cayley matrices, 8 forward passes, 6 Walsh orders and 2 drift traces")
    if args.native:
        check_native(args.native)
        print("Verified all six native fixtures against exact arithmetic")
