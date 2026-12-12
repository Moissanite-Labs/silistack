"""Construct small head-sharing obstructions and reduction-order examples."""

import struct
from fractions import Fraction


def strings(x):
    if isinstance(x, list):
        return [strings(item) for item in x]
    return str(Fraction(x))


def obstruction(g, prefix):
    # V has one row per head. Its columns index tokens (prefix case) or
    # coordinates of the single value (orthogonal case).
    basis = [[int(i == j) for j in range(g)] for i in range(g)]
    shared = [Fraction(sum(column), g) for column in zip(*basis)]

    def attend(v):
        if prefix:
            return [Fraction(sum(v[:t]), t) for t in range(1, g + 1)]
        return v

    target = [attend(v) for v in basis]
    fitted = attend(shared)
    error = sum((a - b) ** 2 for row in target for a, b in zip(row, fitted))
    length = g if prefix else 1
    return {
        "kind": "prefix" if prefix else "orthogonal",
        "g": g, "d": 1 if prefix else g, "S": length, "T": length,
        "q": strings([[1] * g for _ in range(g)] if prefix else basis),
        "k": strings([0] * g), "v": strings(basis),
        "y": strings(target), "rank": g,
        "shared_v": strings(shared), "shared_y": strings(fitted),
        "optimum": strings(error),
    }


def antipodal(d):
    q = [[Fraction(i + j + 1, d + j + 1) for j in range(d)] for i in range(2)]
    # Center across tokens to avoid measuring a constant shift of the logits.
    a = [Fraction(1, j + 1) for j in range(d)]
    b = [Fraction(j + 2) for j in range(d)]
    key = [a, b, [-x - y for x, y in zip(a, b)]]
    opposite = [[-x for x in row] for row in key]

    def pool(sign):
        return [[(x + sign * y) / 2 for x, y in zip(r, s)]
                for r, s in zip(key, opposite)]

    def logits(k):
        return [[sum(x * y for x, y in zip(u, v)) for v in k] for u in q]

    def square(k):
        return sum(x * x for row in k for x in row)

    mean, aligned = pool(1), pool(-1)
    choices = [key, mean, aligned]
    return {
        "kind": "antipodal", "g": 2, "d": d, "S": len(key), "T": len(q),
        "q": strings(q), "k": strings([key, opposite]),
        "signs": strings([1, -1]), "mean": strings(mean), "aligned": strings(aligned),
        "logits": strings([logits(key), logits(opposite)]),
        "key_sq": strings([square(k) for k in choices]),
        "logit_sq": strings([square(logits(k)) for k in choices]),
    }


def f32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bits(x):
    return struct.pack(">f", x).hex()


def fold(numbers):
    acc = 0.0
    for x in numbers:
        acc = f32(acc + x)
    return acc


def drift(d, lanes, x, y, z):
    # Two large terms in lane zero, x*y and -4096*z. Unit terms
    # between them can disappear in a left fold. All inputs are exact.
    key = [1] * d
    key[0], key[lanes] = x, 4096
    pattern = [1] * d
    pattern[0], pattern[lanes] = y, -z
    if d == 16:
        pattern[3] = -1  # The scalar sum happens to cancel the product error.
    queries = [[scale * t for t in pattern] for scale in (1, -1, 2)]
    exact = [sum(a * b for a, b in zip(row, key)) for row in queries]
    scalar = [fold(f32(a * b) for a, b in zip(row, key)) for row in queries]

    partial = [[0.0] * lanes for _ in queries]
    for j, k in enumerate(key):
        lane = j % lanes
        for row, acc in zip(queries, partial):
            acc[lane] = f32(acc[lane] + f32(row[j] * k))
    tiled = [fold(acc) for acc in partial]
    return {
        "kind": "drift", "g": len(queries), "d": d, "lanes": lanes,
        "q": strings(queries), "k": strings(key), "exact": strings(exact),
        "scalar": [bits(x) for x in scalar], "tiled": [bits(x) for x in tiled],
    }


def rows():
    for prefix in (True, False):
        for g in (2, 3, 4, 8):
            yield obstruction(g, prefix)
    for d in range(1, 5):
        yield antipodal(d)
    yield drift(4, 2, 4096, 4096, 4096)
    yield drift(8, 2, 4097, 4097, 4098)
    yield drift(12, 4, 4097, 4099, 4100)
    yield drift(16, 4, 4097, 4099, 4100)
