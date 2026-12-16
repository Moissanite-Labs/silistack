"""Generate the complete binary test stream and print its compact certificate."""

from fractions import Fraction as F
import hashlib
import json
import struct


D = 128
COUNT = 2**18 + 239
RECORD = struct.Struct("<34i")


def cases():
    # Start with the two edge witnesses, a tie and the ends of each interval.
    yield 80, 96, 0, 128, 0, 64, -1, -1
    yield 80, 96, 0, 128, 64, 0, 32, 1
    yield 128, 128, 128, 0, 32, 128, -32, -32
    # Enumerate every pair of forecasts and every pair of hit counts.
    # The later passes retain the same coverage with different auxiliary inputs.
    for i in range(COUNT - 3):
        j, a = divmod(i, 65)
        j, b = divmod(j, 65)
        j, h = divmod(j, 5)
        _, k = divmod(j, 5)
        yield (64 + a, 64 + b, 32 * h, 32 * k,
               (17 * i + j) % 65, (31 * i + h) % 129,
               (a + 11 * b + 7 * j) % 65 - 32, (13 * a + b + h) % 65 - 32)


def bin_index(value, count):
    return min(count - 1, value * count // 1)


def binary_word(x):
    confidence = F(3, 4) + F(x, 2**26)
    significand = round(confidence * 2**24)
    word = (126 << 23) + significand - 2**23
    return bin_index(confidence, 4), word, bin_index(F(significand, 2**24), 4)


def edge_scores(y):
    scale = 20_000_000
    fixed = F(5, 8)
    varying = F(3, 4) + F(y, scale)
    errors = [F(0)] * 4
    errors[bin_index(fixed, 4)] += fixed
    errors[bin_index(varying, 4)] += varying - 1
    ece = sum(map(abs, errors)) / 2
    brier = fixed**2 + (1 - varying)**2
    return (int(2 * scale * ece), int(scale**2 * (brier - fixed**2 - F(1, 16))))


def order(x, y):
    tests = (x > y, x > 0, y > 0, x == y, x == 0, y == 0)
    return sum(1 << i for i, holds in enumerate(tests) if holds)


def pair_scores(p, u, q, r):
    # Expand the eight trials, then condition on the distinct reported values.
    hits = q // 32
    outcomes = [(p, int(i < hits) * D) for i in range(4)]
    outcomes += [(u, int(i < r // 32) * D) for i in range(4)]
    mean = sum(y for _, y in outcomes) // 8
    score = sum((v - y)**2 for v, y in outcomes) // 4
    uncertainty = sum((y - mean)**2 for _, y in outcomes) // 4
    reliability = resolution = 0
    bins = [0] * 8
    for v in {p, u}:
        group = [y for w, y in outcomes if w == v]
        freq = sum(group) // len(group)
        reliability += len(group) * (v - freq)**2 // 4
        resolution += len(group) * (freq - mean)**2 // 4
        bins[min(v // 16, 7)] += sum(v - y for y in group)
    likelihood = p**hits * (D - p)**(4 - hits)
    optimum = q**hits * (D - q)**(4 - hits)
    if score != reliability - resolution + uncertainty or likelihood > optimum:
        raise ValueError("inconsistent group scores")
    return (score, reliability, resolution, uncertainty, min(p // 16, 7),
            min(u // 16, 7), sum(map(abs, bins)) // 4, likelihood, optimum)


def main():
    words = {x: binary_word(x) for x in range(-32, 33)}
    edges = {y: edge_scores(y) for y in range(-32, 33)}
    digest = hashlib.sha256()
    with open("table.bin", "wb") as stream:
        def emit(block):
            digest.update(block)
            stream.write(block)

        emit(struct.pack("<8sI", b"BRIER001", COUNT))
        for row in cases():
            p, u, q, r, s, lam, x, y = row
            first = pair_scores(p, u, q, r)
            target = (D - s, s)
            loss = (p - target[0])**2 + (D - p - target[1])**2
            gap = D * q - sum(a * b for a, b in zip(target, (p, D - p), strict=True))
            norm = lam**2 + (D - lam)**2
            a, b = 3 * x - 2 * y + 5, -3 * x + 2 * y + 5
            affine = lam * a + (D - lam) * b
            raw = order(x, y)
            scaled = order(x * (1 + lam), y * (1 + lam))
            if raw != scaled or not D**2 // 2 <= norm <= D**2:
                raise ValueError("rank or norm failure")
            rest = (target[0], loss, sum((a - b)**2 for a, b in
                                        zip(target, (D, 0), strict=True)),
                    gap, norm, D**2 - norm, affine, int(lam == D - lam),
                    raw, scaled, (p - q)**2 + (D - p - (D - q))**2,
                    sum(t**2 for t in target), *words[x], *edges[y])
            emit(RECORD.pack(*row, *first, *rest))
    print(json.dumps(dict(format="BRIER001", rows=COUNT, inputs=8, outputs=26,
                          bytes_per_row=RECORD.size, sha256=digest.hexdigest()),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
