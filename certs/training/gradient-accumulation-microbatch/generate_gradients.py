"""Print gradient certificates using only integer arithmetic."""

from hashlib import sha256
from itertools import combinations
import json
from math import gcd, lcm


def rational(a, b):
    divisor = gcd(a, b)
    a, b = a // divisor, b // divisor
    return str(a) if b == 1 else f"{a}/{b}"


def vector(values, denominator):
    return [rational(x, denominator) for x in values]


def total(rows):
    return [sum(column) for column in zip(*rows, strict=True)]


def certificate(name, tokens, parts):
    # Each token carries its label, positive denominator and vector numerator.
    scale = lcm(*(token[1] for token in tokens))
    active = [token[0] != -100 for token in tokens]
    scaled = [[x * (scale // den) if label != -100 else 0 for x in nums]
              for label, den, *nums in tokens]
    counts = [sum(active[i] for i in part) for part in parts]
    sums = [total(scaled[i] for i in part) for part in parts]
    m, n = len(parts), sum(counts)
    full = total(sums)
    row = dict(case=name, tokens=tokens, parts=parts, counts=counts,
               sums=[vector(row_sum, scale) for row_sum in sums],
               exact=vector(full, scale * n),
               naive=None, bias=None, dot=None, ratios=None)

    if all(counts):
        # Change the unit again to represent all part means as integers.
        unit = lcm(*counts)
        means = total([x * (unit // size) for x in row_sum]
                      for size, row_sum in zip(counts, sums, strict=True))
        cross = list(zip(means, full, strict=True))
        row.update(naive=vector(means, scale * unit * m),
                   bias=vector((n * a - unit * m * b for a, b in cross),
                               scale * unit * m * n),
                   dot=rational(sum(a * b for a, b in cross),
                                scale * scale * unit * m * n),
                   ratios=[rational(n, m * size) for size in counts])
    return row


def key(*fields):
    """Reproducible pseudorandom integers, independent of library RNG versions."""
    return int.from_bytes(sha256(repr(fields).encode("ascii")).digest(), "big")


def split(order, cuts):
    boundaries = [0, *cuts, len(order)]
    return [order[a:b] for a, b in zip(boundaries, boundaries[1:])]


def even(order, m):
    return split(order, [len(order) * j // m for j in range(1, m)])


def layouts(tokens):
    indices = list(range(len(tokens)))
    active = [i for i in indices if tokens[i][0] != -100]
    masked = [i for i in indices if tokens[i][0] == -100]
    yield [indices]
    for m in (2, 4, 8, 16):
        if m > len(active):
            break
        yield even(indices, m)
        # Vary both the ordering and cut points while retaining every token.
        order = sorted(active, key=lambda i: key("order", len(tokens), m, i))
        cuts = sorted(range(1, len(order)), key=lambda j: key("cut", len(order), m, j))
        for parts in (even(order, m), split(order, sorted(cuts[:m - 1]))):
            for j, i in enumerate(masked):
                parts[j % m].append(i)
            yield parts


def examples():
    yield "short-long", [[0, 1, 3]] + [[1, 1, -1]] * 9, [[[0], list(range(1, 10))]]
    yield "constant", [[i, 5, 3, -7] for i in range(32)], []

    # Different means with zero size-mean covariance for counts 1, 7, 9, 15.
    control = [[i, 3, 4 if i == 0 or i >= 17 else -2, 1] for i in range(32)]
    yield "cancellation", control, [split(list(range(32)), [1, 8, 17])]

    tail = [[i, 3, -1, 2, -1] for i in range(63)] + [[63, 3, 31, -62, 31]]
    yield "tail", tail, [even(list(range(63)), m - 1) + [[63]] for m in (2, 4, 8, 16)]

    # Equal physical lengths hide a threefold difference in active length.
    padding = [-100, 1, 101, -103]
    short = [[1, 3, 2, -4]] + [padding] * 3
    long = [[2, 3, -1, 2]] * 3 + [padding]
    yield "padded", short * 8 + long * 8, []
    yield "prompt", [padding] * 32 + [[i, 2, i - 3, i + 1] for i in range(32)], []

    for seed in range(20):
        tokens = []
        for i in range(25 + 2 * seed):
            label = -100 if key(seed, i) % 7 == 0 else i
            denominator = 1 + key("scale", seed, i) % 13
            nums = [key(seed, i, j) % 101 - 50 for j in range(1 + seed % 6)]
            tokens.append([label, denominator, *nums])
        yield f"sample-{seed}", tokens, []


def emit(row):
    print(json.dumps(row, sort_keys=True, separators=(",", ":")))


def main():
    for name, tokens, special in examples():
        seen = []
        for parts in [*layouts(tokens), *special]:
            if parts not in seen:
                emit(certificate(name, tokens, parts))
                seen.append(parts)

    # Exhaust the allowed contiguous partitions of the same eight tokens.
    tokens = [[i, i + 1, 3 - i, i * i - 6] for i in range(8)]
    for m in (1, 2, 4, 8):
        for cuts in combinations(range(1, 8), m - 1):
            emit(certificate("cuts", tokens, split(list(range(8)), cuts)))


if __name__ == "__main__":
    main()
