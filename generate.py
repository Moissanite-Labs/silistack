"""Emit packed GEMM fixtures and independent dense and integer reference products."""

import json
from fractions import Fraction
from random import Random


def pack(column):
    """Pack consecutive K entries into the low and high halves of each byte."""
    even_length = column + [0] * (len(column) % 2)
    return bytes(lo | (hi << 4) for lo, hi in zip(even_length[::2], even_length[1::2])).hex()


def pair(value):
    return [value.numerator, value.denominator]


def case(bits, g, symmetric, index, k):
    rng = Random((bits << 24) + (g << 12) + (int(symmetric) << 10) + k)
    groups = range(0, k, g)
    lo = -(1 << (bits - 1))
    hi = -lo - 1
    za = 0 if symmetric else (lo, hi, -3, 5, hi, lo, 7)[index]
    pattern = [lo, hi, -1, 1, 0, za, lo + 1, hi - 1]
    u = [
        [lo] * k,
        [hi] * k,
        [pattern[i % len(pattern)] for i in range(k)],
        [rng.randint(lo, hi) for _ in range(k)],
    ]
    columns = [
        [0] * k,
        [15] * k,
        [(5 * i + 7) % 16 for i in range(k)],
        [rng.randrange(16) for _ in range(k)],
    ]
    z = [
        [15] * len(groups),
        [0] * len(groups),
        [1 + (index + 5 * h) % 14 for h in range(len(groups))],
        [rng.randint(1, 14) for _ in groups],
    ]
    if k == 2 * g + 17:
        # Distinguish the output strides and alternate the two nibble extremes.
        u = [u[0], u[1], u[3]]
        columns.append([15 * (i % 2) for i in range(k)])
        z.append([0, 15, 7])
    if symmetric:
        z = [[8] * len(groups) for _ in columns]

    sa = Fraction(2 * index + 1, bits + 3)
    den = 2 * g + 1
    scales = [[rng.randint(1, 1_000_000) for _ in groups] for _ in columns]
    scales[0][0] = 1_000_000
    scales[1][-1] = 1

    # Form the dense product before packing, with one exact scale per operand.
    a = [[sa * (x - za) for x in row] for row in u]
    w = [
        [Fraction(scales[n][i // g], den) * (q - z[n][i // g])
         for i, q in enumerate(column)]
        for n, column in enumerate(columns)
    ]
    dense = [[pair(sum(x * y for x, y in zip(row, column))) for column in w] for row in a]

    # Independently center each integer operand before multiplying.
    partials = []
    outer = []
    for row in u:
        dots = []
        totals = []
        for n, column in enumerate(columns):
            parts = [
                sum((row[i] - za) * (column[i] - z[n][h])
                    for i in range(start, min(start + g, k)))
                for h, start in enumerate(groups)
            ]
            dots.append(parts)
            totals.append(sum(p * s for p, s in zip(parts, scales[n])))
        partials.append(dots)
        outer.append(totals)

    return {
        "bits": bits,
        "g": g,
        "k": k,
        "mode": "symmetric" if symmetric else "asymmetric",
        "u": u,
        "za": za,
        "packed": [pack(column) for column in columns],
        "z": z,
        "scales": scales,
        "den": den,
        "sa": pair(sa),
        "partials": partials,
        "outer": outer,
        "dense": dense,
    }


def main():
    for bits in (8, 16):
        for g in (32, 64, 128):
            for symmetric in (True, False):
                sizes = (1, g - 1, g, g + 1, 2 * g, 3 * g + 5, 2 * g + 17)
                for index, k in enumerate(sizes):
                    record = case(bits, g, symmetric, index, k)
                    print(json.dumps(record, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
