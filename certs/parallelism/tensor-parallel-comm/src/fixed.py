"""Integer encodings of dyadic matrices for native differential tests."""

import sys
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from projection import RANKS, multiply, partials, partition, sum_partials


def _entries(m, n, seed, scale):
    def entry(i):
        return ((11 * i * i + 7 * i + 3 * seed) % 37 - 18) * scale + i % 5 - 2

    return [[entry(i * n + j) for j in range(n)] for i in range(m)]


def _decode(matrix, bits):
    return [[Fraction(x, 1 << bits) for x in row] for row in matrix]


def _widths(h):
    for p in RANKS:
        q, r = divmod(h, p)
        balanced = [q + (i < r) for i in range(p)]
        yield balanced
        skew = [1] * (p - 1) + [h - p + 1]
        if skew != balanced:
            yield skew


def records():
    """Check integer projections against independently scaled rational inputs."""
    for m, k, h, n, scale in (
        (1, 3, 8, 1, 1),
        (2, 5, 19, 11, 11),
        (3, 7, 32, 13, 107),
        (2, 4, 67, 33, 1009),
        (2, 5, 29, 17, 100003),
    ):
        x = _entries(m, k, 1, scale)
        w1 = _entries(k, h, 2, scale)
        w2 = _entries(h, n, 3, 37)
        bits = [7, 9, 5]
        output = multiply(multiply(x, w1), w2)
        a, b, c = [_decode(t, f) for t, f in zip([x, w1, w2], bits)]
        if _decode(output, sum(bits)) != multiply(a, multiply(b, c)):
            raise ArithmeticError("fixed-point scale mismatch")
        widths = list(_widths(h))
        for layout in widths:
            if sum_partials(partials(x, w1, w2, partition(layout))) != output:
                raise ArithmeticError("integer sharding mismatch")
        yield dict(kind="fixed_point", x=x, w1=w1, w2=w2, fraction_bits=bits,
                   widths=widths, output=output)
