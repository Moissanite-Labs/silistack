"""Small exhaustive checks independent of the serialized records."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import algebra
import moments
import quant


def check(condition, label):
    if not condition:
        raise ValueError(label)


def invalid_inputs():
    cases = [
        (algebra.fwht, []),
        (algebra.fwht, [1, 2, 3]),
        (algebra.fwht, [1] * 12),
        (algebra.matrix, 6),
        (algebra.gram, ()),
        (algebra.dot, [1], [1, 2]),
        (algebra.gram, ((1, 0), (0, 1))),
        (algebra.gram, ((1, 1), (1, 1))),
        (algebra.gram, ((1, 1), (-1, 1))),
        (algebra.gram, ((1, 1), (1,))),
        (algebra.blocks, 12, 4, [1] * 47),
        (algebra.stats, []),
        (algebra.stats, [0] * 4),
        (moments.measure, algebra.matrix(4), [0] * 4, 1),
        (moments.measure, algebra.matrix(4), [1] * 4, 0),
        (moments.measure, algebra.matrix(4), [1] * 3, 2),
        (quant.rtn, [], 2),
        (quant.rtn, [1], 1),
        (quant.rtn, [1, Fraction(3, 2)], 4),
        (quant.rtn, [1], Fraction(4)),
    ]
    for function, *args in cases:
        try:
            function(*args)
        except ValueError:
            continue
        raise ValueError(f"accepted invalid input to {function.__name__}: {args}")
    return len(cases)


def rounding():
    # Find a nearest code by full search. Prefer greater magnitude on ties.
    rows = [range(-m, m + 1) for m in range(65)]
    big = 1 << 200
    rows.append([2 * big, big - 1, big, big + 1, -big, 0])
    for values in rows:
        peak = max(map(abs, values))
        for bits, limit in ((2, 1), (3, 3), (4, 7)):
            levels = range(-limit, limit + 1)
            expected = []
            for v in values:
                code = min(levels, key=lambda c: (abs(v * limit - c * peak), -abs(c)))
                expected.append(Fraction(code * peak, limit))
            q, mse = quant.rtn(values, bits)
            check(q == expected, "nearest-code search")
            sse = sum((a - b) ** 2 for a, b in zip(q, values, strict=True))
            check(mse * len(values) == sse, "MSE normalization")
            check(4 * mse * limit**2 <= peak**2, "half-step bound")
            check(quant.rtn([-3 * v for v in values], bits) ==
                  ([-3 * v for v in q], 9 * mse), "RTN homogeneity")
    return 3 * len(rows)


def small_vectors():
    count = 0
    for n, radius in ((2, 2), (4, 2), (8, 1)):
        h = algebra.matrix(n)
        for x in product(range(-radius, radius + 1), repeat=n):
            if not any(x):
                continue
            a = algebra.fwht(x)
            check(a == algebra.dense(h, x), "dense product")
            check(algebra.fwht(a) == [n * v for v in x], "involution")
            y = [i - x[i] for i in range(n)]
            check(algebra.dot(a, algebra.fwht(y)) == n * algebra.dot(x, y), "dot product")
            mu, kappa = algebra.stats(x)
            check(algebra.stats([Fraction(v, -3) for v in x]) == (mu, kappa), "shape scaling")
            energy = sum(v * v for v in x)
            check(mu * energy == n * max(v * v for v in x), "coherence")
            check(kappa * energy**2 == n * sum(v**4 for v in x), "fourth moment")
            count += 1
    return count


def sign_cubes():
    # Enumerate lexicographically and use a fresh dense product for each mask.
    count = 0
    for n in (2, 4):
        h = algebra.matrix(n)
        for x in product(range(-2, 3), repeat=n):
            if not any(x):
                continue
            fourth = 0
            for pattern in product((-1, 1), repeat=n):
                dx = [a * b for a, b in zip(x, pattern, strict=True)]
                fourth += sum(v**4 for v in algebra.dense(h, dx))
            raw, mean = moments.measure(h, x, 3)
            check(raw * 3**4 * (1 << n) == fourth, "sign enumeration")
            energy = sum(v**2 for v in x)
            check(mean * n * energy**2 * (1 << n) == fourth, "expected kurtosis")
            check((mean == 1) == (sum(v != 0 for v in x) == 1), "lower endpoint")
            flat = len(set(map(abs, x))) == 1
            check((mean == 3 - Fraction(2, n)) == flat, "upper endpoint")
            count += 1
    return count


def tensor_columns():
    # Every basis vector singles out a column of the literal Kronecker product.
    count = 0
    for p in (12, 20, 28):
        h = algebra.matrix(p)
        for col in range(2 * p):
            x = [0] * (2 * p)
            x[col] = 1
            expected = []
            for row in h:
                a = row[col // 2]
                expected.extend((a, -a if col % 2 else a))
            actual = algebra.blocks(p, 2, x)
            check(actual == expected, "tensor column order")
            check(algebra.blocks(p, 2, actual) == [2 * p * v for v in x], "tensor inverse")
            count += 1
    return count


def main():
    groups = (invalid_inputs, rounding, small_vectors, sign_cubes, tensor_columns)
    results = {group.__name__: group() for group in groups}
    print(f"Python boundary cases={sum(results.values())}",
          *(f"{name}={n}" for name, n in results.items()))


if __name__ == "__main__":
    main()
