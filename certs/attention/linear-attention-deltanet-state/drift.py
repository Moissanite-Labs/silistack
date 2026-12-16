"""Rounding witnesses with exactly representable inputs and WY factors."""

from fractions import Fraction
from math import sqrt
from struct import Struct


# Start at I. Set all values to zero and all gates to one. Each key has
# squared length 8, so the reflection step is exactly 1/4 in both formats.
KEYS = ((2, 1, 1, 1, 1),
        (1, -2, 1, 1, 1),
        (1, 1, 2, -1, 1),
        (1, -1, 1, 2, 1))
REPEATS = 256
C = len(KEYS)
D = len(KEYS[0])
UNIT = [[int(i == j) for j in range(D)] for i in range(D)]
BINARY32 = Struct(">f")


def rounded(x):
    # Products of two binary32 numbers need at most 48 significand bits.
    # Sums with exponent gap <= 26 fit in 51 bits. For a larger gap the
    # smaller term cannot move the larger to a binary32 rounding midpoint.
    return BINARY32.unpack(BINARY32.pack(x))[0]


def dot32(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total = rounded(total + rounded(x * y))
    return total


def reflect32(state, key):
    result = []
    for row in state:
        gain = rounded(0.25 * dot32(row, key))
        result.append([rounded(x - rounded(gain * y))
                       for x, y in zip(row, key, strict=True)])
    return result


def factors32():
    # Forward substitution on the four right hand sides, then W = T K.
    t = []
    for i, key in enumerate(KEYS):
        lower = [rounded(0.25 * dot32(key, k)) for k in KEYS[:i]]
        t.append([rounded((0.25 if i == j else 0.0)
                          - dot32(lower, [row[j] for row in t]))
                  for j in range(C)])
    w = [[dot32(row, col) for col in zip(*KEYS)] for row in t]
    return t, w


def chunk32(state, w):
    # S - (S W^T) K, rounding each multiply, add and subtract separately.
    result = []
    for row in state:
        gains = [dot32(row, key) for key in w]
        result.append([rounded(x - dot32(gains, col))
                       for x, col in zip(row, zip(*KEYS), strict=True)])
    return result


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def exact_block(t, w):
    # A unit lower triangular system has a unique solution. Certify both
    # binary32 factors as exact dyadics before using them in the exact path.
    t = [[Fraction(x) for x in row] for row in t]
    w = [[Fraction(x) for x in row] for row in w]
    for i, key in enumerate(KEYS):
        if dot(key, key) != 8:
            raise ValueError("reflection norm")
        for j in range(C):
            lhs = 4 * t[i][j] + sum(dot(key, KEYS[h]) * t[h][j] for h in range(i))
            if lhs != int(i == j):
                raise ValueError("triangular residual")
        if w[i] != [dot(t[i], col) for col in zip(*KEYS)]:
            raise ValueError("corrected key residual")
    # Clear denominators in I - W^T K. A product of C reflections has
    # denominator dividing 4^C.
    block = [[4**C * (int(i == j) - dot(a, b))
              for j, b in enumerate(zip(*KEYS))]
             for i, a in enumerate(zip(*w))]
    if any(x.denominator != 1 for row in block for x in row):
        raise ValueError("block scale")
    return [[int(x) for x in row] for row in block]


def check_exact(block, start):
    # At step t the integer states represent numerators over 4^t.
    direct = packed = start
    scale = 1
    for _ in range(REPEATS):
        for key in KEYS:
            next_state = []
            for row in direct:
                coeff = dot(row, key)
                next_state.append([4 * x - coeff * y
                                   for x, y in zip(row, key, strict=True)])
            direct = next_state
            scale *= 4
            gram = [[dot(a, b) for b in zip(*direct)] for a in zip(*direct)]
            if gram != [[scale * scale * x for x in row] for row in UNIT]:
                raise ValueError("exact Gram residual")
        packed = [[dot(row, col) for col in zip(*block)] for row in packed]
        if direct != packed:
            raise ValueError("exact chunk residual")


def measure(direct, packed):
    # Evaluate both squared Frobenius norms as exact rational numbers.
    a = [[Fraction(x) for x in row] for row in direct]
    b = [[Fraction(x) for x in row] for row in packed]
    gram = sum((dot(x, y) - int(i == j))**2
               for i, x in enumerate(zip(*a)) for j, y in enumerate(zip(*a)))
    gap = sum((x - y)**2 for r, s in zip(a, b, strict=True)
              for x, y in zip(r, s, strict=True))
    if gram <= 0 or gap <= 0:
        raise ValueError("missing binary32 drift")
    # Regression values cross-checked by rounding exact fractions to the
    # nearest even 24-bit significand after each operation.
    if gram != Fraction(72811678115822672951, 2**102) or gap != Fraction(659989, 2**54):
        raise ValueError("binary32 regression")
    return gram, gap


def mutations(t, w, block, direct, packed):
    def corrupt(a):
        changed = [row.copy() for row in a]
        changed[-1][-1] += 1
        return changed

    cases = [
        ("triangular residual", exact_block, corrupt(t), w),
        ("corrected key residual", exact_block, t, corrupt(w)),
        ("exact Gram residual", check_exact, block, corrupt(UNIT)),
        ("exact chunk residual", check_exact, corrupt(block), UNIT),
        ("missing binary32 drift", measure, UNIT, packed),
        ("missing binary32 drift", measure, direct, direct),
        ("binary32 regression", measure, direct, corrupt(packed)),
    ]
    for expected, test, *args in cases:
        try:
            test(*args)
        except ValueError as error:
            if str(error) != expected:
                raise
        else:
            raise ValueError(f"undetected mutation for {expected}")
    return len(cases)


def main():
    t, w = factors32()
    block = exact_block(t, w)
    check_exact(block, UNIT)
    direct = packed = UNIT
    for _ in range(REPEATS):
        for key in KEYS:
            direct = reflect32(direct, key)
        packed = chunk32(packed, w)
    gram, gap = measure(direct, packed)
    rejected = mutations(t, w, block, direct, packed)
    print(f"reflections={C * REPEATS} chunks={REPEATS} "
          f"exact_gram=0 exact_chunk_gap=0 drift_mutations_rejected={rejected}")
    print(f"binary32 gram_squared={gram} chunk_gap_squared={gap} "
          f"gram_norm={sqrt(gram):.9g} chunk_gap_norm={sqrt(gap):.9g}")


if __name__ == "__main__":
    main()
