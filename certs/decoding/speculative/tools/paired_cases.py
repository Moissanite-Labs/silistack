"""Cross-language answers from a Fraction oracle and explicit ticket lists."""

from fractions import Fraction
from itertools import accumulate, product

from speculative_certs.coupling import couple


def vectors():
    # Include the largest legal product and changes of scale and coordinate.
    for total in range(1, 6):
        triples = [(a, b, total - a - b) for a in range(total + 1)
                   for b in range(total + 1 - a)]
        yield from product(triples, repeat=2)
    d = 2**32 - 1
    yield (d, 0, 0), (0, d, 0)
    yield (d - 1, 1, 0), (d // 2, 3, d - d // 2 - 3)


def rows():
    """Each query has six scalar fields and five triples. See tests/paired.c."""
    for p, q in vectors():
        d = sum(p)
        law = couple([Fraction(x, d) for x in p], [Fraction(x, d) for x in q])
        a = int(d * law.alpha)
        r = tuple(int(d * x) for x in law.fallback)
        c, qc = tuple(accumulate(r)), tuple(accumulate(q))
        h = max(d - a, 1)
        arrays = p + q + r + c + qc
        yield (0, d, a, 0, 0, 1) + arrays
        yield (2, d, a, 0, 0, 1) + arrays
        # Corrupt each supplied field separately, preserving the C type.
        for col in (1, 2, *range(6, 18)):
            invalid = list((2, d, a, 0, 0, 0) + arrays)
            invalid[col] ^= 1
            yield tuple(invalid)
        for i, j in product(range(3), repeat=2):
            count = law.joint(i, j) * d * h
            if count.denominator != 1:
                raise ArithmeticError("nonintegral rank count")
            yield (4, d, a, i, j, int(count)) + arrays
        for x in sorted({0, *c, *(end - 1 for end in c if end)}):
            answer = sum(end <= x for end in c)
            yield (1, d, a, x, 0, answer) + arrays
        if d <= 5:
            rem = [i for i, mass in enumerate(r) for _ in range(mass)]
            outputs = [j if slot < p[j] else token
                       for j, mass in enumerate(q) for slot in range(mass)
                       for token in (rem or [None])]
            for rank, token in enumerate(outputs):
                yield (3, d, a, rank, 0, token) + arrays
        else:
            for rank in (0, d * h - 1):
                ticket, fallback = divmod(rank, h)
                j = sum(end <= ticket for end in qc)
                token = j if ticket < sum(q[:j]) + p[j] else sum(end <= fallback for end in c)
                yield (3, d, a, rank, 0, token) + arrays
        yield (3, d, a, d * h, 0, 3) + arrays

    # Broken certificates with otherwise consistent prefixes and overlap.
    for p, q, r, d, a in [
        ((0, 0, 0), (0, 0, 0), (0, 0, 0), 0, 0),
        ((1, 1, 0), (1, 2, 0), (0, 0, 0), 3, 3),
        ((2, 1, 0), (1, 1, 0), (1, 0, 0), 3, 2),
        ((2, 1, 0), (1, 0, 2), (0, 2, 0), 3, 1),
    ]:
        yield (2, d, a, 0, 0, 0) + p + q + r + tuple(accumulate(r)) + tuple(accumulate(q))


def mismatch(funcs, row):
    op, d, a, x, y, answer = row[:6]
    p, q, r, c, qc = (row[i:i+3] for i in range(6, 21, 3))
    fn = funcs[op]
    if op == 0:
        return fn(p, q) != (a, r, c)
    if op == 1:
        return fn(c, x) != answer
    if op == 2:
        return fn(p, q, d, r, c, a) != answer
    if op == 3:
        return fn(p, qc, c, x) != answer
    return fn(p, q, d - a, x, y) != answer
