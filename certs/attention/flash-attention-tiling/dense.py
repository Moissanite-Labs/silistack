"""Full N by N reference. All powers are taken before any normalization."""

from fractions import Fraction
from typing import NamedTuple


class DenseRow(NamedTuple):
    maximum: int
    mass: Fraction
    moments: tuple
    probabilities: tuple
    output: tuple


def materialize(q, k, v, base, offsets, causal):
    base = Fraction(base)
    if base <= 0:
        raise ValueError("expected positive base")
    n = len(q)
    scores = [[sum(x * y for x, y in zip(query, key, strict=True)) + offsets[i]
               for key in k] for i, query in enumerate(q)]
    weights = [[Fraction(0) if causal and j > i else base ** score
                for j, score in enumerate(row)] for i, row in enumerate(scores)]
    columns = list(zip(*v, strict=True))
    result = []
    for i, row in enumerate(weights):
        z = sum(row, Fraction(0))
        p = tuple(w / z for w in row)
        moments = tuple(sum(w * x for w, x in zip(row, col, strict=True))
                        for col in columns)
        # Evaluate the convex combination separately from the raw moments.
        output = tuple(sum(w * x for w, x in zip(p, col, strict=True))
                       for col in columns)
        maximum = max(scores[i][:i + 1] if causal else scores[i])
        result.append(DenseRow(maximum, z, moments, p, output))
    return result
