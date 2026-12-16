"""Flat integer-weight oracle. No imports from the tiled implementation."""

from fractions import Fraction
from typing import NamedTuple


class Ref(NamedTuple):
    m: Fraction | None
    ell: Fraction
    o: tuple
    output: tuple | None
    p: tuple
    dp: tuple
    D: Fraction | None
    ds: tuple | None


def selected(n, mask):
    """Construct a set of keys by range operations, independently of Mask.allows."""
    keys = set(range(n))
    if mask.query is not None:
        end = min(n, max(0, mask.query + 1))
        keys = set(range(end))
        if mask.window is not None:
            start = max(0, mask.query + 1 - mask.window)
            keys &= set(range(start, end)) | set(range(min(n, mask.sinks)))
    if mask.blocks is not None:
        keys &= {j for j in range(n) if divmod(j, mask.block_size)[0] in mask.blocks}
    return sorted(keys)


def reference(scores, values, mask, grad, base=2):
    """Evaluate a valid row by clearing all weight denominators at once."""
    n = len(scores)
    keys = selected(n, mask)
    zero = Fraction(0)
    dp = tuple(sum((x * y for x, y in zip(row, grad, strict=True)), zero) for row in values)
    if not keys:
        return Ref(None, zero, (zero,) * len(grad), None, (zero,) * n, dp, None, None)

    low = min(scores[j] for j in keys)
    high = max(scores[j] for j in keys)
    a, b = Fraction(base).as_integer_ratio()
    weights = [0] * n
    for j in keys:
        above = Fraction(scores[j] - low)
        below = Fraction(high - scores[j])
        if above.denominator != 1 or below.denominator != 1:
            raise ValueError("fractional exponent")
        weights[j] = a ** above.numerator * b ** below.numerator

    mass = sum(weights)
    scale = a ** int(high - low)
    moments = [
        sum((weights[j] * values[j][k] for j in keys), zero)
        for k in range(len(grad))
    ]
    o = tuple(x / scale for x in moments)
    output = tuple(x / mass for x in moments)
    p = tuple(Fraction(w, mass) for w in weights)
    D = sum((weights[j] * dp[j] for j in keys), zero) / mass

    # Multiply by the full softmax Jacobian. Neither D nor output enters this path.
    ds = tuple(
        sum((weights[j] * ((mass if j == k else 0) - weights[k]) * dp[k]
             for k in keys), zero) / (mass * mass)
        if weights[j] else zero
        for j in range(n)
    )
    return Ref(Fraction(high), Fraction(mass, scale), o, output, p, dp, D, ds)
