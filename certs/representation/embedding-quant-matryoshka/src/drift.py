"""Two strict cosine inversions computed without host floating point.

Each vector repeats a pair of positive rationals 128 times. Arrays of scores
always follow document order (x, y). The squared cosines preserve that order
because all dot products are positive. The arithmetic experiment uses separate
products and balanced pairwise sums, with one precision throughout.
"""

from fractions import Fraction
import json
from math import isqrt


def _rn(value: Fraction, p: int, *, root: bool = False) -> Fraction:
    """Round a positive normal value or its square root to nearest, ties even.

    Both formats have eight exponent bits. Reject anything outside the normal
    range used in the experiment. No approximation to the root is needed.
    """
    if value <= 0 or p not in (8, 24):
        raise ValueError("expected a positive operand and precision 8 or 24")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    if root:
        exponent //= 2
    if not -126 <= exponent <= 127:
        raise OverflowError("result outside normal exponent range")
    step = Fraction(2) ** (exponent + 1 - p)
    scaled = value / (step * step if root else step)
    lower = isqrt(int(scaled)) if root else int(scaled)
    middle = Fraction(2 * lower + 1, 2)
    if root:
        middle *= middle
    if scaled > middle or (scaled == middle and lower % 2):
        lower += 1
    result = lower * step
    if result >= 2**128:
        raise OverflowError("rounding overflow")
    return result


def _cos2(q, x):
    dot = sum(a * b for a, b in zip(q, x, strict=True))
    if dot <= 0:
        raise ValueError("squared comparison requires positive dot products")
    return Fraction(dot * dot, sum(a * a for a in q) * sum(b * b for b in x))


def _tree_dot(a, b, p):
    level = [_rn(u * v, p) for u, v in zip(a, b, strict=True)]
    if not level or len(level) & (len(level) - 1):
        raise ValueError("the balanced tree needs a power of two leaves")
    while len(level) > 1:
        level = [_rn(level[i] + level[i + 1], p) for i in range(0, len(level), 2)]
    return level[0]


def _tree_cos(q, x, p):
    norm_product = _rn(_tree_dot(q, q, p) * _tree_dot(x, x, p), p)
    return _rn(_tree_dot(q, x, p) / _rn(norm_product, p, root=True), p)


def _witness(name, p):
    # For q = ones and a document alternating c+r and c-r, cos² = c²/(c²+r²).
    # Straddle the rounding midpoint just below 1. In units of the input
    # spacing, x's offsets round apart while y's offsets round together.
    step = Fraction(1, 2 ** (p - 1))
    center = Fraction(3, 2) + Fraction(1, 2 ** (p // 2 + 1))
    radius = 3 * 2 ** (p // 2 - 2) * step
    x_center, x_radius = center + step / 2, radius + step / 8
    y_radius = radius + 3 * step / 8
    q = (Fraction(1),) * 256
    x = (x_center + x_radius, x_center - x_radius) * 128
    y = (center + y_radius, center - y_radius) * 128

    raw = [_cos2(q, doc) for doc in (x, y)]
    rq, rx, ry = (tuple(_rn(t, p) for t in v) for v in (q, x, y))
    stored = [_cos2(rq, doc) for doc in (rx, ry)]
    scores = [_rn(s, p, root=True) for s in raw]
    input_scores = [_rn(s, p, root=True) for s in stored]
    tree_scores = [_tree_cos(rq, doc, p) for doc in (rx, ry)]
    below_one = 1 - Fraction(1, 2**p)
    if not (raw[0] > raw[1] and stored[0] < stored[1]
            and scores == [1, below_one]
            and input_scores == tree_scores == [below_one, 1]):
        raise ArithmeticError("failed to reproduce the strict cosine inversion")

    return {
        "format": name,
        "dimension": len(q),
        "q_pair": list(map(str, q[:2])),
        "x_pair": list(map(str, x[:2])),
        "y_pair": list(map(str, y[:2])),
        "exact_cos2": list(map(str, raw)),
        "stored_cos2": list(map(str, stored)),
        "exact_rounded": list(map(str, scores)),
        "stored_rounded": list(map(str, input_scores)),
        "tree_rounded": list(map(str, tree_scores)),
    }


def witnesses():
    """Return the two records with all rationals written in lowest terms."""
    return [_witness("binary32", 24), _witness("bf16", 8)]


def render() -> str:
    """Serialize the examples as deterministic JSON lines."""
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in witnesses())


if __name__ == "__main__":
    print(render(), end="")
