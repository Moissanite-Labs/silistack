"""Construct rational point evaluations, Bernstein bounds and orbit enclosures."""

import json
import sys
from fractions import Fraction as Q
from math import ceil, comb, floor, isqrt
from pathlib import Path

CUBIC = (Q(3, 2), Q(-1, 2), Q(0))
PADE = (Q(15, 8), Q(-10, 8), Q(3, 8))
MUON = (Q(34445, 10000), Q(-47750, 10000), Q(20315, 10000))


def controls(left, right):
    """Change power basis to degree-five Bernstein on [left, right]."""
    p = [0, MUON[0], 0, MUON[1], 0, MUON[2]]
    shifted = [sum(p[i] * comb(i, j) * left**(i-j) * (right-left)**j
                   for i in range(j, 6)) for j in range(6)]
    return [sum(shifted[j] * comb(k, j) / comb(5, j) for j in range(k+1))
            for k in range(6)]


def subdivide(name, left, right, low, high):
    values = controls(Q(left, 1000), Q(right, 1000))
    if 1000 * min(values) >= low and 1000 * max(values) <= high:
        yield dict(band=name, left=left, right=right, controls=list(map(str, values)))
    else:
        if right - left <= 1:
            raise ArithmeticError("insufficient subdivision precision")
        mid = (left + right) // 2
        yield from subdivide(name, left, mid, low, high)
        yield from subdivide(name, mid, right, low, high)


def orbit(name, seed, steps):
    """Outward rounding after bounding each monomial on a nonnegative interval."""
    scale = 10**18
    if seed == "conditioned":
        lo = isqrt(scale**2 // (10000**2 + 1))
        hi = lo + 1
    else:
        lo = hi = int(Q(seed) * scale)
    boxes = [[lo, hi]]
    a, b, c = CUBIC if name == "cubic" else MUON
    for _ in range(steps):
        x, y = Q(lo, scale), Q(hi, scale)
        lo = floor(scale * (a*x + b*y**3 + c*x**5))
        hi = ceil(scale * (a*y + b*x**3 + c*y**5))
        boxes.append([lo, hi])
    return dict(orbit=name, seed=seed, boxes=boxes)


def records():
    points = {Q(k, 64) for k in range(-160, 161)}
    for x in [Q(9, 5), Q(1, 100), Q(1, 10000), Q(27, 125), Q(65, 16)]:
        points.update([x, -x])
    for t in sorted(points):
        images = [t * (a + t*t * (b + c*t*t)) for a, b, c in (CUBIC, PADE, MUON)]
        yield dict(point=str(t), images=list(map(str, images)))
    yield from subdivide("small", 0, 270, 0, 1203)
    yield from subdivide("invariant", 270, 1203, 681, 1203)
    yield from subdivide("up", 681, 760, 1036, 1136)
    yield from subdivide("down", 1036, 1136, 681, 760)
    yield orbit("cubic", "1/100", 13)
    yield orbit("muon", "1/100", 5)
    yield orbit("muon", "1", 5)
    yield orbit("cubic", "conditioned", 5)
    yield orbit("muon", "conditioned", 5)


if __name__ == "__main__":
    default = Path(__file__).resolve().parent / "data" / "spectra.jsonl"
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else default
    with path.open("w", encoding="ascii", newline="\n") as out:
        for row in records():
            print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=out)
