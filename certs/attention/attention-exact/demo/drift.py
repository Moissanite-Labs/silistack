"""Isolated floating-point contrast for the N=256, d=64 kernel fixture.

This models a generic low-precision block reduction.
Max shifts and base-two weights are exact here. Round every multiplication,
addition and output division to the selected type, with no fused operations.
"""
import sys
from itertools import combinations
from math import frexp, ldexp
from pathlib import Path
from struct import pack, unpack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from kernel import fixture

N = 256
D = 64
TILES = (16, 64, 256)


def bf16(value):
    # Nonzero intermediates here stay in bfloat16's normal range. Round
    # directly to 8 significant bits, avoiding a second binary32 rounding.
    frac, exp = frexp(value)
    if value != 0 and not -125 <= exp <= 127:
        raise ValueError("outside demonstration range")
    return ldexp(round(frac * 256), exp - 8)


def binary16(value):
    return unpack(">e", pack(">e", value))[0]


def binary32(value):
    return unpack(">f", pack(">f", value))[0]


def online(scores, values, tile, cast):
    maximum = scores[0]
    mass = 0
    numerators = [0] * D
    for lo in range(0, N, tile):
        top = max(scores[lo:lo + tile])
        local_mass = 0
        local = [0] * D
        for i in range(lo, lo + tile):
            weight = cast(2 ** (scores[i] - top))
            local_mass = cast(local_mass + weight)
            for j, value in enumerate(values[i]):
                local[j] = cast(local[j] + cast(weight * cast(value)))
        new_top = max(maximum, top)
        a = cast(2 ** (maximum - new_top))
        b = cast(2 ** (top - new_top))
        mass = cast(cast(a * mass) + cast(b * local_mass))
        numerators = [
            cast(cast(a * total) + cast(b * part))
            for total, part in zip(numerators, local)
        ]
        maximum = new_top
    return [cast(x / mass) for x in numerators]


def main():
    scores, values = fixture(N, D)
    print("format B1 B2 different/64 max_abs_diff lane output1 output2")
    for cast in (bf16, binary16, binary32):
        out = {b: online(scores, values, b, cast) for b in TILES}
        for left, right in combinations(TILES, 2):
            diff = [abs(x - y) for x, y in zip(out[left], out[right])]
            worst = max(diff)
            if not worst > 0:
                raise ValueError("expected pairwise tiling drift")
            j = diff.index(worst)
            print(cast.__name__, left, right, sum(map(bool, diff)), worst, j,
                  out[left][j], out[right][j])


if __name__ == "__main__":
    main()
