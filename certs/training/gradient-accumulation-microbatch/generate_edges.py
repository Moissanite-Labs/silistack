"""Produce clipping and binary32 traces. No access to verifier code."""

import json
import struct
from fractions import Fraction as Q


def emit(**record):
    print(json.dumps(record, sort_keys=True, separators=(",", ":")))


def clipping():
    # Collinearity reduces the Euclidean projection to a scalar clamp.
    for direction, radius in (((1,), 1), ((3, 4), 5), ((2, -3, 6), 7)):
        for m in (2, 4, 8, 16):
            for a, b in ((3, -2), (8, -2), (-3, 2), (3, -3), (1, 0),
                         (5, 2), (2, -1)):
                clip_row(direction, radius, [a, b] * (m // 2))
        clip_row(direction, radius, [2, 2, 2, -4])

    # Reflected 3-4-5 vectors cancel only on their first axis.
    for radius in (1, 4):
        emit(kind="clip", limit=radius, gradients=[[4, 3], [-4, 3]],
             before=["0", str(Q(3 * radius, 5))], after=["0", str(min(3, radius))])


def clip_row(direction, radius, multiples):
    def clamp(t):
        return max(-1, min(1, t))

    def vector(scale):
        return [str(scale * v) for v in direction]

    first = Q(sum(map(clamp, multiples)), len(multiples))
    last = clamp(Q(sum(multiples), len(multiples)))
    emit(kind="clip", limit=radius,
         gradients=[[k * v for v in direction] for k in multiples],
         before=vector(first), after=vector(last))


def single(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bits(x):
    return struct.pack(">f", x).hex()


def trace(values):
    plain = compensated = carry = 0.0
    for x in values:
        plain = single(plain + x)
        adjusted = single(x - carry)
        total = single(compensated + adjusted)
        carry = single(single(total - compensated) - adjusted)
        compensated = total
    return [bits(plain), bits(compensated)]


def rounding():
    for m in (64, 128):
        large = 10**8  # units of one tenth
        small = [1] * (m - m % 10)
        padded = [2, -2] * ((m - len(small) - 2) // 2)
        for case, units in (
            ("absorb", [large] + small + padded + [0]),
            ("cancel", [large] + small + padded + [-large]),
            ("lost", [10**9, 10, -(10**9)] + [0] * (m - 3)),
        ):
            values = [single(u / 10) for u in units]
            emit(kind="round", case=case, tenths=units,
                 exact=str(Q(sum(units), 10)), forward=trace(values),
                 reverse=trace(list(reversed(values))),
                 by_size=trace(sorted(values, key=abs, reverse=True)))


if __name__ == "__main__":
    clipping()
    rounding()
