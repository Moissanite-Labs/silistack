"""Exact rational oracle for the native Q16 chain, by symbolic composition."""

from fractions import Fraction as Q
from functools import lru_cache
from random import Random

SCALE = 1 << 16
LIMIT = 1 << 24


@lru_cache(maxsize=128)
def coefficients(length):
    """Return A,B,C,D,E such that X=x+A*y²+B*y+C and Y=D*y+E."""
    if type(length) is not int or not 1 <= length <= 128:
        raise ValueError("invalid chain length")
    a, b, c, d, e = 0, Q(0), Q(0), 1, Q(0)
    for i in range(length):
        sign = (1, -1, 1)[i % 3]
        a += sign * d * d
        b += 2 * sign * d * e
        c += sign * e * e + Q(i % 5 - 2, SCALE)
        d, e = -d, Q(i % 7 - 3, 256) - e
    return a, b, c, d, e


def encode(value):
    scaled = value * SCALE
    if scaled.denominator != 1 or not -(1 << 63) <= scaled < (1 << 63):
        raise ArithmeticError("output cannot be represented exactly in signed Q16")
    return scaled.numerator


def evaluate(length, lane):
    """Consume one lane of six Q16 integers and return primal, JVP and VJP pairs."""
    if len(lane) != 6 or any(type(z) is not int or abs(z) > LIMIT for z in lane):
        raise ValueError("invalid Q16 lane")
    if any(lane[i] % 256 for i in (1, 3, 4)):
        raise ValueError("off the exact product grid")
    a, b, c, d, e = coefficients(length)
    x, y, ux, uy, vx, vy = (Q(z, SCALE) for z in lane)
    slope = 2 * a * y + b
    output = (x + (a * y + b) * y + c, d * y + e)
    jvp = (ux + slope * uy, d * uy)
    vjp = (vx, slope * vx + d * vy)
    if jvp[0] * vx + jvp[1] * vy != ux * vjp[0] + uy * vjp[1]:
        raise ArithmeticError("fixed-point pairing mismatch")
    return tuple(map(encode, output + jvp + vjp))


def lanes(count):
    """Boundary cases followed by reproducible independent directions and probes."""
    edges = (
        (LIMIT, -LIMIT, LIMIT, -LIMIT, LIMIT, -LIMIT),
        (-LIMIT, LIMIT, -LIMIT, LIMIT, -LIMIT, LIMIT),
        (0, 0, 0, 0, 0, 0),
        (-1, -256, 1, 256, -256, 3),
    )
    rng = Random(314159)
    for j in range(count):
        if j < len(edges):
            yield edges[j]
        else:
            yield tuple(rng.randint(-LIMIT // grid, LIMIT // grid) * grid
                        for grid in (1, 256, 1, 256, 256, 1))


def records():
    for length, lane in enumerate(tuple(lanes(132))[4:], 1):
        yield {"kind": "fixed", "id": str(length), "length": length,
               "input": list(lane), "output": list(evaluate(length, lane))}
