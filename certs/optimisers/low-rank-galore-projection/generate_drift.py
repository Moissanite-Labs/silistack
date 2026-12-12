"""Record a binary32 trace with a rounding step after every operation."""

from math import sqrt
from struct import pack, unpack


def f32(x):
    return unpack(">f", pack(">f", x))[0]


def dot(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total = f32(total + f32(x * y))
    return total


def unit(a):
    length = f32(sqrt(dot(a, a)))
    return [f32(x / length) for x in a]


def multiply(a, b):
    return [[dot(row, col) for col in zip(*b)] for row in a]


def energy(a):
    entries = [x for row in a for x in row]
    return dot(entries, entries)


def bits(a):
    return [[pack(">f", x).hex() for x in row] for row in a]


def records():
    u, v = (10, 10, 5), (2, 5, -14)
    g = [[x, y, x - y] for x, y in zip(u, v)]
    for k in (0, 10001, 1000001):
        b = [k * x + y for x, y in zip(u, v)]
        if k == 0:
            pt = [[f32(x / 15) for x in col] for col in (u, v)]
        else:
            p = unit(u)
            alpha = dot(p, b)
            q = unit([f32(y - f32(alpha * x)) for x, y in zip(p, b)])
            pt = [p, q]
        basis = list(zip(*pt))
        reduced = multiply(pt, g)
        lifted = multiply(basis, reduced)
        yield {
            "k": k,
            "X": [[x, y] for x, y in zip(u, b)],
            "G": g,
            "energy": sum(x * x for row in g for x in row),
            "P_bits": bits(basis),
            "gram_bits": bits(multiply(pt, basis)),
            "R_bits": bits(reduced),
            "reconstruction_bits": bits(lifted),
            "energy_bits": bits([[energy(g), energy(lifted)]])[0],
        }
