"""Emit a cross-language batch with an integral global norm and SIMD tails."""

import json
from fractions import Fraction as Q


def unpack(bits):
    exp, frac = divmod(bits & 32767, 128)
    unit = Q(2) ** (max(1, exp) - 134)
    magnitude = (frac + 128 * (exp != 0)) * unit
    return (-magnitude if bits >> 15 else magnitude), unit


def unchanged(bits, quarters):
    value, unit = unpack(bits)
    # Compare distances to both neighbors, including the overflow threshold
    # via a virtual successor of the largest finite number.
    target = value - unit * quarters / 4
    rivals = [abs(unpack(bits + i)[0] - target) for i in (-1, 1)]
    return int((abs(value - target), bits % 2) < (min(rivals), 1 - bits % 2))


def batch():
    gradients = [10**6] * 16
    for _ in range(20):
        radius = gradients.pop(2)
        gradients.extend([3 * radius // 5, 4 * radius // 5])
    gradients.append(0)
    norm = sum(x * x for x in gradients)
    for i, size in enumerate(gradients):
        g = (-1) ** i * size
        m = (123457 * i) % 2000001 - 1000000
        v = (i % 7) * 10**11
        h = v if i % 2 else 10**12
        w = 1000000 - 50379 * i
        p = (-1) ** (i // 3) * (1000000 - i**3)
        u = (1, 127, 128, 256, 16256, 16257, 16384, 32639, 32769,
             32895, 32896, 33024, 49024, 49025, 49152, 65407)[i % 16]
        d = (2, -2, 2, 1, 2, 2, -2, -2, -1, -2, 1, -1, -2, 2, 2, 0,
             1, 3, -2, -2, 1, -1, 2, 16, -3, 0, -2, -2, 2, 1, -1, -16,
             -16, 16, -3, 3, 0)[i]
        tau = (3999999, 4000000, 4000001, 0, 10000000)[i % 5]
        second = 7 * v + g * g
        yield [g, m, v, h, w, p, u, d, 3*m + g, second, max(8*h, second),
               31*w - 4*p, norm, tau, int(norm > tau*tau), unchanged(u, d)]


if __name__ == "__main__":
    for row in batch():
        print(json.dumps(row, separators=(",", ":")))
