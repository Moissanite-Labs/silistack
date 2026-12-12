"""Numerical baselines for the common mutation experiments.

These routines operate on finite ordinary magnitudes with correctly shaped
buffers. They intentionally use the host arithmetic of the interpreter.
They are subjects of tests, never the definition of a correct answer.
"""

from math import copysign, exp, floor


def attention(scores, values, tile):
    n, d = len(scores), len(values) // len(scores)
    m = scores[0]
    mass = 0.0
    out = [0.0] * d
    for first in range(0, n, tile):
        count = min(tile, n - first)
        local_max = max(scores[first:first + count])
        weights = [exp(scores[first + i] - local_max) for i in range(count)]
        local_mass = sum(weights)
        pivot = max(m, local_max)
        a, b = exp(m - pivot), exp(local_max - pivot)
        mass = a * mass + b * local_mass
        m = pivot
        v = values[first * d:]
        local = [0.0] * d
        for i in range(count):
            for j in range(d):
                local[j] += weights[i] * v[i * d + j]
        for j in range(d):
            out[j] = a * out[j] + b * local[j]
    return [item / mass for item in out]


def fwht(x):
    d = len(x)
    span = 1
    while span < d:
        for base in range(0, d, 2 * span):
            for j in range(base, base + span):
                u, v = x[j], x[j + span]
                x[j] = u + v
                x[j + span] = u - v
        span *= 2
    return x


def _away(x):
    return int(copysign(floor(abs(x) + 0.5), x))


def pack(matrix, bits):
    limit = (1 << (bits - 1)) - 1
    scales, payload = [], bytearray()
    for start in range(0, len(matrix), 32):
        keys = matrix[start:start + 32]
        peak = max(map(abs, keys))
        scale = peak / limit
        scales.append(scale)
        codes = bytearray(4 * bits)
        for j in range(32):
            z = 0 if not scale else _away(keys[j] / scale)
            z = max(-limit, min(limit, z))
            shift = (j * bits) % 8
            index = (j * bits) // 8
            if shift == 0:
                codes[index] = 0
            codes[index] |= ((z + limit) << shift) & 255
        payload.extend(codes)
    return scales, bytes(payload)


def dot(query, scales, payload, bits):
    d = len(query)
    limit = (1 << (bits - 1)) - 1
    mask = (1 << bits) - 1
    out = []
    for i in range(len(scales) * 32 // d):
        total = 0.0
        for base in range(0, d, 32):
            offset = i * d + base
            codes = payload[offset * bits // 8:]
            p = [0.0] * 32
            for j in range(32):
                field = codes[(j * bits) // 8] >> ((j * bits) % 8)
                level = (field & mask) - limit
                p[j] = query[base + j] * level
            for gap in (16, 8, 4, 2, 1):
                for j in range(gap):
                    p[j] += p[j + gap]
            total += p[0] * scales[offset // 32]
        out.append(total)
    return out
