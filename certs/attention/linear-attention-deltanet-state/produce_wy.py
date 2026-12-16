"""Emit exact chunk certificates. No token-by-token state recurrence is used."""

from fractions import Fraction as F
from hashlib import shake_256
import json
from math import prod
from typing import NamedTuple


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), F(0))


def multiply(a, b):
    columns = transpose(b)
    return [[dot(x, y) for y in columns] for x in a]


def add(a, b):
    return [[x + y for x, y in zip(u, v, strict=True)]
            for u, v in zip(a, b, strict=True)]


def scale(weights, matrix):
    return [[w * x for x in row] for w, row in zip(weights, matrix, strict=True)]


def factor(keys, values, rates, gamma, decay):
    """Forward substitution on all columns of diag(beta), including zero rates."""
    n = len(keys)
    gram = multiply(keys, transpose(keys))
    t = []
    for i, rate in enumerate(rates):
        row = [F(0)] * n
        row[i] = rate
        for j in range(i):
            lij = rate * decay[i][j] * gram[i][j]
            for h in range(j + 1):
                row[h] -= lij * t[j][h]
        t.append(row)
    return {
        "T": t,
        "U": multiply(t, values),
        "W": multiply(t, scale(gamma, keys)),
    }


class Chunk(NamedTuple):
    keys: tuple
    queries: tuple
    gamma: list
    decay: list
    factors: dict


def prepare(tokens):
    keys, values, queries, rates, gates = transpose(tokens)
    n = len(keys)
    gamma = [prod(gates[:i + 1]) for i in range(n)]
    # Column zero below is the decay of a write at the first token.
    decay = [[prod(gates[j + 1:i + 1], start=F(1)) if j <= i else F(0)
              for j in range(n)] for i in range(n)]
    factors = factor(keys, values, rates, gamma, decay)
    return Chunk(keys, queries, gamma, decay, factors)


def endpoint(chunk):
    """Build the affine transfer S -> S A + B before the boundary is known."""
    keys, _, gamma, decay, factors = chunk
    dk = len(keys[0])
    diagonal = [[gamma[-1] * (i == j) for j in range(dk)] for i in range(dk)]
    weighted = scale(decay[-1], keys)
    correction = multiply(transpose(factors["W"]), weighted)
    a = add(diagonal, scale([-1] * dk, correction))
    b = multiply(transpose(factors["U"]), weighted)
    return a, b


def compose(first, second):
    a, b = first
    c, d = second
    return multiply(a, c), add(multiply(b, c), d)


def boundaries(initial, chunks):
    """Inclusive doubling scan on all but the last chunk, then shift by one."""
    prefix = [endpoint(chunk) for chunk in chunks[:-1]]
    stride = 1
    while stride < len(prefix):
        # All pairs at the same depth use only the previous round.
        prefix = prefix[:stride] + [compose(prefix[i - stride], prefix[i])
                                    for i in range(stride, len(prefix))]
        stride *= 2
    return [initial] + [add(multiply(initial, a), b) for a, b in prefix]


def evaluate(start, chunk):
    keys, queries, gamma, decay, factors = chunk
    n = len(keys)
    initial = transpose(start)
    corrections = add(factors["U"], scale([-1] * n, multiply(factors["W"], initial)))

    # Each state and output depends only on the input boundary and the factors.
    states = []
    for i in range(n):
        weighted_keys = scale(decay[i][:i + 1], keys[:i + 1])
        writes = multiply(transpose(corrections[:i + 1]), weighted_keys)
        states.append(add(scale([gamma[i]] * len(start), start), writes))
    scores = multiply(queries, transpose(keys))
    masked = [[s * d for s, d in zip(x, y, strict=True)]
              for x, y in zip(scores, decay, strict=True)]
    outputs = add(scale(gamma, multiply(queries, initial)), multiply(masked, corrections))
    return {**factors, "states": states, "outputs": outputs}


def example(name, n, dk, dv):
    # A fixed byte stream makes inputs independent of interpreter RNG versions.
    stream = iter(shake_256(name.encode("ascii")).digest((2 * dk + dv) * n + dk * dv))

    def vector(length):
        return [F(next(stream) % 11 - 5, 3) for _ in range(length)]

    start = [vector(dk) for _ in range(dv)]
    tokens = []
    for i in range(n):
        key, value, query = vector(dk), vector(dv), vector(dk)
        if name == "repeated":
            key = [F((-1) ** (i + j) * (j + 1), 4) for j in range(dk)]
        if not any(key):
            key[0] = F(1)
        step = (F(1), F(1, 2), F(2), F(0), F(3, 2))[i % 5] / dot(key, key)
        gate = (F(1, 2), F(3, 4), F(1), F(2, 3))[i % 4]
        if name == "ungated":
            gate = F(1)
        if name == "signed":
            step = F(i % 5 - 2, 5)
            gate = F(3, 2) if i % 3 == 0 else gate
            if i % 7 == 1:
                key = [F(0)] * dk
        tokens.append([key, value, query, step, gate])

    partitions = {}
    for width in (1, 2, 4, 8, 16):
        chunks = [prepare(tokens[i:i + width]) for i in range(0, n, width)]
        inputs = boundaries(start, chunks)
        partitions[str(width)] = [evaluate(s, chunk)
                                  for s, chunk in zip(inputs, chunks, strict=True)]
    return dict(name=name, initial=start, tokens=tokens, partitions=partitions)


if __name__ == "__main__":
    for case in (("ungated", 32, 4, 3), ("gated", 35, 3, 2), ("signed", 17, 2, 4),
                 ("repeated", 19, 5, 2), ("scalar", 16, 1, 1)):
        print(json.dumps(example(*case), default=str, sort_keys=True, separators=(",", ":")))
