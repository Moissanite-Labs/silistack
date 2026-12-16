"""Exact fixed-point attention with base-2 logits and a Q16 normalizer."""

from itertools import product

SHAPES = tuple(product((256, 1024, 4096), (64, 128)))
TILES = (16, 32, 64, 128, 256)
Q = 16


def fixture(n, d):
    """Return one deterministic row shared with the rounding experiment."""
    if (n, d) not in SHAPES:
        raise ValueError("unsupported kernel shape")
    scores = tuple(min((i * 29 + 5) % 20, 14) + 3 * i // n for i in range(n))
    values = tuple(
        tuple(
            ((i + 1) * 73856093 ^ (j + 1) * 19349663 ^ i * j * 83492791) % 255 - 127
            for j in range(d)
        )
        for i in range(n)
    )
    return scores, values


def _direct(scores, values):
    """Accumulate unshifted weights first, then convert to the Q16 scale."""
    m = max(scores)
    raw = tuple(1 << k for k in scores)
    scale = 1 << (Q - m)
    numerators = tuple(scale * sum(w * x for w, x in zip(raw, column))
                       for column in zip(*values))
    return m, scale * sum(raw), *numerators


def tiled(scores, values, tile):
    """Accumulate generated rows, checking every nontrivial rescale."""
    if not values:
        raise ValueError("empty value matrix")
    n, d = len(scores), len(values[0])
    if (n, d) not in SHAPES or tile not in TILES:
        raise ValueError("unsupported kernel dimensions or tile")
    if len(values) != n or any(len(row) != d for row in values):
        raise ValueError("wrong value shape")
    m = mass = 0
    accum = [0] * d
    for start in range(0, n, tile):
        block = scores[start:start + tile]
        if min(block) < 0 or max(block) > Q:
            raise ValueError("score outside fixed-point domain")
        new_m = max(m, max(block))
        shift = new_m - m
        if shift:
            factor = 1 << shift
            if mass % factor or any(x % factor for x in accum):
                raise ValueError("inexact state rescale")
            mass //= factor
            accum = [total >> shift for total in accum]
        m = new_m
        for i, score in enumerate(block, start):
            w = 1 << (Q - m + score)
            mass += w
            for j, value in enumerate(values[i]):
                accum[j] += value * w
    return m, mass, *accum


def records():
    for n, d in SHAPES:
        yield "K", n, d, *_direct(*fixture(n, d))


def verify(fields):
    if len(fields) < 4 or fields[:2] not in SHAPES or len(fields) != fields[1] + 4:
        raise ValueError("invalid kernel record shape")
    row = fixture(*fields[:2])
    expected = fields[2:]
    if _direct(*row) != expected:
        raise ValueError("wrong fixed-point answer")
    for tile in TILES:
        if tiled(*row, tile) != expected:
            raise ValueError(f"kernel state differs at B={tile}")
