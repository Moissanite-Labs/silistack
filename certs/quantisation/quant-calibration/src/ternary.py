"""Ternary row packing and dense arbitrary-precision arithmetic reference."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Packed:
    rows: int
    cols: int
    masks: bytes
    signs: bytes


def pack(matrix):
    """Write one padded mask per 64 columns and a continuous stream of signs."""
    if not matrix or not matrix[0]:
        raise ValueError("empty matrix")
    rows, cols = len(matrix), len(matrix[0])
    stride = 8 * ((cols + 63) // 64)
    masks = bytearray(rows * stride)
    signs = bytearray()
    count = 0
    for i, row in enumerate(matrix):
        if len(row) != cols:
            raise ValueError("ragged matrix")
        for j, value in enumerate(row):
            if type(value) is not int or value not in (-1, 0, 1):
                raise ValueError("expected a ternary integer")
            if value:
                masks[i*stride + j//8] |= 1 << (j % 8)
                if count % 8 == 0:
                    signs.append(0)
                if value < 0:
                    signs[-1] |= 1 << (count % 8)
                count += 1
    return Packed(rows, cols, bytes(masks), bytes(signs))


def _signed16(values, length):
    if len(values) != length or any(type(a) is not int or not -32768 <= a <= 32767
                                    for a in values):
        raise ValueError("bad int16 vector")


def oracle(matrix, scales, x):
    """Evaluate the dense formula directly, without any packed operations."""
    if not matrix or not x:
        raise ValueError("empty product")
    n = len(x)
    blocks = (n + 63) // 64
    _signed16(scales, blocks * len(matrix))
    _signed16(x, n)
    y = []
    for i, row in enumerate(matrix):
        if len(row) != n or any(type(a) is not int or abs(a) > 1 for a in row):
            raise ValueError("invalid ternary row")
        y.append(sum(w * a * scales[i*blocks + j//64]
                     for j, (w, a) in enumerate(zip(row, x))))
    return y


def example(rows, cols, percent, seed):
    """Deterministic dense fixtures with signed extrema and empty blocks."""
    rng = Random(seed)

    def value():
        return rng.choice((-1, 1)) if rng.randrange(100) < percent else 0

    def vector(length):
        edge = (-32768, 32767, -1, 0, 1)
        return [edge[i] if i < len(edge) else rng.randrange(-32768, 32768)
                for i in range(length)]

    matrix = [[value() for _ in range(cols)] for _ in range(rows)]
    return matrix, vector(rows * ((cols + 63) // 64)), vector(cols)


def records():
    for i, dims in enumerate(((1, 1, 0), (2, 9, 100), (3, 65, 58), (2, 129, 3),
                              (1, 513, 81))):
        matrix, scales, x = example(*dims, seed=i+313)
        p = pack(matrix)
        yield {"kind": "ternary", "matrix": matrix, "scales": scales, "x": x,
               "masks": p.masks.hex(), "signs": p.signs.hex(),
               "y": oracle(matrix, scales, x)}


def verify(r):
    """Read the wire image bit by bit, independent of the writer and C library."""
    if (type(r) is not dict or r.keys() != {"kind", "matrix", "scales", "x", "masks", "signs", "y"}
            or r["kind"] != "ternary"):
        raise ValueError("invalid ternary record")
    if any(type(r[key]) is not list for key in ("matrix", "scales", "x", "y")):
        raise ValueError("bad vector type")
    matrix, y = r["matrix"], r["y"]
    if any(type(row) is not list for row in matrix) or any(type(a) is not int for a in y):
        raise ValueError("bad row or result")
    if oracle(matrix, r["scales"], r["x"]) != y:
        raise ValueError("wrong product")
    for key in ("masks", "signs"):
        if type(r[key]) is not str or bytes.fromhex(r[key]).hex() != r[key]:
            raise ValueError("expected lowercase hex")
    masks, signs = bytes.fromhex(r["masks"]), bytes.fromhex(r["signs"])
    stride = ((len(r["x"]) + 63) // 64) * 8
    if len(masks) != stride*len(matrix):
        raise ValueError("wrong mask length")
    cursor = 0
    for i, row in enumerate(matrix):
        bits = 0
        for j, expected in enumerate(row):
            if j % 64 == 0:
                start = i*stride + j//8
                bits = int.from_bytes(masks[start:start+8], "little")
            value = 0
            if bits & 1:
                if cursor >= 8*len(signs):
                    raise ValueError("missing sign")
                value = 1 - 2*((signs[cursor//8] >> (cursor % 8)) & 1)
                cursor += 1
            if value != expected:
                raise ValueError("decode mismatch")
            bits >>= 1
        if bits:
            raise ValueError("mask padding")
    if len(signs) != (cursor + 7)//8 or (cursor % 8 and signs[-1] >> (cursor % 8)):
        raise ValueError("sign padding")
