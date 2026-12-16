"""Generate binary32 drift witnesses with m = c and an explicit projector."""

import argparse
import json
import struct
from math import isqrt
from pathlib import Path


# Each column is tested with a radial gradient and a mixed gradient.
CASES = (
    ((3, 4), (4, 3)),
    ((2, -10, 25), (2, -1, 3)),
    ((1, -2, 4, -10), (2, -1, 3, 5)),
    ((1, -2, 4, -12, 14), (2, -1, 3, 5, -3)),
    ((1, -1, 1, -2, 3, -3), (2, -1, 3, 5, -3, 1)),
    ((1, -1, 1, -5, 7, -10, 28), (2, -1, 3, 5, -3, 1, 7)),
)
WORD = struct.Struct(">f")


def f32(x):
    return WORD.unpack(WORD.pack(x))[0]


def bits(x):
    return WORD.pack(x).hex()


def dot(a, b):
    """Accumulate left to right with separate multiply and add rounding."""
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total = f32(total + f32(x * y))
    return total


def witness(v, g):
    square = sum(x * x for x in v)
    c = isqrt(square)
    if c == 0 or c * c != square:
        raise ValueError("expected a positive integral norm")
    u = [f32(x / c) for x in v]
    projector = [
        [f32(int(i == j) - f32(a * b)) for j, b in enumerate(u)]
        for i, a in enumerate(u)
    ]
    y = [dot(row, g) for row in projector]
    dm = dot(u, g)
    leak = dot(y, v)
    energy = f32(f32(dot(g, g) - f32(dm * dm)) - dot(y, y))
    if leak == 0 or energy == 0:
        raise ValueError("expected nonzero binary32 residuals")
    return {
        "v": v, "g": g, "c": c,
        "u": [bits(x) for x in u], "y": [bits(x) for x in y],
        "dm": bits(dm), "leak": bits(leak), "energy": bits(energy),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    rows = [witness(v, g) for v, mixed in CASES for g in (v, mixed)]
    with (directory / "drift.jsonl").open("w", encoding="ascii", newline="\n") as out:
        for row in rows:
            print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main()
