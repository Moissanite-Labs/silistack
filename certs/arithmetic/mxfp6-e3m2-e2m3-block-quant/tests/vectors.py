"""Write little-endian test records for the C harness. No native arithmetic here."""

import argparse
from fractions import Fraction
from pathlib import Path
from random import Random
from runpy import run_path
from struct import pack

oracle = run_path(str(Path(__file__).resolve().parents[1] / "generate.py"))
decode, quantise = oracle["decode"], oracle["quantise"]
quantise_block, power = oracle["quantise_block"], oracle["power"]
INT_MIN, INT_MAX = -(1 << 31), (1 << 31) - 1
CASES = 4096


def packed(scale, codes):
    # Treat the entire field as one 192-bit integer, lane zero first.
    word = sum(c << (6 * i) for i, c in enumerate(codes))
    return bytes([scale]) + word.to_bytes(24, "little")


def inputs(fmt, rng):
    yield [0] * 32, 0
    yield [128] + [1] * 31, -3
    yield [39, 39, 39, 41, 39, 37, 37, 37] * 4, -5
    yield [4353, 4352, -4353, -4352] * 8, -12
    yield [31, -31] * 16, 0
    yield [63, -63] * 16, -3
    for k in (INT_MIN, -158, -127, -30, 0, 127, INT_MAX):
        yield [INT_MIN, INT_MAX, -1, 0, 1, 3, -7, 31] * 4, k

    # Every adjacent midpoint, one step either side and both signs. The
    # second batch exercises low bits lost by a premature fixed-point shift.
    anchor = 16 if fmt == "E3M2" else 4
    for shift in (12, 26):
        for h in oracle["midpoints"](fmt):
            centre = int(h * (1 << shift))
            near = [sign * (centre + d) for sign in (-1, 1) for d in (-1, 0, 1)]
            yield [anchor << shift, 0] + near * 5, -shift

    for k in range(-127, 128):
        yield [anchor] + [rng.randint(-anchor, anchor) for _ in range(31)], k
    while True:
        # Alternate between the fixed-point range and varying integer widths.
        limit = rng.choice([anchor << 13, (1 << rng.randint(1, 31)) - 1])
        xs = [rng.randint(-limit, limit) for _ in range(32)]
        yield xs, rng.randint(-175, 150)


def write_format(out, fmt, rng):
    unit_bits = 4 if fmt == "E3M2" else 3
    values = [decode(fmt, code) for code in range(64)]
    lut = [int(v * (1 << unit_bits)) for v in values]
    if any(v != Fraction(u, 1 << unit_bits) for u, v in zip(lut, values)):
        raise ValueError("inexact lattice conversion")
    out.write(pack("<64i", *lut))
    cases = inputs(fmt, rng)
    for _ in range(CASES):
        xs, k = next(cases)
        fixed = bytes(quantise(fmt, Fraction(x, 4096)) for x in xs)
        # For |k| > 256 even the largest int32 underflows or the smallest
        # non-zero magnitude saturates after clipping the scale. Retain the
        # original exponent for the C call without allocating a huge integer.
        multiplier = power(max(-256, min(256, k)))
        scale, codes = quantise_block(fmt, [x * multiplier for x in xs])
        out.write(pack("<32i32si25s", *xs, fixed, k, packed(scale, codes)))

    for i in range(64 * 64 + CASES):
        if i < 64 * 64:
            a, b = [i // 64] * 32, [i % 64] * 32
        else:
            a, b = ([rng.randrange(64) for _ in range(32)] for _ in range(2))
        sa, sb = i % 255, (i // 2) % 255
        if i == 1:
            sa = sb = 254
        # Accumulate in the integer lattice. Also reconstruct the fully
        # scaled rational to check the exponent independently.
        coeff = sum(lut[x] * lut[y] for x, y in zip(a, b))
        exponent = sa + sb - 254 - 2 * unit_bits
        exact = sum(values[x] * values[y] for x, y in zip(a, b))
        if exact * power(sa - 127) * power(sb - 127) != coeff * power(exponent):
            raise ValueError("dot product lost precision")
        out.write(pack("<32s32s25s25sii", bytes(a), bytes(b),
                       packed(sa, a), packed(sb, b), coeff, exponent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    rng = Random(0x6E3E2)
    with options.output.open("wb") as out:
        for fmt in ("E3M2", "E2M3"):
            write_format(out, fmt, rng)


if __name__ == "__main__":
    main()
