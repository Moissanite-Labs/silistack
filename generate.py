"""Construct the MXFP6 certificates using only integers and rational numbers."""

import argparse
import json
from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

# Number of trailing significand bits and exponent bias.
FORMATS = {"E3M2": (2, 3), "E2M3": (3, 1)}
SIZE = 32


def power(exponent):
    """Return an exact power of two, including for negative exponents."""
    return Fraction(2) ** exponent


def floor_log2(x):
    if x <= 0:
        raise ValueError("a positive magnitude is required")
    guess = x.numerator.bit_length() - x.denominator.bit_length()
    return guess - int(x < power(guess))


def decode(fmt, code):
    """Decode a finite element. Both signs of zero have rational value zero."""
    if not 0 <= code < 64:
        raise ValueError("element code outside six bits")
    width, bias = FORMATS[fmt]
    exponent, trailing = divmod(code & 31, 1 << width)
    if exponent:
        trailing += 1 << width
    magnitude = trailing * power(max(1, exponent) - bias - width)
    return -magnitude if code & 32 else magnitude


@lru_cache(maxsize=None)
def midpoints(fmt):
    return tuple((decode(fmt, i) + decode(fmt, i + 1)) / 2 for i in range(31))


def quantise(fmt, x):
    """Choose the nearest magnitude, saturating at code 31 and keeping the sign."""
    boundaries = midpoints(fmt)
    magnitude = abs(x)
    lower = bisect_left(boundaries, magnitude)
    if lower < 31 and boundaries[lower] == magnitude and lower % 2:
        lower += 1
    return lower | (32 if x < 0 else 0)


def scale_code(fmt, maximum):
    """Encode the floor rule with finite E8M0 limits and unit scale for zero."""
    if maximum == 0:
        return 127
    ideal = floor_log2(maximum) - floor_log2(decode(fmt, 31))
    return min(254, max(0, 127 + ideal))


def quantise_block(fmt, values):
    if len(values) != SIZE:
        raise ValueError("expected one 32-element block")
    code = scale_code(fmt, max(map(abs, values)))
    scale = power(code - 127)
    return code, [quantise(fmt, x / scale) for x in values]


def format_record(fmt):
    width, bias = FORMATS[fmt]
    values = [decode(fmt, i) for i in range(64)]
    first = 1 << width
    cells = []
    # In [a,b] the two pieces 1-a/x and b/x-1 increase and decrease
    # respectively. Hence the unique worst point in this gap is its midpoint.
    for lower in range(first, 31):
        midpoint = midpoints(fmt)[lower]
        chosen = quantise(fmt, midpoint)
        error = abs(values[chosen] - midpoint) / midpoint
        cells.append({
            "lower_code": lower,
            "midpoint": str(midpoint),
            "tie_code": chosen,
            "relative_error": str(error),
        })

    binades = []
    for start in range(first, 32, first):
        exponent = floor_log2(values[start])
        step = values[start + 1] - values[start]
        gaps = cells[start - first:start]
        peak = max(gaps, key=lambda gap: Fraction(gap["relative_error"]))
        binades.append({
            "exponent": exponent,
            "step": str(step),
            "peak_at": peak["midpoint"],
        })

    return {
        "bias": bias,
        "fraction_bits": width,
        "emax": binades[-1]["exponent"],
        "min_subnormal": str(values[1]),
        "min_normal": str(values[first]),
        "max_normal": str(values[31]),
        "values": list(map(str, values)),
        "binades": binades,
        "cells": cells,
        "ceiling": str(max(Fraction(gap["relative_error"]) for gap in cells)),
        "normalised_peak": str(Fraction(binades[0]["peak_at"]) / values[first]),
    }


def scales_record():
    finite = [power(i - 127) for i in range(255)]
    clamps = []
    for fmt in FORMATS:
        emax = floor_log2(decode(fmt, 31))
        # For M in [2^k, 2^(k+1)), dividing by 2^(k-emax) shifts both
        # endpoints exactly. The upper part of this binade can still clip.
        for code, scale in enumerate(finite):
            lower = power(code - 127 + emax)
            if lower / scale != power(emax) or 2 * lower / scale != power(emax + 1):
                raise ArithmeticError("inexact change of binade")
            if scale_code(fmt, lower) != code or scale_code(fmt, scale * decode(fmt, 31)) != code:
                raise ArithmeticError("incorrect scale selection")
        for exponent in (-128, 128):
            maximum = power(exponent + emax)
            clamps.append({
                "format": fmt,
                "maximum": str(maximum),
                "exponent": exponent,
                "scale_code": scale_code(fmt, maximum),
            })
    return {
        "finite": list(map(str, finite)),
        "nan": 255,
        "zero_block": scale_code("E3M2", 0),
        "clamps": clamps,
    }


def saturation_record(fmt, maximum):
    code = scale_code(fmt, maximum)
    scale = power(code - 127)
    rounded = scale * decode(fmt, quantise(fmt, maximum / scale))
    safe = code
    while maximum > power(safe - 127) * decode(fmt, 31):
        safe += 1
        if safe == 255:
            raise ValueError("no finite scale covers the maximum")
    return {
        "format": fmt,
        "maximum": str(maximum),
        "scale_code": code,
        "rounded": str(rounded),
        "safe_scale_code": safe,
    }


def witness(values):
    record = {"inputs": list(map(str, values))}
    for fmt in FORMATS:
        code, codes = quantise_block(fmt, values)
        scale = power(code - 127)
        errors = [x - scale * decode(fmt, q) for x, q in zip(values, codes)]
        record[fmt] = {
            "scale_code": code,
            "codes": codes,
            "mse": str(sum(e * e for e in errors) / SIZE),
        }
    return record


def flat_record():
    # The orthogonal Sylvester transform H_16 / 4 has rational entries.
    # Apply it separately to two identical halves of the block.
    source = [Fraction(x, 16) for x in (77, 0, 0, 1, 2, -1, -1, 0)] + [0] * 8
    half = [
        sum((-1) ** (i & j).bit_count() * x for j, x in enumerate(source)) / 4
        for i in range(16)
    ]
    record = witness(half * 2)
    record["hadamard_source"] = list(map(str, source))
    return record


def double_rounding_record():
    fmt = "E2M3"
    x = Fraction(17, 16) + power(-12)
    # In [1,2) binary16 has spacing 2^-10. Round the scaled integer
    # significand to nearest, resolving an exact half towards even.
    step = power(-10)
    lower, residual = divmod(x, step)
    if 2 * residual > step or (2 * residual == step and lower % 2):
        lower += 1
    binary16 = lower * step
    direct = quantise(fmt, x)
    via = quantise(fmt, binary16)
    return {
        "input": str(x),
        "binary16": str(binary16),
        "direct_code": direct,
        "via_code": via,
        "direct_error": str(abs(decode(fmt, direct) - x)),
        "via_error": str(abs(decode(fmt, via) - x)),
    }


def certificate():
    formats = {fmt: format_record(fmt) for fmt in FORMATS}
    peak_ratio = decode("E3M2", 31) / decode("E2M3", 31)
    payload = SIZE * 6 // 8
    return {
        "theorems": [
            "E3M2 codebook", "E2M3 codebook", "E3M2 binades", "E2M3 binades",
            "E3M2 sharp ceiling", "E2M3 sharp ceiling", "range and precision ratios",
            "block storage", "exact finite scales", "top binade selection",
        ],
        "counterexamples": [
            "E3M2 saturation", "E2M3 saturation", "outlier block", "flat block",
            "binary16 double rounding",
        ],
        "formats": formats,
        "ratios": {
            "ceiling": str(Fraction(formats["E3M2"]["ceiling"])
                           / Fraction(formats["E2M3"]["ceiling"])),
            "max_normal": str(peak_ratio),
            "span": str(peak_ratio * decode("E2M3", 1) / decode("E3M2", 1)),
        },
        "block": {
            "size": SIZE,
            "element_bits": 6,
            "scale_bits": 8,
            "payload_bytes": payload,
            "total_bytes": payload + 1,
            "bits_per_element": str(Fraction(8 * (payload + 1), SIZE)),
        },
        "scales": scales_record(),
        "saturation": [
            saturation_record("E3M2", 31),
            saturation_record("E2M3", Fraction(63, 8)),
        ],
        "outlier": witness([16] + [Fraction(1, 8)] * 31),
        "flat": flat_record(),
        "double_rounding": double_rounding_record(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the canonical certificate")
    options = parser.parse_args()
    result = certificate()
    if options.output is not None:
        data = json.dumps(result, indent=2, sort_keys=True) + "\n"
        options.output.write_bytes(data.encode("ascii"))
    print(f"Generated {len(result['theorems'])} theorems and "
          f"{len(result['counterexamples'])} counterexamples")


if __name__ == "__main__":
    main()
