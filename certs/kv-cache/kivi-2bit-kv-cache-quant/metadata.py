"""Generate exact examples of rounding the scale and minimum before use."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def store(x, fraction_bits, bias):
    """Round a non-negative rational to nearest, with even low bit on a tie."""
    if x < 0 or x >= F(2) ** (bias + 1):
        raise ValueError("outside the non-negative finite input range")
    # The smallest normal binade and the subnormals share one spacing.
    exponent = 1 - bias
    while x >= F(2) ** (exponent + 1):
        exponent += 1
    spacing = F(2) ** (exponent - fraction_bits)
    significand = round(x / spacing)
    # Adding the leading bit supplies one exponent unit for a normal.
    # An extra carry at the end of a binade also propagates naturally.
    word = ((exponent + bias - 1) << fraction_bits) + significand
    if word >> fraction_bits > 2 * bias:
        raise ValueError("rounding overflow")
    width = 1 + (2 * bias + 1).bit_length() + fraction_bits
    return format(word, f"0{width}b"), significand * spacing


def quantise(x, z, s):
    return min(3, max(0, (x - z + s / 2) // s))


def example(z, s, fraction_bits, bias, probe=None):
    zb, zr = store(z, fraction_bits, bias)
    sb, sr = store(s, fraction_bits, bias)
    maximum = z + 3 * s
    row = {
        "z": str(z), "s": str(s), "maximum": str(maximum),
        "z_bits": zb, "s_bits": sb,
        "z_stored": str(zr), "s_stored": str(sr),
        "endpoint_error": str(zr + 3 * sr - maximum),
    }
    if probe is not None:
        row.update(
            probe=str(probe),
            exact_boundary=str(z + 3 * s / 2),
            stored_boundary=str(zr + 3 * sr / 2),
            exact_code=quantise(probe, z, s),
            stored_code=quantise(probe, zr, sr),
        )
    return row


def generate():
    records = {}
    for name, bits, bias in (("binary16", 10, 15), ("binary32", 23, 127)):
        records[name] = {
            "overshoot": example(F(1, 3), F(5, 9), bits, bias,
                                 F(7, 6) + F(1, 1 << 25)),
            "collapse": example(F(0), F(2) ** (-bias - bits), bits, bias),
        }
    return (json.dumps(records, sort_keys=True, indent=2) + "\n").encode("ascii")


if __name__ == "__main__":
    content = generate()
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_bytes(content)
    elif len(sys.argv) == 1:
        reference = Path(__file__).parent / "data" / "metadata.json"
        if reference.read_bytes() != content:
            sys.exit("metadata regeneration differs from the certificate")
    else:
        sys.exit("usage: metadata.py [output]")
    print("Generated four exact metadata counterexamples")
