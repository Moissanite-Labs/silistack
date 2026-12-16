"""Generate exact, unfused Newton–Schulz floating-point traces."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path


def encode(value, exponent_bits, fraction_bits):
    """Return a normal binary word and its rational value, rounding ties to even."""
    magnitude = abs(value)
    if not magnitude:
        raise ValueError("zero outside trace domain")
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Q(2) ** exponent:
        exponent -= 1
    scale = Q(2) ** (exponent - fraction_bits)
    ratio = magnitude / scale
    significand, remainder = divmod(ratio.numerator, ratio.denominator)
    if 2 * remainder > ratio.denominator or (
        2 * remainder == ratio.denominator and significand % 2
    ):
        significand += 1
    if significand == 2 << fraction_bits:
        exponent += 1
        significand >>= 1
        scale *= 2
    biased = exponent + (1 << (exponent_bits - 1)) - 1
    if not 0 < biased < (1 << exponent_bits) - 1:
        raise ValueError("trace requires a normal exponent")
    prefix = ((value < 0) << exponent_bits) | biased
    bits = (prefix << fraction_bits) + significand - (1 << fraction_bits)
    width = (1 + exponent_bits + fraction_bits) // 4
    return f"0x{bits:0{width}x}", significand * scale * (-1 if value < 0 else 1)


def record(t, polynomial, coefficients, name, layout):
    words = {}

    def store(key, value):
        words[key], rounded = encode(value, *layout)
        return rounded

    x = store("t", t)
    rounded_coeffs = [store(k, v) for k, v in zip("abc", coefficients)]
    square = store("t2", x * x)
    cube = store("t3", square * x)
    left = store("at", rounded_coeffs[0] * x)
    right = store("bt3", rounded_coeffs[1] * cube)
    if len(coefficients) == 3:
        fifth = store("t5", cube * square)
        last = store("ct5", rounded_coeffs[2] * fifth)
        partial = store("partial", left + right)
        store("out", partial + last)
    else:
        store("out", left + right)

    def evaluate(vector):
        return sum(c * t ** (2 * i + 1) for i, c in enumerate(vector))

    exact = evaluate(coefficients)
    store("reference", exact)
    store("coeff_only", evaluate(rounded_coeffs))
    return {
        "format": name,
        "polynomial": polynomial,
        "input": str(t),
        "exact": str(exact),
        "words": words,
        "steps": int(words["out"], 16) - int(words["reference"], 16),
    }


def main():
    formats = {"bfloat16": (8, 7), "binary16": (5, 10), "binary32": (8, 23)}
    polynomials = {
        "cubic": (Q(3, 2), Q(-1, 2)),
        "pade5": (Q(15, 8), Q(-10, 8), Q(3, 8)),
        "muon": (Q(34445, 10000), Q(-47750, 10000), Q(20315, 10000)),
    }
    target = Path(__file__).with_name("data") / "rounding.jsonl"
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    with target.open("w", encoding="ascii", newline="\n") as output:
        for i in (*range(240, 257), *range(258, 273, 2)):
            for label, coeff in polynomials.items():
                for name, layout in formats.items():
                    row = record(Q(i, 256), label, coeff, name, layout)
                    print(json.dumps(row, separators=(",", ":"), sort_keys=True), file=output)


if __name__ == "__main__":
    main()
