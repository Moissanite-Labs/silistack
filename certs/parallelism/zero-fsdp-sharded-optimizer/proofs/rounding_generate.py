"""Build a four-rank witness in integer multiples of the binary32 unit 2^-149."""

from fractions import Fraction
from itertools import accumulate
import json
from math import factorial


def units(word):
    bits = int(word, 16)
    exponent, fraction = divmod(bits & 0x7fffffff, 1 << 23)
    if exponent == 255:
        raise ValueError("non-finite input")
    magnitude = ((1 << 23) + fraction) << (exponent - 1) if exponent else fraction
    return -magnitude if bits >> 31 else magnitude


def round_word(value):
    """Round once to nearest, breaking a tie towards an even significand."""
    shift = max(0, abs(value).bit_length() - 24)
    step = 1 << shift
    high, low = divmod(abs(value), step)
    if 2 * low > step or (2 * low == step and high % 2):
        high += 1
    # Addition lets the hidden bit or a rounding carry advance the exponent.
    magnitude = (shift << 23) + high
    if magnitude >= 0x7f800000:
        raise ValueError("binary32 overflow")
    return f"{magnitude | ((value < 0) << 31):08x}"


def add(left, right):
    return round_word(units(left) + units(right))


def build():
    gradients = [1 << 25, 1, -(1 << 25), 1]
    words = [round_word(g << (149 - 25)) for g in gradients]
    # The first contributor rotates with the chunk in a ring reduce-scatter.
    ring = [list(accumulate(words[i:] + words[:i], add))[1:] for i in range(4)]
    tree = [add(*words[:2]), add(*words[2:])]
    tree.append(add(*tree))
    exact = Fraction(sum(gradients), 1 << 25)
    checks = [
        ("3f800000", "33800000"), ("3f800001", "33800000"),
        ("3fffffff", "33800000"), ("bf800001", "b3800000"),
        ("007fffff", "00000001"), ("00800000", "807fffff"),
        ("3f800000", "bf800000"), ("3f800000", "33800001"),
        ("3f800000", "337fffff"),
    ]
    return {
        "counterexamples": {"binary32_order": {
            "input_words": words,
            "ring_words": ring,
            "tree_words": tree,
            "xor_words": [f"{int(row[-1], 16) ^ int(tree[-1], 16):08x}" for row in ring],
        }},
        "theorems": {"fixed_point_associativity": {
            "fraction_bits": 25,
            "accumulator_bits": 32,
            "scaled_inputs": gradients,
            "l1_bound": sum(map(abs, gradients)),
            "orders": factorial(4) * 5,  # Five full binary parenthesisations.
            "result": [exact.numerator, exact.denominator],
        }},
        "rounding_checks": [[a, b, add(a, b)] for a, b in checks],
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, indent=2))
