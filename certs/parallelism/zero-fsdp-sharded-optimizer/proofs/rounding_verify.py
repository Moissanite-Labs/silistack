"""Check binary32 words by rational neighbourhoods and replay every integer tree."""

from fractions import Fraction
import json
from pathlib import Path
import re
import sys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


def reject_number(_):
    raise ValueError("non-integer number")


def keys(obj, *names):
    require(type(obj) is dict and obj.keys() == set(names), "unexpected fields")


def array(obj, length):
    require(type(obj) is list and len(obj) == length, "wrong array length")
    return obj


def bits(word):
    require(type(word) is str and re.fullmatch("[0-9a-f]{8}", word), "word encoding")
    return int(word, 16)


def positive(magnitude):
    exponent = magnitude >> 23
    require(exponent < 255, "non-finite word")
    significand = (magnitude & 0x7fffff) + (1 << 23 if exponent else 0)
    return significand * Fraction(2) ** (max(1, exponent) - 150)


def decode(word):
    raw = bits(word)
    return (-1 if raw >> 31 else 1) * positive(raw & 0x7fffffff)


def step(a, b, word):
    """Both adjacent representable values must lose on distance or parity."""
    exact = a + b
    raw = bits(word)
    require(raw >> 31 == (exact < 0), "wrong sign, including exact cancellation")
    magnitude = raw & 0x7fffffff
    value = decode(word)
    distance = abs(exact - value)
    for neighbour in (magnitude - 1, magnitude + 1):
        if neighbour >= 0:
            gap = abs(abs(exact) - positive(neighbour))
            require((distance, magnitude % 2) < (gap, neighbour % 2), "incorrect rounding")
    return value


def check_rounding(rows):
    # Even and odd ties, carry, negative tie, subnormal transitions, cancellation
    # and the immediate neighbours of a half-way addend.
    pairs = [(0x3f800000, 0x33800000), (0x3f800001, 0x33800000),
             (0x3fffffff, 0x33800000), (0xbf800001, 0xb3800000),
             (0x007fffff, 1), (0x00800000, 0x807fffff),
             (0x3f800000, 0xbf800000), (0x3f800000, 0x33800001),
             (0x3f800000, 0x337fffff)]
    for row, expected in zip(array(rows, len(pairs)), pairs):
        a, b, result = array(row, 3)
        require((bits(a), bits(b)) == expected, "rounding operands")
        step(decode(a), decode(b), result)


def check_collectives(proof):
    keys(proof, "input_words", "ring_words", "tree_words", "xor_words")
    inputs = [decode(word) for word in array(proof["input_words"], 4)]
    small = Fraction(1, 1 << 25)
    require(inputs == [1, small, -1, small], "rank inputs")
    tree = array(proof["tree_words"], 3)
    left = step(inputs[0], inputs[1], tree[0])
    right = step(inputs[2], inputs[3], tree[1])
    root = step(left, right, tree[2])
    require(root == 0, "tree root")
    differences = array(proof["xor_words"], 4)
    for start, row in enumerate(array(proof["ring_words"], 4)):
        partial = inputs[start]
        for hop, word in enumerate(array(row, 3), start=1):
            partial = step(partial, inputs[(start + hop) % 4], word)
        require(partial == (0 if start % 2 else small), "ring root")
        require(bits(row[-1]) ^ bits(tree[-1]) == bits(differences[start]), "xor")
    # Dissemination only copies each root. This witnesses differences between
    # reduction schedules, with agreement among recipients of the same chunk.
    require(bits(differences[0]) != 0, "missing drift")
    return inputs


def check_fixed(proof, inputs):
    keys(proof, "fraction_bits", "accumulator_bits", "scaled_inputs", "l1_bound",
         "orders", "result")
    values = array(proof["scaled_inputs"], 4)
    num, den = array(proof["result"], 2)
    bound = proof["l1_bound"]
    width = proof["accumulator_bits"]
    precision = proof["fraction_bits"]
    orders = proof["orders"]
    require(all(type(x) is int for x in [*values, num, den, bound, width, precision, orders]),
            "non-integer fixed-point field")
    require((precision, width) == (25, 32), "fixed-point format")
    scale = 1 << precision
    require([x * scale for x in inputs] == values, "input quantisation")
    require(sum(abs(x) for x in values) == bound < 1 << (width - 1), "range bound")

    # Every internal node sums a subset of leaves, bounded by the full L1 norm.
    # For each subset, enumerate all ordered non-empty splits at the root.
    sums, counts = {}, {}
    for mask in range(1, 1 << len(values)):
        total = sum(x for i, x in enumerate(values) if mask & (1 << i))
        require(abs(total) <= bound, "overflow")
        count = 0
        left = (mask - 1) & mask
        while left:
            right = mask ^ left
            require(sums[left] + sums[right] == total, "non-associative sum")
            count += counts[left] * counts[right]
            left = (left - 1) & mask
        sums[mask] = total
        counts[mask] = count if mask.bit_count() > 1 else 1
    exact = Fraction(sums[15], scale)
    require(counts[15] == orders == 120, "missing reduction order")
    require((num, den) == (exact.numerator, exact.denominator) and exact == sum(inputs),
            "fixed-point result")


def verify(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique,
                      parse_float=reject_number, parse_constant=reject_number)
    keys(data, "counterexamples", "theorems", "rounding_checks")
    keys(data["counterexamples"], "binary32_order")
    keys(data["theorems"], "fixed_point_associativity")
    check_rounding(data["rounding_checks"])
    inputs = check_collectives(data["counterexamples"]["binary32_order"])
    check_fixed(data["theorems"]["fixed_point_associativity"], inputs)


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]))
    except (ValueError, OSError, IndexError) as error:
        sys.exit(f"rejected: {error}")
    print("rounding: 1 theorem, 1 counterexample, 120 fixed-point reductions")
