"""Check the stored bit patterns and the exact inequalities independently."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def reject_number(_text):
    raise ValueError("expected integers or strings")


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate field")
        result[key] = value
    return result


def decode(word, bits, bias):
    """Decode a finite non-negative word, including zero and subnormals."""
    exponent, fraction = divmod(word, 1 << bits)
    require(0 <= exponent <= 2 * bias, "negative or non-finite encoding")
    mantissa = fraction if exponent == 0 else (1 << bits) + fraction
    return F(mantissa, 1 << bits) * F(2) ** (max(1, exponent) - bias)


def check_rounding(text, target, width, bits, bias):
    require(type(text) is str and len(text) == width and set(text) <= {"0", "1"},
            "malformed bit string")
    word = int(text, 2)
    value = decode(word, bits, bias)
    distance = abs(target - value)
    # Positive finite bit patterns are ordered by value. All targets are
    # small enough that the successor of the correct word is finite.
    for adjacent in (word - 1, word + 1):
        if adjacent >= 0:
            other = abs(target - decode(adjacent, bits, bias))
            require(distance < other or (distance == other and word % 2 == 0),
                    "wrong nearest-even encoding")
    return value


def nearest_code(x, z, s):
    return min(range(4), key=lambda k: (abs(x - (z + k * s)), -k))


def verify_row(row, fmt, collapse):
    require(type(row) is dict, "expected a record")
    width, bits, bias, subnormal_power = fmt
    if collapse:
        z, maximum = F(0), F(3, 1 << (subnormal_power + 1))
    else:
        z, maximum = F(1, 3), F(2)
    s = (maximum - z) / 3
    zr = check_rounding(row.get("z_bits"), z, width, bits, bias)
    sr = check_rounding(row.get("s_bits"), s, width, bits, bias)
    error = zr + 3 * sr - maximum
    expected = {
        "z": str(z), "s": str(s), "maximum": str(maximum),
        "z_stored": str(zr), "s_stored": str(sr), "endpoint_error": str(error),
    }
    if collapse:
        require(2 * s == decode(1, bits, bias), "not a subnormal tie")
        require(zr == sr == 0 and error == -maximum, "grid has not collapsed")
    else:
        probe = F(7, 6) + F(1, 33554432)
        before = (z + s + z + 2 * s) / 2
        after = (zr + sr + zr + 2 * sr) / 2
        exact_code = nearest_code(probe, z, s)
        stored_code = nearest_code(probe, zr, sr)
        require(zr != z and sr > s and error > 0, "missing drift or overshoot")
        require(before < probe < after and (exact_code, stored_code) == (2, 1),
                "missing strict bin change")
        expected.update(probe=str(probe), exact_boundary=str(before),
                        stored_boundary=str(after), exact_code=exact_code,
                        stored_code=stored_code)
    require(set(row) == set(expected) | {"z_bits", "s_bits"}, "unexpected fields")
    for key, value in expected.items():
        require(type(row[key]) is type(value) and row[key] == value, "wrong " + key)


def verify(path):
    records = json.loads(path.read_text(encoding="ascii"), object_pairs_hook=unique,
                         parse_constant=reject_number, parse_float=reject_number)
    formats = {"binary16": (16, 10, 15, 24), "binary32": (32, 23, 127, 149)}
    require(type(records) is dict and set(records) == set(formats), "wrong formats")
    for name, fmt in formats.items():
        pair = records[name]
        require(type(pair) is dict and set(pair) == {"overshoot", "collapse"},
                "wrong witness set")
        for kind, row in pair.items():
            verify_row(row, fmt, kind == "collapse")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: verify_metadata.py [input]")
    reference = Path(__file__).parent / "data" / "metadata.json"
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else reference
    try:
        verify(path)
    except (OSError, ValueError, RecursionError) as exc:
        sys.exit(f"metadata verification failed: {exc}")
    print("Verified four metadata counterexamples (two overshoots, two collapses)")
