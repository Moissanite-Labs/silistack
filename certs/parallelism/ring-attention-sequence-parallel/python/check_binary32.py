"""Verify a three-block witness with exact round-to-nearest, ties-to-even."""

import json
import struct
from fractions import Fraction
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "binary32.jsonl"


class Mismatch(ValueError):
    """A certificate field disagrees with its recomputed value."""


def check(ok, field):
    if not ok:
        raise Mismatch(field)


def binary32(x):
    """Return the exact rounded value and encoding for positive normal inputs."""
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** e:
        e -= 1
    check(-126 <= e <= 127, "normal input")
    unit = Fraction(2) ** (e - 23)
    scaled = x / unit
    n, r = divmod(scaled.numerator, scaled.denominator)
    if 2 * r > scaled.denominator or (2 * r == scaled.denominator and n % 2):
        n += 1
    # Addition carries into the next exponent if the significand rounds to 2^24.
    bits = ((e + 127) << 23) + n - (1 << 23)
    check(bits < 0x7f800000, "finite output")
    check(bits.to_bytes(4, "big") == struct.pack(">f", float(x)), "host conversion")
    return n * unit, bits


def rounded(x):
    return binary32(x)[0]


def fold(weights, values, start, cast):
    mass, out = Fraction(weights[start]), Fraction(values[start])
    for t in range(1, len(weights)):
        j = (start - t) % len(weights)
        total = cast(mass + weights[j])
        left = cast(cast(mass / total) * out)
        right = cast(cast(weights[j] / total) * values[j])
        mass, out = total, cast(left + right)
    return mass, out


def verify(row):
    check(set(row) == {"weights", "values", "exact", "bits", "ulp_span", "relative_span"},
          "fields")
    w, v = row["weights"], row["values"]
    check(w == [1, 1, 4] and all(type(x) is int for x in w), "weights")
    check(v == [1, 4, 7] and all(type(x) is int for x in v), "values")
    exact = Fraction(sum(a * b for a, b in zip(w, v)), sum(w))
    check(str(exact) == row["exact"], "exact")
    outputs, codes = [], []
    for p in range(len(w)):
        check(fold(w, v, p, Fraction) == (sum(w), exact), "rational rotation")
        mass, out = fold(w, v, p, rounded)
        check(mass == sum(w), "binary32 mass")
        outputs.append(out)
        codes.append(binary32(out)[1])
    check([f"0x{x:08x}" for x in codes] == row["bits"], "bits")
    check(len(set(codes)) == 3, "distinct outputs")
    span = max(codes) - min(codes)
    gap = max(outputs) - min(outputs)
    check(span == 2 and gap == Fraction(span, 2**21), "spacing")
    check(type(row["ulp_span"]) is int and span == row["ulp_span"], "ulp_span")
    check(str(gap / exact) == row["relative_span"], "relative_span")


def main():
    # Halfway cases with an even lower neighbor, an odd one and an exponent carry.
    half = Fraction(1, 2**24)
    check(rounded(1 + half) == 1, "tie down")
    check(rounded(1 + 3 * half) == 1 + 4 * half, "tie up")
    check(rounded(2 - half) == 2, "tie carry")
    line, = DATA.read_text(encoding="utf-8").splitlines()
    row = json.loads(line)
    verify(row)
    faults = {
        "weights": [1, 1, 3],
        "values": [1, 7, 4],
        "exact": "5",
        "bits": list(reversed(row["bits"])),
        "ulp_span": 1,
        "relative_span": "0",
    }
    for field, bad in faults.items():
        try:
            verify({**row, field: bad})
        except Mismatch as exc:
            if str(exc) != field:
                raise
        else:
            raise RuntimeError(f"accepted corrupted {field}")
    print(f"binary32 PASS rotations=3 distinct=3 ulp_span={row['ulp_span']} "
          f"relative_span={row['relative_span']} mutations={len(faults)}")


if __name__ == "__main__":
    main()
