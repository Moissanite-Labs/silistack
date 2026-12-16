"""Replay the native trace with a rational binary32 oracle."""

from functools import lru_cache
from pathlib import Path
from runpy import run_path
from struct import Struct
import subprocess
import sys


formats = run_path(str(Path(__file__).with_name("formats.py")))
value = lru_cache(maxsize=4096)(formats["value"])
binary32, fp8 = formats["binary32"], formats["fp8"]
LUT = tuple(map(binary32, formats["LEVELS"]))
SIGN = 1 << 31
GROUP = 256
BLOCKS = 2 * GROUP
# Packed weights, scale byte, group factor, vector, then the native
# indices, reconstructed scale, dequantised weights and dot product.
RECORD = Struct("<32sBI64I64sI64II")


def multiply(a, b):
    # Multiplication XORs signs even when the exact product vanishes.
    return binary32(value(a) * value(b)) | ((a ^ b) & SIGN)


def add(a, b):
    # Exact cancellation rounds to +0 except for (-0) + (-0).
    return SIGN if a == b == SIGN else binary32(value(a) + value(b))


def dot(weights, vector):
    terms = list(map(multiply, weights, vector))
    while len(terms) > 1:
        half = len(terms) // 2
        terms = list(map(add, terms[:half], terms[half:]))
    return terms[0]


def check(trace):
    if len(trace) != BLOCKS * RECORD.size:
        raise ValueError("incomplete native trace or trailing bytes")
    groups = {}
    packed_bytes, codes = set(), set()
    negative_zeros = 0
    for block, (packed, code, factor, *rest) in enumerate(RECORD.iter_unpack(trace)):
        vector, indices, scale = rest[:64], rest[64], rest[65]
        weights, result = rest[66:-1], rest[-1]
        if value(factor) <= 0 or groups.setdefault(block // GROUP, factor) != factor:
            raise ValueError(f"invalid group scale at block {block}")
        packed_bytes.update(packed)
        codes.add(code)

        expected = bytes(i for byte in packed for i in (byte % 16, byte // 16))
        if indices != expected:
            raise ValueError(f"unpacking mismatch at block {block}")
        if scale != binary32(fp8(code) * value(factor)):
            raise ValueError(f"scale mismatch at block {block}")
        table = [multiply(word, scale) for word in LUT]
        for lane, index in enumerate(expected):
            if weights[lane] != table[index]:
                raise ValueError(f"dequantisation mismatch at block {block} lane {lane}")
        negative_zeros += weights.count(SIGN)
        if result != dot(weights, vector):
            raise ValueError(f"dot product mismatch at block {block}")

    if (len(set(groups.values())) != 2 or len(packed_bytes) != 256
            or codes != set(range(127)) or not negative_zeros):
        raise ValueError("insufficient native trace coverage")
    print(f"Rational replay on {BLOCKS} blocks, {64 * BLOCKS} lanes, "
          f"{negative_zeros} negative zeros, 0 differing bits")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected the path to the native executable")
    check(subprocess.check_output([sys.argv[1], "--dump"]))
