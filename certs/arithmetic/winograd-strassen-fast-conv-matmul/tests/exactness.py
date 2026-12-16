"""Additional checks on the proof language, rounding grid and integer bounds."""

import ast
from fractions import Fraction
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proofs"))
from rounding import binary16, binary32
from winograd import factors


def check_language():
    for path in (ROOT / "proofs").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # The I/O modules also use the path joining operator.
        arithmetic = path.stem in {"rounding", "strassen", "winograd"}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assert)
                    or (isinstance(node, ast.Constant) and type(node.value) in (float, complex))
                    or (isinstance(node, ast.Name) and node.id in {"float", "complex"})
                    or (arithmetic and isinstance(node, (ast.BinOp, ast.AugAssign))
                        and isinstance(node.op, ast.Div))):
                raise ValueError(f"unexpected arithmetic or removable check in {path.name}:{node.lineno}")


def decode(word, bits, bias):
    """Decode a finite positive-format bit pattern by unpacking its fields."""
    exponent, significand = divmod(word, 1 << bits)
    if exponent:
        significand += 1 << bits
    return significand * Fraction(2) ** (max(1, exponent) - bias - bits)


def grid(q, bits, bias, words):
    for lower in words:
        left = decode(lower, bits, bias)
        right = decode(lower + 1, bits, bias)
        half = (left + right) * Fraction(1, 2)
        even = right if lower % 2 else left
        if q(left) != left or q(half) != even or q(-half) != -even:
            raise ValueError(f"rounding mismatch after {lower:#x}")


def row_norm(m):
    return max(sum(abs(x) for x in row) for row in m)


def bounds():
    at, g, bt = factors(2)
    norms = row_norm(at), 2 * row_norm(g), row_norm(bt)
    if norms != (3, 3, 2):
        raise ValueError("incorrect scaled row norms")
    for d in (1, 2):
        data = 127 * norms[2]**d
        kernel = 127 * norms[1]**d
        if data * kernel * norms[0]**d >= 2**31:
            raise ValueError("unsafe filtering range")
    if 4 * 2 * (2 * 127)**2 >= 2**31:
        raise ValueError("unsafe block range")


if __name__ == "__main__":
    check_language()
    bounds()
    # All adjacent non-negative finite binary16 pairs, then probe each
    # finite binary32 exponent near its first and last significands.
    grid(binary16, 10, 15, range(0x7bff))
    grid(binary32, 23, 127, (e * 2**23 + k for e in range(255)
                            for k in (0, 1, 2**23 - 2, 2**23 - 1)
                            if (e, k) != (254, 2**23 - 1)))
    print("Exact arithmetic, rounding grids and signed 32-bit bounds passed")
