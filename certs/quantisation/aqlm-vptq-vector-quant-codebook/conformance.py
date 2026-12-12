"""Check a native fixture against rational decoding and exhaustive search."""

from fractions import Fraction as Q
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from additive import distance, dot, reconstruct


def raw(value):
    scaled = value * 65536
    if scaled.denominator != 1:
        raise ValueError("inexact conversion to native units")
    return scaled.numerator


def fixture():
    x = tuple(Q(17*j - 49, 256) for j in range(8))
    books = [
        [tuple(Q((k*k + 37*k*j + 97*m*(j+1) + 53*j) % 509 - 254, 256)
               for j in range(8)) for k in range(256)]
        for m in range(2)
    ]
    rows = []
    for g in range(19):
        indices = [(47*g + 113*m + 29) % 256 for m in range(2)]
        query = tuple(Q((71*g + 43*j + 17*g*j) % 521 - 260, 256) for j in range(8))
        row = [g, raw(dot(x, reconstruct(books, indices)))]
        for book in books:
            error, index = min((distance(query, c), i) for i, c in enumerate(book))
            row.extend((index, raw(error)))
        rows.append(" ".join(map(str, row)))
    return "".join(f"{backend} {row}\n"
                   for backend in ("scalar", "avx2", "avx512f") for row in rows)


def main():
    expected = fixture()
    actual = subprocess.check_output([ROOT / "native/build/verify", "--fixture"], text=True)
    if actual != expected:
        for i, (a, b) in enumerate(zip(actual.splitlines(), expected.splitlines()), 1):
            if a != b:
                raise ValueError(f"fixture row {i}: received {a!r}, expected {b!r}")
        raise ValueError("native fixture has incorrect length or line endings")
    print("Rational/native agreement: 57 GEMV results and 114 nearest indices and minima")


if __name__ == "__main__":
    main()
