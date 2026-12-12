"""Canonical ASCII record encoding, with bounded reads of untrusted files."""

from collections import Counter
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certs import kronecker, momentum, polar, rounding, sign

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "certificates.txt"
NATIVE = ROOT / "build" / "verify"
MODULES = (polar, rounding, kronecker, momentum, sign)


def encode(rows) -> bytes:
    out = bytearray()
    for row in rows:
        if not row or any(type(x) is not int for x in row):
            raise TypeError("record fields must be integers")
        out.extend((" ".join(map(str, row)) + "\n").encode("ascii"))
    return bytes(out)


def generate() -> bytes:
    return encode(row for module in MODULES for row in module.records())


def counts(data: bytes) -> dict[int, int]:
    return dict(sorted(Counter(int(line.split()[0]) for line in data.splitlines()).items()))


def check_file(path: Path, expected: bytes) -> None:
    with path.open("rb") as f:
        if f.read(len(expected) + 1) != expected:
            raise ValueError("certificate file does not match the exact recomputation")
