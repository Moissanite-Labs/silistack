"""Compare the complete native output stream with unbounded Python arithmetic."""

import argparse
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cases import TREES, WIDTHS, cases
from reference import selected

ISA_NAMES = ("scalar", "avx2", "avx512f")


def native_rows():
    for case in cases():
        if case.base == 2:
            keys = set(selected(len(case.scores), case.mask))
            yield [(s, int(j in keys), v)
                   for j, (s, v) in enumerate(zip(case.scores, case.values, strict=True))]

    # Force each rescaling distance across tile boundaries in both directions.
    # Masked extremes must be ignored even when they exceed the active span.
    for gap in range(25):
        d = 8 + gap % 9
        yield [
            ((10**9 if j % 2 else -10**9) if j in (1, 34) else (gap if 17 <= j < 36 else 0),
             int(j not in (1, 34)),
             tuple((-1)**(j + k) * (2**20 - 31 * j - k) for k in range(d)))
            for j in range(53)
        ]

    for d in (2, 3, 5, 7, 31, 127, 256):
        yield [(10**9 - j % 25, int(j % 7 != 1),
                tuple((k * 37 + j * 23) % 103 - 51 for k in range(d))) for j in range(67)]
    yield [(-10**9, 1, (2**20, -2**20))] * 4096
    yield [(j % 25 - 10**9, j % 2, (j - 1000,)) for j in range(4095)]
    yield [(10**9, 0, (1,)), (-10**9, 0, (-1,))]
    yield [(0, 1, (-1,))]


def oracle(row):
    keys = [(s, v) for s, active, v in row if active]
    d = len(row[0][2])
    if not keys:
        return (-1000000001, 0, *(0 for _ in range(d)))
    m = max(s for s, _ in keys)
    weights = [Q(2) ** (s - m) for s, _ in keys]
    moments = [sum(w * v[k] for w, (_, v) in zip(weights, keys, strict=True))
               for k in range(d)]
    fixed = [x * 2**24 for x in (sum(weights), *moments)]
    if any(x.denominator != 1 for x in fixed):
        raise ValueError("inexact input row")
    return (m, *(x.numerator for x in fixed))


def encode(row):
    fields = [len(row), len(row[0][2])]
    for s, active, v in row:
        fields.extend((s, active, *v))
    return (" ".join(map(str, fields)) + "\n").encode()


def check_stream(binary, isas):
    rows = list(native_rows())
    raw = subprocess.check_output([binary, "--verify"], input=b"".join(map(encode, rows)))
    lines = iter(raw.splitlines(keepends=True))
    checks = 0
    for index, row in enumerate(rows):
        result = " ".join(map(str, oracle(row)))
        for isa in isas:
            for width in (*WIDTHS, 0):
                for tree in TREES:
                    label = f"{index} {isa} {width} {tree}"
                    if next(lines, None) != f"{label} {result}\n".encode():
                        raise RuntimeError(f"native mismatch at {label}")
                    checks += 1
    if next(lines, None) is not None:
        raise RuntimeError("unexpected trailing results")
    print(f"native rows={len(rows)} paths={','.join(isas)} checks={checks} differing_bits=0")


def check_rejections(binary):
    bad_rows = (
        b"", b"\n", b"0 1 0 1 0\n", b"4097 1 0 1 0\n", b"1 0 0 1 0\n",
        b"1 257 0 1 0\n", b"1 1 0 2 0\n", b"1 1 0 -1 0\n", b"1 1 0 0 1048577\n",
        b"1 1 0 1 -1048577\n", b"1 1 -1000000001 0 0\n", b"1 1 1000000001 1 0\n",
        b"2 1 -25 1 1 0 1 1\n", b"1 1 +1 1 1\n", b"1 1 -0 1 1\n", b"1 1 0 1 01\n",
        b"1 1 0 1 0", b"1 1 0 1 0\r\n", b"1 1 0 1 0\x00\n", b"1 1 0 1 0 1\n",
        b"1 1 0 1 0\n?", b"1 1 0 1 " + b"9" * 200 + b"\n", b"1 1  0 1 1\n",
        b"1 1 0 1 \xff\n",
    )
    for i, raw in enumerate(bad_rows):
        result = subprocess.run([binary, "--verify"], input=raw, capture_output=True)
        if result.returncode != 1 or not result.stderr.endswith(b"and valid input\n"):
            raise RuntimeError(f"expected controlled rejection {i}, got {result!r}")
    print(f"native malformed={len(bad_rows)} rejected={len(bad_rows)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "verify")
    args = parser.parse_args()
    if not args.binary.exists() and args.binary == ROOT / "build" / "verify":
        subprocess.run(["make", "-s", "build/verify"], cwd=ROOT, check=True)
    isas = subprocess.check_output([args.binary, "--isas"], text=True).split()
    if "scalar" not in isas or isas != [name for name in ISA_NAMES if name in isas]:
        raise RuntimeError(f"unexpected ISA list {isas}")
    subprocess.run([args.binary, "--selftest"], check=True)
    check_stream(args.binary, isas)
    check_rejections(args.binary)


if __name__ == "__main__":
    main()
