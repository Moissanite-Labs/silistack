"""Require precise failures for invalid records and wrong oracle words."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def altered(data):
    first, rest = data.split(b"\n", 1)
    fields = first.split()
    for index, replacement in [(0, b"0"), (0, b"01"), (0, b"+1"), (0, b"1\x00"),
                               (0, b"9" * 700), (0, str(2**36).encode()), (1, b"65537"),
                               (2, b"257"), (8, b"-0"), (8, str(-2**60 - 1).encode()),
                               (12, str(2**63).encode())]:
        variant = fields.copy()
        variant[index] = replacement
        yield b" ".join(variant) + b"\n" + rest, b"Invalid or missing row 1"
    yield data[:-1], b"Invalid or missing row 8195"
    yield data + first + b"\n", b"Extra data or input error"
    fields[12] = b"17"
    yield b" ".join(fields) + b"\n" + rest, b"scalar mismatch at row 1 output 1"
    prefix, final = data.rstrip(b"\n").rsplit(b" ", 1)
    yield prefix + b" " + str(int(final) ^ 1).encode() + b"\n", b"scalar mismatch at row 8195 output 15"


def main(engine, fixture):
    count = 0
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "invalid.txt"
        for blob, diagnostic in altered(Path(fixture).read_bytes()):
            target.write_bytes(blob)
            run = subprocess.run([engine, target], capture_output=True)
            if run.returncode != 1 or run.stderr != diagnostic + b"\n":
                raise RuntimeError(f"expected {diagnostic!r}, got {run.returncode} {run.stderr!r}")
            count += 1
    print(f"Native input mutations killed: {count}/{count}")


if __name__ == "__main__":
    main(*sys.argv[1:])
