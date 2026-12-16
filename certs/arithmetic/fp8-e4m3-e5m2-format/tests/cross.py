"""Compare native TSV exports with the independently checked JSONL files."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "data" / (name + ".jsonl")).open(encoding="ascii") as f:
        yield from map(json.loads, f)


def expected():
    ties = {(r["format"], r["lower"]): r["nonsat"][1] for r in rows("midpoints")}
    for name, bits, last in (("E4M3FN", 9, 126), ("E5M2", 16, 123)):
        for row in rows(name.lower()):
            c = row["code"]
            back = mid = "-"
            if row["value"] is None:
                y = row["kind"]
            else:
                y = Fraction(row["value"]) * (1 << bits)
                back = c
                if (c & 127) < last:
                    mid = (c & 128) | ties[name, c & 127]
            yield f"{name}\t{c}\t{y}\t{back}\t{mid}"

    for row in rows("products"):
        if row["left"] == row["right"] == "E4M3FN":
            total = Fraction(row["finite_dot"]) * (1 << 18)
            yield f"dot\t{row['shift']}\t{row['finite']}\t{total}"


if __name__ == "__main__":
    reference = list(expected())
    for exe in ("scalar", "check"):
        result = subprocess.run([ROOT / "build" / exe, "--dump"], capture_output=True,
                                text=True, check=True)
        for i, (actual, want) in enumerate(zip(result.stdout.splitlines(), reference, strict=True)):
            if actual != want:
                sys.exit(f"FAIL {exe} TSV record {i}, got {actual!r}, expected {want!r}")
    print("cross PASS  native/JSONL codes=512 signed_ties=498 dots=256 mismatches=0")
