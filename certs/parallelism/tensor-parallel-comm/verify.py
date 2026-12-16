"""Replay the finite certificate corpus without trusting any serialized claims."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "data" / "certificates.jsonl"
sys.path.insert(0, str(ROOT / "src"))

import collectives
import fixed
import projection
import rounding


def records():
    for module in (projection, collectives, rounding, fixed):
        yield from module.records()


def encode(record):
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("ascii")


def check_stream(stream, expected):
    """Check exact canonical bytes. Never parse or allocate by untrusted lengths."""
    for index, line in enumerate(expected, 1):
        if stream.readline(len(line) + 1) != line:
            raise ValueError(f"record {index} differs from exact replay")
    if stream.read(1):
        raise ValueError("unexpected trailing data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--file", type=Path, default=DEFAULT, help="check another corpus")
    files.add_argument("--write", action="store_true", help="replace bundled records")
    args = parser.parse_args()
    rows = list(records())
    lines = [encode(row) for row in rows]
    if args.write:
        DEFAULT.write_bytes(b"".join(lines))
    try:
        with args.file.open("rb") as stream:
            check_stream(stream, lines)
    except (ValueError, OSError) as error:
        parser.exit(1, f"rejected {error}\n")
    counts = Counter(row["kind"] for row in rows)
    flips = sum(r["winner"] != r["exact_winner"] for r in rows if r["kind"] == "rounding")
    print(json.dumps(dict(records=len(rows), counts=counts, flips=flips), sort_keys=True))


if __name__ == "__main__":
    main()
