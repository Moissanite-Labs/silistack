"""Regenerate the corpus in memory and compare every byte in canonical order."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import ad, differences, fixed, revolve

CORPUS = ROOT / "data" / "certificates.jsonl"
COUNTS = {
    "duality": 80, "batch": 64, "normalization": 1, "stale": 1,
    "revolve": 1024, "uniform": 1, "fixed": 128, "difference": 32,
}


class RecordError(ValueError):
    """The input is not the certified sequence of records."""


def records():
    seen = set()
    counts = Counter()
    for module in (ad, revolve, fixed, differences):
        for row in module.records():
            key = (row["kind"], row["id"])
            if key in seen:
                raise ArithmeticError(f"duplicate generated record {key}")
            seen.add(key)
            counts[row["kind"]] += 1
            yield row
    if counts != COUNTS:
        raise ArithmeticError(f"unexpected coverage {counts}")


def encode(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def check(stream, expected):
    """Reject noncanonical JSON too. No untrusted line is decoded or sized by input."""
    count = 0
    for count, row in enumerate(expected, 1):
        line = encode(row)
        if stream.readline(len(line) + 1) != line:
            raise RecordError(f"line {count} differs from {row['kind']} {row['id']}")
    if stream.read(1):
        raise RecordError(f"unexpected bytes after {count} records")
    return count


def write():
    with NamedTemporaryFile(dir=CORPUS.parent, delete=False) as stream:
        path = Path(stream.name)
        try:
            for row in records():
                stream.write(encode(row))
            stream.close()
            path.chmod(0o644)
            path.replace(CORPUS)
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="regenerate the tracked corpus")
    group.add_argument("--file", type=Path, default=CORPUS, help="check another certificate file")
    group.add_argument("--trace", type=int, nargs=2, metavar=("LENGTH", "SLOTS"))
    args = parser.parse_args()
    if args.trace is not None:
        length, slots = args.trace
        if not (1 <= length <= 128 and 1 <= slots <= 8):
            parser.error("trace supports 1..128 steps and 1..8 slots")
        actions = tuple(revolve.schedule(length, slots))
        result = revolve.replay(length, slots, actions)
        for op, i in actions:
            print(op, i)
        print(f"peak={result.peak} extra={result.extra} t={result.t}")
        return
    if args.write:
        write()
    try:
        with args.file.open("rb") as stream:
            count = check(stream, records())
    except (OSError, RecordError) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} records")
    print(" ".join(f"{name}={n}" for name, n in COUNTS.items()))


if __name__ == "__main__":
    main()
