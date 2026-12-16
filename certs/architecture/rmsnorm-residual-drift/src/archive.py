"""Generate or replay the fixed certificate corpus, one canonical JSON object per line."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certificates import records

DATA = Path(__file__).resolve().parents[1] / "data" / "certificates.jsonl"


def encode(record):
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("ascii") + b"\n"


def reference():
    """Recompute every field from the specified cases, independent of the file."""
    seen = set()
    result = []
    for record in records():
        if record["id"] in seen:
            raise ValueError(f"duplicate case {record['id']}")
        seen.add(record["id"])
        result.append((record["id"], record["kind"], encode(record)))
    return result


def verify(stream, expected):
    # Bounded reads also reject overlong records, duplicate keys, missing final
    # newline, alternate rational spellings, nonfinite numbers and extra data.
    for index, (name, _, canonical) in enumerate(expected, 1):
        if stream.readline(len(canonical) + 1) != canonical:
            raise ValueError(f"line {index} does not match {name}")
    if stream.read(1):
        raise ValueError("unexpected trailing data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=DATA)
    parser.add_argument("--write", action="store_true", help="regenerate the specified file")
    args = parser.parse_args()
    expected = reference()
    if args.write:
        args.file.write_bytes(b"".join(row for _, _, row in expected))
    try:
        with args.file.open("rb") as stream:
            verify(stream, expected)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    counts = Counter(kind for _, kind, _ in expected)
    print(f"verified={len(expected)} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
