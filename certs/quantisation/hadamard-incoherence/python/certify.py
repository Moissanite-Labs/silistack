"""Reconstruct every canonical line. Reject extra data, alternative encodings and gaps."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algebra
import moments
import quant


def records():
    yield "HIC 1"
    yield from algebra.structural_records()
    yield from moments.records()
    yield from quant.records(algebra.fwht, algebra.signs)
    yield from algebra.kernel_records()


def run(path, generate=False):
    digest = sha256()
    count = 0
    with path.open("wb" if generate else "rb") as stream:
        for count, line in enumerate(records(), 1):
            expected = (line + "\n").encode("ascii")
            if generate:
                stream.write(expected)
            elif stream.read(len(expected)) != expected:
                raise ValueError(f"record {count} differs")
            digest.update(expected)
        if not generate and stream.read(1):
            raise ValueError("trailing data")
    return f"{digest.hexdigest()} {count}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    try:
        print(run(args.path, args.generate))
    except (OSError, ValueError) as error:
        sys.exit(f"rejected: {error}")


if __name__ == "__main__":
    main()
