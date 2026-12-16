"""Emit canonical JSON or verify the entire document against a fresh computation."""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import stat
import sys

from . import geometry, native, oracle, softmax


def canonical(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def identical(path, expected):
    """Only compare a regular, bounded, non-symlink file, including EOF."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            return (stat.S_ISREG(info.st_mode) and info.st_size == len(expected)
                    and stream.read(len(expected) + 1) == expected)
    except OSError:
        return False


def exact():
    streaming = softmax.report()
    for name, (scores, values) in softmax.cases().items():
        lo, hi = oracle.average(scores, values)
        a, b = map(Fraction, streaming["cases"][name]["reference"])
        native.require(lo <= a <= b <= hi, f"{name} disagrees with positive series")
    return {"geometry": geometry.report(), "streaming": streaming}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--native", type=Path, help="certify a locally built kernel driver")
    parser.add_argument("--check", type=Path, help="require exact canonical file equality")
    args = parser.parse_args()
    data = canonical(native.report(args.native.resolve()) if args.native else exact())
    if args.check is None:
        sys.stdout.buffer.write(data)
    elif not identical(args.check, data):
        print("certificate rejected", file=sys.stderr)
        return 1
    return 0
