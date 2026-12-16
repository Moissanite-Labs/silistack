"""Build the deterministic corpus and check both the algebra and the stored bytes."""

import argparse
import json
import sys
from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import absorption
from src.certificates import certify, dump, verify
from src.exact import diag, mul, require, sub, transpose

DATA = ROOT / "data" / "certificates.jsonl"
FORGERIES = ROOT / "data" / "forgeries.jsonl"


def example_matrix(m, n, seed):
    return [[Q(((i + 3) * (j + 5) + seed * (i - j + 1)) % 17 - 8,
               1 + (i + 2 * j + seed) % 4) for j in range(n)] for i in range(m)]


def examples():
    yield certify("lora", w=[[1, 2], [3, 4]], a=[[1, 2]], b=[[3], [-1]], x=[2, -1])
    for m, n, r in ((1, 3, 1), (2, 3, 1), (3, 2, 2), (4, 4, 2), (4, 6, 2),
                    (4, 6, 3), (6, 4, 2), (8, 8, 4), (7, 11, 3), (9, 5, 4)):
        yield certify("lora", w=example_matrix(m, n, 1), b=example_matrix(m, r, 2),
                      a=example_matrix(r, n, 3), x=example_matrix(1, n, 4)[0])
    for b in ([[1, 1], [2, 2], [3, 3]], [[1, -1], [2, -2], [3, -3]]):
        yield certify("lora", w=example_matrix(3, 3, 5), b=b,
                      a=[[1, -2, 3], [1, -2, 3]], x=[1, 2, 3])

    yield certify("merge", case="obstruction", b1=[[1], [2]], a1=[[3, 1]],
                  b2=[[3], [1]], a2=[[1, -1]])
    yield certify("merge", case="obstruction", b1=example_matrix(3, 2, 2),
                  a1=example_matrix(2, 4, 3), b2=example_matrix(3, 2, 4),
                  a2=example_matrix(2, 4, 5))
    yield certify("merge", case="orthogonal", b1=[[1], [1]], a1=[[1, 2]],
                  b2=[[1], [-1]], a2=[[-2, 1]])
    yield certify("merge", case="orthogonal", b1=[[1], [0]], a1=[[1, 0]],
                  b2=[[0], [1]], a2=[[0, 1]])
    yield certify("merge", case="obstruction", b1=[[1]], a1=[[1]], b2=[[2]], a2=[[2]])
    yield certify("merge", case="shared", b1=[[1], [1]], a1=[[1, 2]],
                  b2=[[2], [-1]], a2=[[1, 2]])

    for alpha in (1, Q(3, 2), 8):
        yield certify("scaling", alpha=alpha)

    # Orthogonal columns from rational rotations, with distinct and tied spectra.
    u = [[Q(3, 5), Q(-4, 5), 0], [Q(4, 5), Q(3, 5), 0], [0, 0, 1]]
    v = [[1, 0, 0], [0, Q(5, 13), Q(12, 13)], [0, Q(-12, 13), Q(5, 13)]]
    for s in ([5, 3, 1], [Q(5, 2), Q(5, 2), Q(1, 2)]):
        w = mul(mul(u, diag(s)), transpose(v))
        for k in (1, 2, 3):
            yield certify("pissa", w=w, u=u, sigma=s, v=v, k=k, x=[1, 2, -3])
    yield certify("pissa", w=[[4, 0], [0, 3], [0, 0]], u=[[1, 0], [0, 1], [0, 0]],
                  sigma=[4, 3], v=[[1, 0], [0, 1]], k=1, x=[-2, 3])
    for v, mags in (([[3, -5, 8], [4, 12, -15]], [2, Q(3, 2), 7]),
                    ([[Q(3, 5), 2], [Q(-4, 5), 3], [0, -6]], [Q(1, 3), 5])):
        a, b = example_matrix(1, len(mags), 5), example_matrix(len(v), 1, 6)
        yield certify("dora", w=sub(v, mul(b, a)), a=a, b=b, m=mags)
    yield from absorption.examples()


def forgeries(records):
    def first(kind):
        return deepcopy(next(r for r in records if r["kind"] == kind))

    rank = first("lora")
    rank["claims"]["delta"] = [[1, 0], [0, 1]]
    yield dict(error="claimed update exceeds factor rank", record=rank)

    average = first("merge")
    average["claims"]["defect"] = [[0, 0], [0, 0]]
    yield dict(error="wrong averaging defect", record=average)

    split = first("pissa")
    split["claims"]["residual"][0][0] = 1
    yield dict(error="non-orthogonal residual", record=split)

    direction = first("dora")
    direction["claims"]["direction"][0][0] = 1
    yield dict(error="non-unit direction", record=direction)


def unique_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def reject_number(_):
    raise ValueError("non-integer JSON number")


def check_depth(obj, remaining=12):
    require(remaining >= 0, "excessive nesting")
    if type(obj) in (dict, list):
        for child in (obj.values() if type(obj) is dict else obj):
            check_depth(child, remaining - 1)


def parse(line):
    require(len(line) <= 1_000_000, "record too long")
    try:
        obj = json.loads(line, object_pairs_hook=unique_keys,
                         parse_constant=reject_number, parse_float=reject_number)
        check_depth(obj)
        return obj
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc


def read_records(path):
    with path.open("rb") as handle:
        line = handle.readline(1_000_001)
        require(line, "empty corpus")
        while line:
            yield parse(line.decode("utf-8"))
            line = handle.readline(1_000_001)


def check_forgery(item):
    try:
        verify(item["record"])
    except ValueError as exc:
        require(str(exc) == item["error"], "wrong rejection reason")
    else:
        raise ValueError("accepted forged certificate")


def serialize(rows):
    return "".join(dump(r) + "\n" for r in rows).encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--write", action="store_true", help="regenerate bundled data")
    options.add_argument("--file", type=Path, help="verify external JSON Lines records")
    args = parser.parse_args()
    if args.file:
        counts = Counter()
        for record in read_records(args.file):
            verify(record)
            counts[record["kind"]] += 1
        print(f"verified {counts.total()} records")
        return
    records = list(examples())
    bad = list(forgeries(records))
    for path, rows, check in ((DATA, records, verify), (FORGERIES, bad, check_forgery)):
        for item in rows:
            check(item)
        expected = serialize(rows)
        if args.write:
            path.write_bytes(expected)
        for item in read_records(path):
            check(item)
        require(path.read_bytes() == expected, f"{path.name} differs from regeneration")
    counts = Counter(r["kind"] for r in records)
    print(f"verified {len(records)} records, rejected {len(bad)} forgeries")
    print(" ".join(f"{k}={n}" for k, n in sorted(counts.items())))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f"verification failed: {error}")
