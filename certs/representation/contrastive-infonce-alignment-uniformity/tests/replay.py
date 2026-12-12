"""Replay the rational certificate inputs through both native builds."""

from fractions import Fraction as Q
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def load(domain):
    return json.loads((ROOT / "certificates" / f"{domain}.json").read_bytes())


def require(condition, name):
    if not condition:
        raise ValueError(f"native replay failed for {name}")


def replay(executable, rows, q):
    # Put coordinates on both sides of a vector boundary without changing
    # any dot products. Both native vector widths now need a scalar tail.
    k = len(rows)
    padded = [v[:-1] + [0] * (17 - len(v)) + v[-1:] for v in rows]
    data = [k, 17, q] + [x for row in padded for x in row]
    run = subprocess.run([executable, "--input"], input=" ".join(map(str, data)),
                         text=True, stdout=subprocess.PIPE, check=True, timeout=10)
    values = list(map(int, run.stdout.split()))
    require(values[:len(data)] == data and len(values) == len(data) + k*k + 3 + k,
            "input round trip")
    g = values[len(data):len(data) + k*k]
    return [g[i:i+k] for i in range(0, len(g), k)], values[-k-3:]


def check_geometry(executable, record):
    rows, q, name = record["points"], record["scale"], record["name"]
    gram, aggregates = replay(executable, rows, q)
    fp, alignment, off, *margins = aggregates
    require(gram == record["scaled_gram"] and Q(fp, q**4) == Q(record["frame_potential"])
            and Q(off, q*q) == Q(record["off_diagonal_sum"]), name)
    if "alignment" in record:
        require(record["pairing"] == [i ^ 1 for i in range(len(rows))]
                and Q(alignment, len(rows) * q*q) == Q(record["alignment"]), name)
    for i, row in enumerate(gram):
        hardest = max(v for j, v in enumerate(row) if i // 2 != j // 2)
        require(margins[i] == row[i ^ 1] - hardest, name)


def check_scores(executable, name, q, anchor, candidates, scores):
    rows = [anchor, *candidates]
    if len(rows) % 2:
        # Repeating a negative keeps the maximum unchanged. No partition
        # or gradient is computed for this padded batch.
        rows.append(candidates[-1])
    gram, aggregates = replay(executable, rows, q)
    actual = [Q(g, q*q) for g in gram[0][1:len(scores) + 1]]
    require(actual == list(map(Q, scores)), name)
    require(Q(aggregates[3], q*q) == actual[0] - max(actual[1:]), name)


def main():
    for build in ("build", "build/san"):
        executable = ROOT / "native" / build / "verify"
        count = 0
        for record in load("geometry"):
            check_geometry(executable, record)
            count += 1
        for record in load("contrastive"):
            if "source" in record:
                s = record["source"]
                check_scores(executable, record["name"], s["denominator"], s["anchor"],
                             s["candidates"], s["scores"])
                count += 1
        for record in load("binary32"):
            q = record["scale"]
            check_scores(executable, record["name"], q, [q, 0, 0, 0, 0],
                         record["points"], record["cases"][0]["scores"])
            count += 1
        require(count == 16, "record coverage")
        print(f"Native replay ({build}) verified {count} embedding records")


if __name__ == "__main__":
    main()
