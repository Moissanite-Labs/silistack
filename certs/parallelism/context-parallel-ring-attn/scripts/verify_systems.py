"""Recount causal pairs by ring hop and check exact overlap and storage bounds."""

from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
LAYOUTS = ("contiguous", "zigzag", "striped")
SHAPES = {(p, p * b) for p in (1, 2, 3, 4, 5, 7, 8, 16, 32, 64)
          for b in (2, 4, 6, 10)}
RANK_COUNTS = {2, 4, 8, 16, 64}
PROFILES = {
    (128, 128, 2, 500 * 10**9, 256 * 10**12): {511, 512, 513},
    (1024, 128, 2, 300 * 10**9, 100 * 10**12): {41, 42},
    (256, 64, 4, 400 * 10**9, 80 * 10**12): {99, 100, 101},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    with (DATA / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def recount(layout, p, n, stats):
    b = n // p
    shards = [[] for _ in range(p)]
    for t in range(n):
        if layout == "contiguous":
            owner = t // b
        elif layout == "zigzag":
            owner = min(t, n - 1 - t) // (b // 2)
        else:
            owner = t % p
        shards[owner].append(t)

    pairs = []
    for r, queries in enumerate(shards):
        require(len(queries) == b, "wrong shard size")
        counts = [0] * b
        for step in range(p):
            source = (r - step) % p
            keys = shards[source]
            # Count even the discarded tiles independently of the pruning test.
            local = [sum(k <= q for k in keys) for q in queries]
            skip = keys[0] > queries[-1]
            pairs_here = sum(local)
            require(skip == (pairs_here == 0), "unsafe or incomplete pruning")
            if layout == "striped":
                expected = b * (b - 1) // 2 + b * (source <= r)
            elif layout == "zigzag":
                expected = b * b // 2 + (b // 2) * (source == r)
            elif source == r:
                expected = b * (b + 1) // 2
            else:
                expected = b * b * (source < r)
            require(pairs_here == expected, "wrong causal work per hop")
            if skip:
                stats["pruned"] += 1
            else:
                for i, count in enumerate(local):
                    counts[i] += count
        require(counts == [q + 1 for q in queries], "causal row count")
        pairs.append(sum(counts))
    require(sum(pairs) == n * (n + 1) // 2, "missing causal pairs")
    stats.update(tiles=p * p, ranks=p, pairs=sum(pairs))
    return pairs


def check_loads(name, reported, measured):
    require(reported == measured and all(type(w) is int for w in reported),
            f"{name} rank loads differ")


def check_work(row, stats, inject=False):
    require(set(row) == {"p", "n", "overhead", "idle", *LAYOUTS}, "work fields")
    p, n = row["p"], row["n"]
    require(type(p) is type(n) is int and (p, n) in SHAPES, "work shape")
    b = n // p
    # Each rank owns exactly b diagonal entries in every layout.
    half = b // 2
    contig, zigzag, striped = (recount(name, p, n, stats) for name in LAYOUTS)
    contig = [count - half for count in contig]
    zigzag = [count - half for count in zigzag]
    for name, measured in zip(LAYOUTS, (contig, zigzag, striped)):
        check_loads(name, row[name], measured)
        if inject:
            for r in range(p):
                mutant = row[name].copy()
                mutant[r] += 1
                try:
                    check_loads(name, mutant, measured)
                except ValueError:
                    stats["killed"] += 1
                else:
                    raise RuntimeError(f"accepted corrupted {name} load at rank {r}")

    mean = Q(sum(contig), p)
    require(mean == Q(n * n, 2 * p), "mean triangle area")
    require(contig == [Q(2 * r + 1, 2) * b**2 for r in range(p)], "contiguous law")
    require(Q(min(contig), max(contig)) == Q(1, 2 * p - 1), "contiguous imbalance")
    overhead = max(contig) / mean
    idle = Q(sum(max(contig) - w for w in contig), p * max(contig))
    require(overhead == 2 - Q(1, p) and row["overhead"] == str(overhead), "overhead")
    require(idle == Q(p - 1, 2 * p - 1) and row["idle"] == str(idle), "idle")
    if p == 8:
        dense_gap = (max(contig) - mean) / (b * n)
        require(idle == Q(7, 15) and dense_gap == Q(7, 16), "idle denominators")
    require(min(zigzag) == mean == max(zigzag), "zigzag balance")
    require(striped == [b * (r + 1) + p * b * (b - 1) // 2 for r in range(p)],
            "striped law")
    skew = max(striped) - min(striped)
    require(skew == b * (p - 1), "striped skew")
    require(skew / Q(sum(striped), p) == Q(2 * (p - 1), n + 1), "relative skew")


def check_overlap(row):
    inputs = ("p", "b", "d", "dkv", "bytes", "bw", "rate")
    outputs = ("critical", "comm", "compute", "margin", "full", "slots")
    require(set(row) == set(inputs + outputs), "overlap fields")
    require(all(type(row[k]) is int and row[k] > 0 for k in inputs), "invalid inputs")
    require(all(type(row[k]) is int for k in outputs[3:]), "noninteger output")
    p, b, d, dkv, width, bw, rate = (row[k] for k in inputs)
    require(p in RANK_COUNTS, "overlap rank count")

    slot = (b * dkv + b * dkv) * width
    full = sum(slot for _ in range(p))
    # During a transfer there is a current shard and one arriving shard.
    peak = max(slot + (slot if step + 1 < p else 0) for step in range(p))
    require(row["full"] == full and row["slots"] == peak, "KV storage")
    require(Q(full, peak) == Q(p, 2), "KV reduction")

    comm = Q(slot, bw)
    compute = Q(4 * b * b * d, rate)
    critical = (comm / b) / (compute / (b * b))
    margin = (compute - comm) * bw * rate / (2 * b)
    require(row["comm"] == str(comm) and row["compute"] == str(compute), "times")
    require(row["critical"] == str(critical), "critical block length")
    require(row["margin"] == margin == 2 * b * d * bw - dkv * width * rate, "margin")
    require((comm <= compute) == (b >= critical) == (margin >= 0), "overlap")
    require((comm == compute) == (b == critical) == (margin == 0), "boundary")
    return p, (d, dkv, width, bw, rate), b


def mutations(work, overlap):
    rejected = 0

    def reject(check, record):
        nonlocal rejected
        try:
            check(record)
        except ValueError:
            rejected += 1
        else:
            raise RuntimeError(f"accepted mutation in {record}")

    def test_work(row):
        check_work(row, Counter())

    sample = next(row for row in work if row["p"] == 8 and row["n"] == 16)
    reject(test_work, {**sample, "p": 4})
    reject(test_work, {**sample, "n": 32})
    for name in LAYOUTS:
        values = sample[name].copy()
        values[-1] += 1
        reject(test_work, {**sample, name: values})
        # For b=2, switching diagonal conventions changes every load by one.
        delta = -1 if name == "striped" else 1
        reject(test_work, {**sample, name: [w + delta for w in sample[name]]})
    reject(test_work, {**sample, "overhead": "2"})
    reject(test_work, {**sample, "idle": "7/16"})
    reject(test_work, {**sample, "contiguous": sample["zigzag"]})

    for sample in overlap:
        for name, value in sample.items():
            wrong = value + 1 if type(value) is int else str(Q(value) + 1)
            reject(check_overlap, {**sample, name: wrong})
    exposed = next(row for row in overlap if row["margin"] < 0)
    reject(check_overlap, {**exposed, "margin": -exposed["margin"]})
    return rejected


def main():
    work = read("work.jsonl")
    overlap = read("overlap.jsonl")
    stats = Counter()
    for row in work:
        check_work(row, stats, inject=True)
    require(len(work) == len(SHAPES) and {(r["p"], r["n"]) for r in work} == SHAPES,
            "work coverage")

    expected = {(p, profile, b) for p in RANK_COUNTS
                for profile, lengths in PROFILES.items() for b in lengths}
    cases = {check_overlap(row) for row in overlap}
    require(len(overlap) == len(expected) and cases == expected, "threshold coverage")
    killed = stats["killed"] + mutations(work, overlap)
    print(f"systems work={len(work)} rank_loads={stats['ranks']} "
          f"tiles={stats['tiles']} pruned={stats['pruned']} pairs={stats['pairs']} "
          f"overlap={len(overlap)} mutations_rejected={killed}")


if __name__ == "__main__":
    main()
