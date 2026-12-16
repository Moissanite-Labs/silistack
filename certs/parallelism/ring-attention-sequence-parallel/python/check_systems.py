"""Derive causal work from token ownership and overlap from per-round times."""

import json
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
DEVICES = (2, 3, 4, 5, 8, 16, 32)
BLOCKS = (2, 6, 16, 64, 256)


class Invalid(ValueError):
    """A measured quantity differs from its certificate or a derived bound."""


def require(ok, name):
    if not ok:
        raise Invalid(name)


def records(name):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate field")
        return result

    with (DATA / name).open(encoding="ascii") as stream:
        return [json.loads(line, object_pairs_hook=unique) for line in stream]


def compare(record, expected):
    require(record.keys() == expected.keys(), "schema")
    for name, value in expected.items():
        # Distinguish booleans and integers, including inside lists.
        require(json.dumps(record[name], sort_keys=True) == json.dumps(value, sort_keys=True),
                name)


def matrix(owners, devices, block):
    """At row i, the histogram contains the owners of exactly keys 0 through i."""
    seen = [0] * devices
    work = [[0] * devices for _ in seen]
    for owner in owners:
        seen[owner] += 1
        for r, count in enumerate(seen):
            work[owner][r] += count
    require(seen == [block] * devices, "partition")
    return work


def rounds(work):
    """Rotate the resident KV blocks one hop after each visit."""
    resident = list(range(len(work)))
    for _ in work:
        yield [row[r] for row, r in zip(work, resident)]
        resident = resident[-1:] + resident[:-1]


def stripe_loads(devices, block, width):
    loads = [0] * devices
    for i in range(devices * block):
        loads[(i // width) % devices] += i + 1
    return loads


def check_causal(record, devices, block):
    n = devices * block
    half = block // 2
    total = n * (n + 1) // 2
    mean, rem = divmod(total, devices)
    require(block % 2 == 0 and rem == 0, "integrality")
    plain = matrix((i // block for i in range(n)), devices, block)
    owners = [p for p in range(devices) for _ in range(half)]
    paired = matrix(owners + owners[::-1], devices, block)
    naive = list(map(sum, plain))
    zigzag = list(map(sum, paired))
    require(sum(naive) == sum(zigzag) == total, "total")
    diagonal = block * (block + 1) // 2
    for p in range(devices):
        require(naive[p] == p * block**2 + diagonal, "row sum")
        require(zigzag[p] == mean, "paired sum")
        for r in range(devices):
            require(plain[p][r] == (diagonal if r == p else block**2 * (r < p)),
                    "contiguous tile")
            require(paired[p][r] == (diagonal if r == p else block**2 // 2),
                    "paired tile")

    dead = [step.count(0) for step in rounds(plain)]
    require(dead == list(range(devices)), "masked visits by round")
    masked = sum(dead)
    remote = devices * (devices - 1)
    require(2 * masked == remote, "masked remote visits")
    ratio = Fraction(max(naive), mean)
    limit = Fraction(2 * devices - 1, devices)
    require(limit - ratio == Fraction(devices - 1, devices * (n + 1)), "finite gap")
    # A barrier after each round charges the slowest rank in that round.
    barrier_ratio = Fraction(sum(map(max, rounds(plain))), sum(map(max, rounds(paired))))
    require(barrier_ratio == ratio, "ideal synchronous work")
    variance = Fraction(sum((x - mean)**2 for x in zigzag), devices)
    require(variance == 0, "balance")

    stripes = {}
    for k in range(1, block + 1):
        if block % k:
            continue
        loads = stripe_loads(devices, block, k)
        gap = max(loads) - min(loads)
        require(sum(loads) == total, "stripe total")
        require(gap == block * k * (devices - 1), "absolute gap")
        require(Fraction(gap, mean) == Fraction(2 * k * (devices - 1), n + 1),
                "relative gap")
        stripes[str(k)] = loads
    require(stripes[str(block)] == naive, "single stripe")
    compare(record, dict(P=devices, B=block, mean=mean, naive=naive, zigzag=zigzag,
                         variance=variance.numerator, ratio=str(ratio), limit=str(limit),
                         stripes=stripes, zigzag_local=paired[0][0], zigzag_remote=paired[0][1],
                         dead_by_round=dead, dead_count=masked,
                         dead_share_all=str(Fraction(masked, devices**2)),
                         dead_share_remote=str(Fraction(masked, remote))))
    return len(stripes)


def check_overlap(record):
    rate, link, width, dim, block = (record[k] for k in ("F", "beta", "elem", "d", "B"))
    require(all(type(x) is int and x > 0 for x in (rate, link, width, dim, block)),
            "positive parameters")
    # Each valid entry incurs a dot product and a scaled vector addition.
    scores = block * block
    flops = scores * (2 * dim + 2 * dim)
    kv = block * dim * width
    compute = Fraction(flops, rate)
    transfer = Fraction(kv + kv, link)
    threshold = Fraction(block * transfer, compute)
    require(2 * link * threshold == width * rate, "threshold cancellation")
    margin = 2 * block * link - width * rate
    require(compute - transfer == Fraction(2 * block * dim * margin, rate * link),
            "time difference")
    require((compute >= transfer) == (margin >= 0) == (block >= threshold),
            "weak inequality")
    require((compute < transfer) == (block < threshold), "strict inequality")
    compare(record, dict(F=rate, beta=link, elem=width, d=dim, B=block, flops=flops,
                         volume=2 * kv, compute=str(compute), transfer=str(transfer),
                         threshold=str(threshold), overlap=compute >= transfer))
    return (margin > 0) - (margin < 0)


def overlap_grid(rows):
    # Explicit boundary coverage, including a threshold below the first feasible B.
    cases = [
        (240 * 10**12, 400 * 10**9, 2, [1, 599, 600, 601, 1202]),
        (250 * 10**12, 480 * 10**9, 2, [1, 519, 520, 521, 1042]),
        (123 * 10**12, 448 * 10**9, 4, [1, 548, 549, 550, 1100]),
        (81 * 10**12, 500 * 10**9, 1, [1, 80, 81, 82, 164]),
        (9, 10, 2, [1, 2]),
    ]
    expected = {(f, link, w, b, d) for f, link, w, sizes in cases
                for b, d in product(sizes, (1, 64, 128, 257))}
    observed = {(r["F"], r["beta"], r["elem"], r["B"], r["d"]) for r in rows}
    require(expected == observed and len(rows) == len(expected), "overlap grid")
    counts = Counter(map(check_overlap, rows))
    require(set(counts) == {-1, 0, 1}, "boundary regimes")
    return counts


def mutations(layout, tie):
    """Require the indicated detector to reject each changed field."""
    def corrupt(record, verify, path, replacement, reason):
        bad = deepcopy(record)
        node = bad
        for name in path[:-1]:
            node = node[name]
        node[path[-1]] = replacement
        try:
            verify(bad)
        except Invalid as error:
            require(str(error) == reason, f"incorrect detector for {path}")
        else:
            raise Invalid(f"accepted mutation at {path}")

    def check_three(row):
        check_causal(row, 3, 2)

    # This grid point has mirrored loads [7,7,7] and cyclic loads [5,7,9].
    wrong_layout = [
        (("P",), 2), (("B",), 3), (("naive", 2), 10), (("zigzag", 1), 8),
        (("mean",), 6), (("variance",), 1), (("ratio",), layout["limit"]),
        (("limit",), "2"), (("stripes", "1", 2), 7), (("zigzag_local",), 2),
        (("zigzag_remote",), 0), (("dead_by_round", 1), 2), (("dead_count",), 4),
        (("dead_share_all",), "1/2"), (("dead_share_remote",), "1/3"),
    ]
    for path, error in wrong_layout:
        corrupt(layout, check_three, path, error, path[0])
    wrong_tie = {"flops": tie["flops"] // 2, "volume": tie["volume"] * 2,
                 "compute": "0", "transfer": "1", "threshold": "599",
                 "overlap": False}
    for key, value in wrong_tie.items():
        corrupt(tie, check_overlap, (key,), value, key)
    parameters = ("F", "beta", "elem", "d", "B")
    for key in parameters:
        corrupt(tie, check_overlap, (key,), 0, "positive parameters")
    return len(wrong_layout) + len(wrong_tie) + len(parameters)


def main():
    rows = records("causal.jsonl")
    grid = list(product(DEVICES, BLOCKS))
    require(len(rows) == len(grid), "causal grid")
    stripes = sum(check_causal(row, *case) for row, case in zip(rows, grid))
    example = rows[grid.index((3, 2))]
    require(example["stripes"]["1"] == [5, 7, 9] and 9 - 5 > example["B"],
            "stripe counterexample")
    overlap = records("overlap.jsonl")
    counts = overlap_grid(overlap)
    tie = next(r for r in overlap if r["B"] == 600)
    killed = mutations(example, tie)
    masked = sum(row["dead_count"] for row in rows)
    remote = sum(row["P"] * (row["P"] - 1) for row in rows)
    print(f"systems PASS layouts={len(rows)} ranks={sum(r['P'] for r in rows)} "
          f"variance=0 stripes={stripes} masked_remote={masked}/{remote} "
          f"overlap={len(overlap)} below={counts[-1]} equal={counts[0]} "
          f"above={counts[1]} mutations={killed}")


if __name__ == "__main__":
    main()
