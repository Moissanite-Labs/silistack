"""Verify a token table independently of the integer certificate producer."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path


SIZES = {1, 2, 4, 8, 16}


def check(ok, context):
    if not ok:
        raise ValueError(context)


def verify_coefficients(counts):
    """Check each basis vector of the space of microbatch means at once."""
    m, n = len(counts), sum(counts)
    coefficients = [0] * m
    for a, b in combinations(range(m), 2):
        distance = counts[b] - counts[a]
        coefficients[a] += distance
        coefficients[b] -= distance
    for c, size in zip(coefficients, counts, strict=True):
        check(Q(c, m*n) == Q(1, m) - Q(size, n), "pair coefficient")
        check(Q(size, n) / size == Q(1, n), "individual token weight")
        check((Q(1, m*size) == Q(1, n)) == (size*m == n), "weight equality")


def global_mean(sums, n):
    if not n:
        raise ZeroDivisionError("no supervised tokens in the entire batch")
    return [sum(column) / n for column in zip(*sums, strict=True)]


def verify(row):
    check(set(row) == {"case", "tokens", "parts", "counts", "sums", "exact",
                       "naive", "bias", "dot", "ratios"}, "schema")
    tokens, parts = row["tokens"], row["parts"]
    m = len(parts)
    check(m in SIZES and all(parts) and tokens, "empty or invalid batch")
    indices = [i for part in parts for i in part]
    check(all(type(i) is int for i in indices) and
          sorted(indices) == list(range(len(tokens))), "partition")
    d = len(tokens[0]) - 2
    check(d > 0, "dimension")
    active = {}
    for i, token in enumerate(tokens):
        check(len(token) == d + 2 and all(type(x) is int for x in token), "token")
        label, den, *values = token
        check((label == -100 or label >= 0) and den > 0, "label or denominator")
        if label != -100:
            active[i] = [Q(v, den) for v in values]

    n = len(active)
    # The full-batch path never reads membership or per-part sums.
    check(n > 0, "no global mean")
    full = [sum(col) / n for col in zip(*active.values(), strict=True)]
    groups = [[active[i] for i in part if i in active] for part in parts]
    counts = list(map(len, groups))
    check(counts == row["counts"] and all(type(c) is int for c in row["counts"]),
          "active counts")
    sums = [[sum((v[j] for v in group), Q()) for j in range(d)] for group in groups]
    check([list(map(str, v)) for v in sums] == row["sums"], "local sums")
    check(sum(counts) == n and global_mean(sums, n) == full, "sum reduction")
    check(list(map(str, full)) == row["exact"], "global gradient")

    # An average over rank sums needs a factor of ranks/N.
    ranks = min(4, m)
    for j in range(d):
        local = [sum(v[j] for v in sums[r::ranks]) for r in range(ranks)]
        check(sum(local) / ranks * Q(ranks, n) == full[j], "rank average")

    means = []
    for size, vector in zip(counts, sums, strict=True):
        if size:
            means.append([v / size for v in vector])
        else:
            check(not any(vector), "nonzero empty sum")
            try:
                vector[0] / size
            except ZeroDivisionError:
                means.append(None)
            else:
                raise ValueError("empty mean accepted")
    for j in range(d):
        weighted = sum(Q(c, n) * v[j] for c, v in zip(counts, means) if c)
        check(weighted == full[j], "weighted mean")
    if 0 in counts:
        check(all(row[k] is None for k in ("naive", "dot", "bias", "ratios")),
              "defined empty mean")
        return "masked", False

    verify_coefficients(counts)
    ratios = [Q(1, m*c) / Q(1, n) for c in counts]
    check(list(map(str, ratios)) == row["ratios"], "token ratios")
    for c, ratio in zip(counts, ratios):
        check((ratio > 1) == (m*c < n) and (ratio < 1) == (m*c > n), "weight direction")
    naive = [sum(col) / m for col in zip(*means, strict=True)]
    check(row["naive"] == list(map(str, naive)), "naive gradient")
    bias = [a - b for a, b in zip(naive, full)]
    for j in range(d):
        pairs = sum((counts[b] - counts[a]) * (means[a][j] - means[b][j])
                    for a, b in combinations(range(m), 2))
        check(Q(pairs, m*n) == bias[j], "pairwise identity")
    check(row["bias"] == list(map(str, bias)), "bias")
    dot = sum(a*b for a, b in zip(naive, full))
    check(row["dot"] == str(dot), "dot product")
    if len(set(counts)) == 1:
        check(naive == full and not any(bias), "fixed length")
        return "fixed", False
    if dot < 0:
        # Exact loss change at unit step for L_i(theta) = g_i . theta.
        change = sum(sum(-x*y for x, y in zip(g, naive)) for g in active.values()) / n
        check(change == -dot and change > 0, "uphill step")
    return ("biased" if any(bias) else "balanced"), dot < 0


def mutations(row):
    # Use a legal but wrong rational for each scalar, even for zero witnesses.
    for key in ("exact", "naive", "bias", "ratios"):
        old = row[key]
        yield key, (["0"] if old is None else [str(Q(old[0]) + 1), *old[1:]])
    yield "dot", ("0" if row["dot"] is None else str(Q(row["dot"]) - 1))
    counts, sums = row["counts"], row["sums"]
    yield "counts", [counts[0] + 1, *counts[1:]]
    yield "sums", [[str(Q(sums[0][0]) - 1), *sums[0][1:]], *sums[1:]]
    yield "parts", [row["parts"][0] + [0], *row["parts"][1:]]
    first, *others = row["tokens"]
    yield "tokens", [[0 if first[0] == -100 else -100, *first[1:]], *others]


def main():
    totals, coverage, batches = Counter(), defaultdict(set), {}
    seen = set()
    for line in (Path(__file__).parent / "data/gradients.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        case, parts = row["case"], row["parts"]
        if case == "cuts":
            check(len(row["tokens"]) == 8 and
                  [i for part in parts for i in part] == list(range(8)), "noncontiguous cut")
        key = case, tuple(map(tuple, parts))
        check(key not in seen, "duplicate partition")
        seen.add(key)
        reference = (row["tokens"], row["exact"])
        check(reference == batches.setdefault(case, reference), "repartition mismatch")
        category, flipped = verify(row)
        m = len(parts)
        coverage[category].add(m)
        totals[category] += 1
        totals["empty"] += row["counts"].count(0)
        if flipped:
            coverage["flips"].add(m)
            totals["flips"] += 1
            totals["vector_flips"] += len(row["exact"]) > 1
        # Exercise each semantic field on representatives of every outcome and size.
        bucket = (category, flipped, m)
        if not totals[bucket]:
            for field, bad in mutations(row):
                try:
                    verify({**row, field: bad})
                except ValueError:
                    totals["mutations"] += 1
                else:
                    raise ValueError(f"accepted mutation of {field}")
        totals[bucket] += 1

    check(all((name, (tuple(range(len(data[0]))),)) in seen
              for name, data in batches.items()), "missing unsplit baseline")
    check(coverage["fixed"] == SIZES and totals["vector_flips"] > 0, "controls")
    for kind in ("flips", "biased", "masked", "balanced"):
        check(coverage[kind] == SIZES - {1}, kind)
    cuts = sum(case == "cuts" for case, _ in seen)
    check(cuts == 44, "contiguous cut count")
    try:
        global_mean([[Q(0)]], 0)
    except ZeroDivisionError:
        pass
    else:
        raise ValueError("globally empty update")
    # All small positive count tuples through M=4 and large counts.
    proofs = 0
    for m in (1, 2, 4):
        for lengths in product(range(1, 6), repeat=m):
            verify_coefficients(lengths)
            proofs += 1
    for m in sorted(SIZES):
        verify_coefficients([10**80 + 2**k for k in range(m)])
        proofs += 1
    detail = " ".join(f"{k}={totals[k]}" for k in (
        "fixed", "biased", "balanced", "masked", "empty", "flips", "vector_flips", "mutations"))
    print(f"gradients PASS rows={len(seen)} batches={len(batches)} "
          f"extra_count_tuples={proofs} {detail}")


if __name__ == "__main__":
    main()
