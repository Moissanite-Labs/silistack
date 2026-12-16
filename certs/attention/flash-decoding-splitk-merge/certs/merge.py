"""Exact rational certificates for split attention. Run with --generate to rebuild."""
import argparse
import json
from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations, permutations
from math import comb, factorial, lcm
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "merge.jsonl"


class Invalid(ValueError):
    """An input or a certificate failed its exact check."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def oracle(rows, blocks):
    """Compute directly in the original scale, with no local softmax operations."""
    weights = [a * Q(2) ** e for e, a, _ in rows]
    total = sum(weights)
    output = tuple(sum(weights[i] * row[2][k] for i, row in enumerate(rows)) / total
                   for k in range(len(rows[0][2])))
    prob = tuple(sum(weights[i] for i in block) / total for block in blocks)
    peak = max(row[0] for row in rows)
    return peak, total / Q(2) ** peak, output, prob


def local(rows, block):
    """State is (peak exponent, shifted mass, shifted value numerator)."""
    m = max(rows[i][0] for i in block)
    mass = Q(0)
    num = [Q(0)] * len(rows[0][2])
    for i in block:
        e, a, value = rows[i]
        weight = a / (1 << (m - e))
        mass += weight
        for k, x in enumerate(value):
            num[k] += weight * x
    return m, mass, tuple(num)


def merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a[0] < b[0]:
        a, b = b, a
    divisor = 1 << (a[0] - b[0])
    return (a[0], a[1] + b[1] / divisor,
            tuple(x + y / divisor for x, y in zip(a[2], b[2], strict=True)))


def flat(parts):
    """Rescale and average normalized partial outputs."""
    peak = max(part[0] for part in parts)
    alpha = [mass / (1 << (peak - m)) for m, mass, _ in parts]
    outputs = [tuple(x / mass for x in num) for _, mass, num in parts]
    length = sum(alpha)
    out = tuple(sum(a * x for a, x in zip(alpha, column, strict=True)) / length
                for column in zip(*outputs, strict=True))
    return peak, length, out, tuple(a / length for a in alpha)


def check_trees(parts, expected, join):
    """Induct on subsets. Each ordered root cut combines two certified subtrees."""
    p = len(parts)
    states = {}
    counts = {}
    cuts = 0
    for mask in range(1, 1 << p):
        if mask & (mask - 1) == 0:
            states[mask] = parts[mask.bit_length() - 1]
            counts[mask] = 1
            continue
        left = (mask - 1) & mask
        counts[mask] = 0
        while left:
            right = mask ^ left
            value = join(states[left], states[right])
            require(states.setdefault(mask, value) == value, "tree disagreement")
            counts[mask] += counts[left] * counts[right]
            cuts += 1
            left = (left - 1) & mask
    root = (1 << p) - 1
    require(states[root] == expected, "tree root")
    require(counts[root] == factorial(p) * comb(2 * p - 2, p - 1) // p,
            "incomplete tree enumeration")
    return cuts, counts[root]


def check_paths(parts, join):
    """Check one leaf's contribution through each possible pair of child peaks.

    For fixed peaks, merge is linear on the two (mass, numerator) tuples.
    A zero probe isolates the contribution from one side of the merge.
    It is an algebraic test vector, never a masked block.
    """
    peaks = sorted({state[0] for state in parts})
    checked = 0
    for m, mass, num in parts:
        for mid in peaks:
            if mid < m:
                continue
            factor = Q(2) ** (m - mid)
            child = mid, mass * factor, tuple(x * factor for x in num)
            for peer in peaks:
                other = peer, Q(0), (Q(0),) * len(num)
                end = max(mid, peer)
                scale = Q(2) ** (m - end)
                direct = end, mass * scale, tuple(x * scale for x in num)
                require(join(child, other) == join(other, child) == direct, "rescale path")
                checked += 2
    return checked


def check_order(parts, expected, join):
    left = right = None
    for part, reverse in zip(parts, reversed(parts)):
        left = join(left, part)
        right = join(reverse, right)
    level = parts
    while len(level) > 1:
        level = [join(x, y) for x, y in zip(level[::2], level[1::2])] + (
            level[-1:] if len(level) % 2 else [])
    require(left == right == level[0] == expected, "ordered trees")


def orders(p):
    if p <= 6:
        yield from permutations(range(p))
    else:
        # All odd strides are invertible for the larger power-of-two cases.
        for step in range(1, p, 2):
            for offset in range(p):
                yield tuple((offset + step * i) % p for i in range(p))
        # Single adjacent exchanges also exercise non-affine permutations.
        for i in range(p - 1):
            order = list(range(p))
            order[i], order[i + 1] = order[i + 1], order[i]
            yield tuple(order)


def verify(record, join=merge, partial=local, combine=flat):
    rows = [(e, Q(a), tuple(map(Q, v))) for e, a, v in record["rows"]]
    blocks = record["blocks"]
    c = record["shift"]
    require(rows and type(c) is int and all(type(e) is int and a > 0 and v and
            len(v) == len(rows[0][2]) for e, a, v in rows), "invalid row or shift")
    indices = [i for block in blocks for i in block]
    require(all(blocks) and all(type(i) is int for i in indices)
            and sorted(indices) == list(range(len(rows))), "bad partition")
    peak, length, out, prob = oracle(rows, blocks)
    require(record["expected"] == encode(peak, length, out, prob), "stored result")
    root = peak, length, tuple(length * x for x in out)
    parts = [partial(rows, block) for block in blocks]
    for block, part in zip(blocks, parts, strict=True):
        subset = [rows[i] for i in block]
        m, mass, vector, _ = oracle(subset, [range(len(subset))])
        require(part == (m, mass, tuple(mass * x for x in vector)), "local residual")
    require(join(None, None) is None and all(join(None, a) == join(a, None) == a
            for a in parts), "empty identity")
    for a, b in combinations(parts, 2):
        require(join(a, b) == join(b, a), "commutativity")
    for a, b, d in permutations(parts, 3):
        require(join(a, join(b, d)) == join(join(a, b), d), "associativity")
    for delta in (c, -4096, 4096):
        shifted = [(e + delta, a, v) for e, a, v in rows]
        moved = [partial(shifted, block) for block in blocks]
        require(moved == [(m + delta, mass, num) for m, mass, num in parts], "local shift")
        require(combine(moved) == (peak + delta, length, out, prob), "global shift")
        check_order(moved, (peak + delta, *root[1:]), join)
    p = len(parts)
    cuts, trees = check_trees(parts, root, join) if p <= 8 else (0, 0)
    paths = check_paths(parts, join)
    tested = 0
    for perm in orders(p):
        ordered = [parts[i] for i in perm]
        require(combine(ordered) == (peak, length, out, tuple(prob[i] for i in perm)),
                "flat residual")
        if p > 8:
            check_order(ordered, root, join)
        tested += 1
    return tested, cuts, trees, paths


def partitions(n):
    """Canonical set partitions by insertion of the largest index."""
    if n == 1:
        yield [[0]]
        return
    for blocks in partitions(n - 1):
        for i, block in enumerate(blocks):
            yield blocks[:i] + [block + [n - 1]] + blocks[i + 1:]
        yield blocks + [[n - 1]]


def layouts():
    for n in range(1, 7):
        for blocks in partitions(n):
            yield "exhaustive", blocks
    for p in (1, 2, 4, 8, 16):
        yield "uniform", [list(range(3 * j, 3 * j + 3)) for j in range(p)]
        if p == 1:
            continue
        n = 5 * p - 3
        yield "tail", [list(range(i, min(i + 5, n))) for i in range(0, n, 5)]
        n = 4 * p - 3
        yield "singleton", [list(range(i, i + 4)) for i in range(0, n - 1, 4)] + [[n - 1]]
        yield "strided", [list(range(i, 4 * p + 1, p)) for i in range(p)]
        n = p * (p + 1) // 2
        mixed = sorted(range(n), key=lambda i: (37 * i + 11) % n)
        yield "irregular", [mixed[j * (j - 1) // 2:j * (j + 1) // 2] for j in range(1, p + 1)]


def encode(peak, length, out, prob):
    return {"M": peak, "L": str(length), "O": list(map(str, out)),
            "prob": list(map(str, prob))}


def integer_fixture(rows, blocks):
    """Clear every factor denominator and use the least exponent as the unit."""
    base = min(e for e, _, _ in rows)
    high = max(e for e, _, _ in rows)
    scale = lcm(*(a.denominator for _, a, _ in rows))
    units = [(a.numerator * (scale // a.denominator)) << (e - base) for e, a, _ in rows]
    total = sum(units)
    masses = [Q(sum(units[j] for j in block), total) for block in blocks]
    values = [Q(0)] * len(rows[0][2])
    for weight, (_, _, v) in zip(units, rows, strict=True):
        for k, value in enumerate(v):
            values[k] += Q(weight, total) * value
    return encode(high, Q(total, scale << (high - base)), values, masses)


def corpus():
    for number, (kind, blocks) in enumerate(layouts()):
        n = sum(map(len, blocks))
        rows = []
        for i in range(n):
            e = (i * i + 3 * i + n) % 13 - 7
            if kind == "uniform":
                e = 0
            if kind == "singleton" and i == n - 1:
                e = 211
            a = Q(1 + 7 * i % 19, 2 + i % 7)
            v = (Q(i - n // 2, 5), Q((-1) ** i * (i + 1), i + 2), Q(3 - i % 9))
            rows.append((e, a, v))
        yield {"kind": kind, "blocks": blocks, "shift": (-997, -1, 0, 7, 1024)[number % 5],
               "rows": [[e, str(a), list(map(str, v))] for e, a, v in rows],
               "expected": integer_fixture(rows, blocks)}


def mutations(source):
    rejected = 0
    for path, fault, reason in (
        (("blocks", 0), [], "bad partition"),
        (("blocks", 0, 0), 1, "bad partition"),
        (("blocks", 0, 0), -1, "bad partition"),
        (("rows", 0, 0), 100, "stored result"),
        (("rows", 0, 1), "0", "invalid row or shift"),
        (("rows", 0, 1), "-1/2", "invalid row or shift"),
        (("rows", 0, 2), ["1"], "invalid row or shift"),
        (("rows", 0, 2, 0), "123", "stored result"),
        (("shift",), 0.5, "invalid row or shift"),
        (("expected", "M"), -500, "stored result"),
        (("expected", "L"), "0", "stored result"),
        (("expected", "O", 1), "123", "stored result"),
        (("expected", "prob", 1), "0", "stored result"),
    ):
        changed = deepcopy(source)
        target = changed
        for field in path[:-1]:
            target = target[field]
        target[path[-1]] = fault
        try:
            verify(changed)
        except Invalid as exc:
            require(str(exc) == reason, "unexpected rejection")
            rejected += 1
        else:
            raise Invalid(f"missed mutation {path}")

    def skip_shift(a, b):
        if a is None or b is None:
            return merge(a, b)
        return max(a[0], b[0]), a[1] + b[1], tuple(x + y for x, y in zip(a[2], b[2]))

    def phantom(a, b):
        return merge(a, b) if a is not None and b is not None else (0, Q(1), (Q(0),) * 3)

    def bad_mass(rows, block):
        m, mass, num = local(rows, block)
        return m, mass + 1, num

    def unweighted(parts):
        peak, length, _, prob = flat(parts)
        outputs = [tuple(x / mass for x in num) for _, mass, num in parts]
        return peak, length, tuple(sum(col) / len(parts) for col in zip(*outputs)), prob

    for fault, reason in (({"join": skip_shift}, "ordered trees"),
                          ({"join": phantom}, "empty identity"),
                          ({"partial": bad_mass}, "local residual"),
                          ({"combine": unweighted}, "global shift")):
        try:
            verify(source, **fault)
        except Invalid as exc:
            require(str(exc) == reason, "unexpected arithmetic rejection")
            rejected += 1
        else:
            raise Invalid(f"missed mutation {reason}")
    return rejected


def line(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    if parser.parse_args().generate:
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_text("".join(map(line, corpus())), encoding="ascii", newline="\n")
        return
    cases = tested = exhaustive = cuts = trees = paths = rejected = 0
    with DATA.open(encoding="ascii", newline="") as data:
        for raw, model in zip(data, corpus(), strict=True):
            require(raw == line(model), f"corpus mismatch at line {cases + 1}")
            record = json.loads(raw)
            n, edges, count, probes = verify(record)
            cases += 1
            tested += n
            cuts += edges
            trees += count
            paths += probes
            if record["kind"] == "exhaustive":
                exhaustive += n
            if record["kind"] == "singleton" and len(record["blocks"]) == 4:
                rejected += mutations(record)
    require(cases == 299 and exhaustive == 5316 and rejected == 17, "incomplete coverage")
    print(f"merge cases={cases} exhaustive_labelings={exhaustive} flat_orders={tested} "
          f"ordered_cuts={cuts} dp_trees={trees} path_probes={paths} "
          f"shifts={3 * cases} mutations={rejected} residual=0")


if __name__ == "__main__":
    main()
