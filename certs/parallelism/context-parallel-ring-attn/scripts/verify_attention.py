"""Check dense certificates against two independent reductions over rotating KV shards."""

import json
from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "attention.jsonl"
CASES = {(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (8, 4), (16, 2)}
LAYOUTS = ("contiguous", "zigzag", "striped")
ZERO = (Q(0), Q(0), Q(0))  # Two numerator components and the partition.
EMPTY = (None, ZERO)  # The maximum exponent of an empty block is undefined.


class Mismatch(ValueError):
    """A failed certificate obligation."""


def require(condition, message):
    if not condition:
        raise Mismatch(message)


def rational(value):
    require(type(value) is str, "expected rational string")
    x = Q(value)
    require(str(x) == value, "noncanonical rational")
    return x


def vector(values):
    require(type(values) is list and len(values) == 2, "expected two components")
    return tuple(map(rational, values))


def chunks(layout, p, b, rank):
    """Sorted query or KV tiles owned by one rank."""
    if layout == "striped":
        return (range(rank, p * b, p),)
    if layout == "contiguous":
        return (range(rank * b, (rank + 1) * b),)
    h = b // 2
    return tuple(range(c * h, (c + 1) * h) for c in (rank, 2 * p - 1 - rank))


def check_owners(owners, layout, p, b):
    ranks = [None] * (p * b)
    for rank, pieces in enumerate(owners):
        for tile in pieces:
            for token in tile:
                require(ranks[token] is None, "repeated token")
                ranks[token] = rank
    if layout == "striped":
        expected = list(range(p)) * b
    else:
        expected = [r for r in range(p) for _ in range(b)]
        if layout == "zigzag":
            forward = expected[::2]
            expected = forward + forward[::-1]
    require(ranks == expected, "rank ownership")


def add(x, y):
    return (x[0] + y[0], x[1] + y[1], x[2] + y[2])


def scale(x, power):
    if power == 0:
        return x
    factor = Q(2) ** power
    return (x[0] * factor, x[1] * factor, x[2] * factor)


def merge(left, right):
    m, x = left
    n, y = right
    if m is None:
        return right
    if n is None:
        return left
    top = max(m, n)
    return (top, add(scale(x, m - top), scale(y, n - top)))


def expand(state):
    m, x = state
    return x if m is None else scale(x, m)


def check_laws(states, op, identity):
    """Use consecutive cyclic triples so every shard appears in all three positions."""
    for k, x in enumerate(states):
        y, z = states[k - 1], states[(k - 2) % len(states)]
        require(op(x, identity) == x == op(identity, x), "identity")
        require(op(x, y) == op(y, x), "commutativity")
        require(op(op(x, y), z) == op(x, op(y, z)), "associativity")


def shard_states(i, query_end, kv_tiles, coeff, exp, values):
    raw, shifted = ZERO, EMPTY
    for keys in kv_tiles:
        # Direct path visits even fully masked tiles and applies the element mask.
        direct = ZERO
        for j in keys:
            a, e = coeff[j], exp[j]
            w = Q(a.numerator << max(e, 0), a.denominator << max(-e, 0))
            if j > i:
                w = Q(0)
            direct = add(direct, (w * values[j][0], w * values[j][1], w))
        raw = add(raw, direct)

        # Shifted path can discard a tile before evaluating any weights.
        if keys[0] > query_end:
            require(direct == ZERO, "pruned a nonempty tile")
            continue
        visible = [j for j in keys if i >= j]
        if not visible:
            require(direct == ZERO, "empty row in a mixed tile")
            continue
        top = max(exp[j] for j in visible)
        weights = [coeff[j] / (1 << (top - exp[j])) for j in visible]
        numer = tuple(sum(w * values[j][d] for j, w in zip(visible, weights))
                      for d in (0, 1))
        block = (top, (*numer, sum(weights)))
        require(expand(block) == direct, "tile renormalization")
        shifted = merge(shifted, block)
    return raw, shifted


def orders(rank, shifted):
    p = len(shifted)
    cw = tuple((rank + h) % p for h in range(p))
    ccw = tuple((rank - h) % p for h in range(p))
    if p <= 4:
        return permutations(cw)
    braid = cw[1::2] + cw[::2]
    maxima = [-33 if m is None else m for m, _ in shifted]
    ascending = tuple(sorted(cw, key=maxima.__getitem__))
    return dict.fromkeys((cw, ccw, braid, braid[::-1], ascending, ascending[::-1]))


def verify_order(order, raw, shifted, largest, target, output):
    require(sorted(order) == list(range(len(raw))), "invalid shard permutation")
    x, y = ZERO, EMPTY
    top = None
    for shard in order:
        x = add(x, raw[shard])
        y = merge(y, shifted[shard])
        m = shifted[shard][0]
        if m is not None and (top is None or m > top):
            top = m
        require(y[0] == top, "prefix maximum")
        require(expand(y) == x, "prefix disagreement")
    require(y[0] == largest, "masked maximum")
    require(x == target and x[2] > 0, "dense numerator or partition")
    for s0, s1, z in (x, y[1]):
        require(z > 0 and (s0 / z, s1 / z) == output, "dense normalized output")


def reject(fn, *args):
    try:
        fn(*args)
    except Mismatch:
        return 1
    raise Mismatch("undetected mutation")


def verify_case(case, inject=False):
    require(case.keys() == {"layout", "p", "v", "a", "e", "rows"}, "record fields")
    layout, p, n = case["layout"], case["p"], len(case["v"])
    require(layout in LAYOUTS and type(p) is int and p > 0, "rank or layout")
    b, remainder = divmod(n, p)
    require(remainder == 0 and (p, b) in CASES, "shape")
    require(all(len(case[key]) == n for key in ("a", "e", "rows")), "row count")
    values = list(map(vector, case["v"]))
    owners = [chunks(layout, p, b, r) for r in range(p)]
    check_owners(owners, layout, p, b)
    tiles = [tile for shard in owners for tile in shard]
    counts = Counter(cases=1, queries=n, tiles=len(tiles) ** 2)
    for rank, queries in enumerate(owners):
        for q in queries:
            for k in tiles:
                if k[0] > q[-1]:
                    counts["pruned"] += 1
                elif k[-1] > q[0]:
                    counts["mixed"] += 1
            for i in q:
                coeff, exp = list(map(rational, case["a"][i])), case["e"][i]
                require(len(coeff) == len(exp) == n, "column count")
                require(all(a > 0 for a in coeff), "nonpositive coefficient")
                require(all(type(e) is int and -32 <= e <= 32 for e in exp), "exponent")
                row = case["rows"][i]
                require(row.keys() == {"s", "z", "o"}, "dense fields")
                target = (*vector(row["s"]), rational(row["z"]))
                output = vector(row["o"])
                raw, shifted = zip(*(shard_states(i, q[-1], s, coeff, exp, values)
                                     for s in owners))
                check_laws(raw, add, ZERO)
                check_laws(shifted, merge, EMPTY)
                for order in orders(rank, shifted):
                    verify_order(order, raw, shifted, max(exp[:i + 1]), target, output)
                    counts["orders"] += 1
                    counts["prefixes"] += p
                if inject:
                    # Damage each output component separately, then lose the local shard.
                    order = tuple(range(p))
                    largest = max(exp[:i + 1])
                    for c in range(5):
                        changed = list(target + output)
                        changed[c] += 1
                        counts["mutations_rejected"] += reject(
                            verify_order, order, raw, shifted, largest,
                            tuple(changed[:3]), tuple(changed[3:]))
                    damaged = list(shifted)
                    damaged[rank] = EMPTY
                    counts["mutations_rejected"] += reject(
                        verify_order, order, raw, damaged, largest, target, output)
    return counts


def mutations(sample):
    """Each fault must fail a mathematical or structural check without a digest."""
    killed = 0
    for field, path in (("v", (0, 0)), ("a", (0, 0)), ("rows", (0, "s", 1)),
                        ("rows", (0, "z")), ("rows", (0, "o", 0))):
        altered = deepcopy(sample)
        node = altered[field]
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = str(rational(node[path[-1]]) + 1)
        killed += reject(verify_case, altered)
    altered = deepcopy(sample)
    altered["e"][0][0] += 1 if altered["e"][0][0] < 32 else -1
    killed += reject(verify_case, altered)
    altered = deepcopy(sample)
    altered["a"][0][-1] = "0"  # A masked coefficient still has to be positive.
    killed += reject(verify_case, altered)
    altered = deepcopy(sample)
    row = altered["rows"][0]  # Scaling S and Z leaves the output intact.
    row["s"] = [str(2 * rational(x)) for x in row["s"]]
    row["z"] = str(2 * rational(row["z"]))
    killed += reject(verify_case, altered)
    for layout in LAYOUTS:
        swapped = [chunks(layout, 3, 4, r) for r in (1, 0, 2)]
        killed += reject(check_owners, swapped, layout, 3, 4)

    # This row sees a full shard, its diagonal and a future shard.
    raw = ((Q(8), Q(0), Q(4)), (Q(0), Q(-3), Q(1)), ZERO)
    shifted = ((2, (Q(2), Q(0), Q(1))), (0, raw[1]), EMPTY)
    order = (1, 2, 0)
    expected = (2, (Q(8), Q(-3), Q(5)), (Q(8, 5), Q(-3, 5)))
    verify_order(order, raw, shifted, *expected)
    killed += reject(verify_order, (1, 2), raw, shifted, *expected)
    killed += reject(verify_order, (1, 2, 1), raw, shifted, *expected)
    wrong_scale = ((1, shifted[0][1]), *shifted[1:])
    killed += reject(verify_order, order, raw, wrong_scale, *expected)
    wrong_max = ((3, (Q(1), Q(0), Q(1, 2))), *shifted[1:])
    killed += reject(verify_order, order, raw, wrong_max, *expected)
    for bad in ((0, 2, 2), (0, 1, 1)):  # Lost diagonal or leaked future.
        killed += reject(verify_order, order, tuple(raw[j] for j in bad),
                         tuple(shifted[j] for j in bad), *expected)
    return killed


def main():
    counts = Counter()
    pending = {(layout, p, b) for layout in LAYOUTS for p, b in CASES}
    for line in DATA.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        counts.update(verify_case(case, inject=True))
        key = (case["layout"], case["p"], len(case["v"]) // case["p"])
        require(key in pending, "duplicate case")
        pending.remove(key)
        if key == ("contiguous", 3, 4):
            counts["mutations_rejected"] += mutations(case)
    require(not pending, "missing case")
    print("attention", *(f"{k}={v}" for k, v in sorted(counts.items())), "residual=0")


if __name__ == "__main__":
    main()
