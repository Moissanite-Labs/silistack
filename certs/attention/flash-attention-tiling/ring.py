"""Exact causal pair counts and a synchronous ring with co-located Q and KV."""

import json
from copy import deepcopy
from fractions import Fraction
from itertools import zip_longest
from math import gcd

# (ranks, length of one folded chunk, exponential base)
CASES = (
    (1, 1, "2"), (1, 3, "3/2"), (2, 1, "3/2"), (2, 3, "2"),
    (3, 1, "2"), (3, 2, "3/2"), (3, 5, "2"), (4, 3, "3/2"),
    (5, 2, "2"), (7, 3, "3/2"), (8, 4, "2"), (9, 1, "3/2"),
    (16, 1, "2"),
)


def _contiguous(p, m):
    """Closed form for p ranks with m consecutive tokens apiece."""
    work = [m * (2 * r * m + m + 1) // 2 for r in range(p)]
    peak = (2 * p - 1) * m + 1
    # At hop h rank r sees owner (r-h) mod p. Wrapped owners are future keys.
    hops = [[m * (m + 1) // 2] + [m * m] * r + [0] * (p - r - 1)
            for r in range(p)]
    half = p * (p - 1) // 2
    return {
        "work": work, "hops": hops,
        "peak_mean": str(Fraction(peak, p * m + 1)),
        "peak_min": str(Fraction(peak, m + 1)),
        "blocks": {"full": half, "diagonal": p, "skipped": half},
    }


def _folded(p, c):
    """Closed form for p ranks with two reflected chunks of c tokens each."""
    work = c * (2 * p * c + 1)
    remote = 2 * c * c
    half = p * (2 * p - 1)
    return {
        "work": [work] * p,
        "hops": [[remote + c] + [remote] * (p - 1) for _ in range(p)],
        "peak_mean": "1", "peak_min": "1",
        "blocks": {"full": half, "diagonal": 2 * p, "skipped": half},
    }


def _dense(q, k, v, base):
    """Materialize a square table with zero weight strictly above the diagonal."""
    table = [
        [base ** sum(x * y for x, y in zip(query, key, strict=True)) if j <= i else Fraction(0)
         for j, key in enumerate(k)]
        for i, query in enumerate(q)
    ]
    columns = list(zip(*v, strict=True))
    return [[str(sum(w * x for w, x in zip(row, col, strict=True)) / sum(row)) for col in columns]
            for row in table]


def records():
    """Generate the reference from dense Fraction arithmetic and closed forms."""
    for p, c, base in CASES:
        n = 2 * p * c
        q = [[i % 5 - 2, (3 * i + p) % 7 - 3] for i in range(n)]
        k = [[(2 * i + c) % 7 - 3, i % 3 - 1] for i in range(n)]
        v = [[(-1) ** i * (i + 1), (i * i + 1) % 13 - 6] for i in range(n)]
        yield {
            "ranks": p, "chunk": c, "base": base, "q": q, "k": k, "v": v,
            "output": _dense(q, k, v, Fraction(base)),
            "contiguous": _contiguous(p, 2 * c), "folded": _folded(p, c),
        }


def _layout(p, c, folded):
    if folded:
        chunks = [range(j * c, (j + 1) * c) for j in range(2 * p)]
        return [(chunks[r], chunks[-1 - r]) for r in range(p)]
    return [(range(start, start + 2 * c),) for start in range(0, 2 * p * c, 2 * c)]


def _visit(row, i, keys, powers, states, seen):
    """Stream one nonempty block row, tracking every key by its global bit."""
    a, b = row["q"][i]
    scores = [a * row["k"][j][0] + b * row["k"][j][1] for j in keys]
    top = max(scores)
    if states[i] is None:
        mass = x = y = Fraction(0)
    else:
        previous, mass, x, y = states[i]
        top = max(top, previous)
        factor = powers[previous - top]
        mass, x, y = factor * mass, factor * x, factor * y

    for j, score in zip(keys, scores, strict=True):
        bit = 1 << j
        if seen[i] & bit:
            raise ValueError("ring repeated a pair")
        seen[i] |= bit
        w = powers[score - top]
        mass += w
        x += w * row["v"][j][0]
        y += w * row["v"][j][1]
    states[i] = top, mass, x, y


def _circulate(row, layout, step=1):
    """Move KV owners by a fixed stride per hop. Count only pairs actually scored."""
    n, p = len(row["q"]), len(layout)
    base = Fraction(row["base"])
    # The two score terms have absolute bounds 6 and 3 in these fixtures.
    powers = {e: base ** e for e in range(-18, 1)}
    seen = [0] * n
    states = [None] * n
    hops = [[] for _ in layout]
    blocks = {"full": 0, "diagonal": 0, "skipped": 0}
    owners = list(range(p))
    for _ in range(p):
        for r, owner in enumerate(owners):
            count = 0
            for queries in layout[r]:
                for keys in layout[owner]:
                    if keys.start >= queries.stop:
                        blocks["skipped"] += 1
                        continue
                    full = keys.stop <= queries.start
                    blocks["full" if full else "diagonal"] += 1
                    for i in queries:
                        valid = keys if full else range(keys.start, i + 1)
                        _visit(row, i, valid, powers, states, seen)
                        count += len(valid)
            hops[r].append(count)
        owners = owners[-step:] + owners[:-step]

    if any(bits != (1 << (i + 1)) - 1 for i, bits in enumerate(seen)):
        raise ValueError("ring does not cover the causal triangle")
    work = list(map(sum, hops))
    if sum(work) != n * (n + 1) // 2:
        raise ValueError("incorrect total work")
    output = [[str(x / mass), str(y / mass)] for _, mass, x, y in states]
    return output, {
        "work": work, "hops": hops, "blocks": blocks,
        "peak_mean": str(Fraction(max(work) * p, sum(work))),
        "peak_min": str(Fraction(max(work), min(work))),
    }


def _check(row, expected):
    # Canonical serialization also distinguishes booleans and floats from ints.
    if json.dumps(row, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError("ring record disagrees with the dense reference or work formulas")
    p = row["ranks"]
    for name in ("contiguous", "folded"):
        layout = _layout(p, row["chunk"], name == "folded")
        for step in range(1, p + 1):
            if gcd(step, p) != 1:
                continue
            output, measured = _circulate(row, layout, step)
            # Stride d visits the owner of the original hop (h*d) mod p.
            hops = [[costs[h * step % p] for h in range(p)] for costs in row[name]["hops"]]
            if measured != {**row[name], "hops": hops} or output != row["output"]:
                raise ValueError(f"incorrect {name} work or causal output at stride {step}")


def verify(rows):
    """Compare the data to both independent paths, including every output entry."""
    for row, expected in zip_longest(rows, records()):
        if row is None or expected is None:
            raise ValueError("missing or extra ring record")
        _check(row, expected)


def self_test():
    """Exercise finite-size formulas, corrupt records and break the ring schedule."""
    for p in range(1, 17):
        for m in range(1, 17):
            counts = [sum(range(r * m + 1, (r + 1) * m + 1)) for r in range(p)]
            closed = _contiguous(p, m)
            if (counts != closed["work"]
                    or Fraction(closed["peak_mean"]) != Fraction(p * max(counts), sum(counts))
                    or Fraction(closed["peak_min"]) != Fraction(max(counts), min(counts))):
                raise ValueError("finite contiguous work formula failed")
            if m % 2 == 0:
                paired = [sum(i + 1 for part in rank for i in part)
                          for rank in _layout(p, m // 2, True)]
                if paired != _folded(p, m // 2)["work"]:
                    raise ValueError("folded work formula failed")

    expected = next(row for row in records() if row["ranks"] == 3 and row["chunk"] == 2)
    mutations = [
        (("output", 1, 0), "0"),
        (("folded", "hops", 0, 1), 0),
        (("folded", "work", 2), 25),
        (("contiguous", "blocks", "skipped"), 0),
        (("contiguous", "peak_mean"), "5/3"),
        (("contiguous", "peak_min"), "5"),
        (("v", 0, 0), True),
    ]
    for path, replacement in mutations:
        bad = deepcopy(expected)
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = replacement
        try:
            _check(bad, expected)
        except ValueError:
            continue
        raise ValueError(f"ring corruption survived at {path}")

    layout = _layout(3, 2, True)
    # A stalled rotation repeats pairs. A lost chunk leaves missing pairs.
    for groups, step in ((layout, 0), ([layout[0][:1], *layout[1:]], 1)):
        try:
            _circulate(expected, groups, step)
        except ValueError:
            continue
        raise ValueError("broken ring schedule survived")
    return len(mutations) + 2
