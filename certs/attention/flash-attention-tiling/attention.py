"""Generate inputs and check three independent implementations of attention."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product

import decode
import dense
import online


SIZES = (1, 2, 3, 4, 8)


def records():
    for n, base in ((1, "2"), (4, "3/2"), (5, "2"), (9, "5/4"),
                    (11, "3/2"), (13, "2")):
        q = [[(i * i + i * (t + 1) + 2 * t + n) % 7 - 3 for t in range(4)]
             for i in range(n)]
        k = [[(3 * j + (j + 1) * t * t + n * t) % 5 - 2 for t in range(4)]
             for j in range(n)]
        v = [[F((-1) ** (j + t) * (j + 3 * t + 1), j + t + 2)
              for t in range(3)] + [F(-2, 3)] for j in range(n)]
        offsets = [(-1) ** i * (37 + i * i) for i in range(n)]
        for causal in (False, True):
            reference = dense.materialize(q, k, v, F(base), [0] * n, causal)
            yield dict(base=base, causal=causal, q=q, k=k, offsets=offsets,
                       v=[list(map(str, row)) for row in v],
                       rows=[dict(m=r.maximum, mass=str(r.mass),
                                  moments=list(map(str, r.moments)),
                                  output=list(map(str, r.output))) for r in reference])


def ends(n, step):
    return (*range(step, n, step), n)


def partitions(n):
    for mask in range(1 << (n - 1)):
        yield tuple(i for i in range(1, n) if mask & (1 << (i - 1))) + (n,)


def trees(leaves):
    """A serial fold in each direction, balanced binary, ternary and reordered."""
    def balanced(items, fan):
        if len(items) == 1:
            return items[0]
        count = min(fan, len(items))
        return tuple(balanced(items[i * len(items) // count:
                                    (i + 1) * len(items) // count], fan)
                     for i in range(count))

    left = leaves[0]
    right = leaves[-1]
    for i in range(1, len(leaves)):
        left = (left, leaves[i])
        right = (leaves[-i - 1], right)
    choices = (left, right, balanced(leaves, 2), balanced(leaves, 3),
               balanced(leaves[::2] + leaves[1::2], 3),
               leaves if len(leaves) > 1 else leaves[0])
    return tuple(dict.fromkeys(choices))


@lru_cache(maxsize=None)
def all_trees(leaves):
    """Enumerate all ordered parenthesizations with no unary nodes."""
    if len(leaves) == 1:
        return leaves
    result = []
    for stops in partitions(len(leaves)):
        if len(stops) == 1:
            continue
        groups = [all_trees(leaves[a:b]) for a, b in zip((0, *stops), stops)]
        result.extend(product(*groups))
    return tuple(result)


def equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context} mismatch: {actual!r} != {expected!r}")


def affine(row):
    return tuple(2 * x - F(3, 5) * row[t - 1] + t - F(1, 7)
                 for t, x in enumerate(row))


def check_dense(ref, v, causal, base, offsets, stored):
    expected = []
    for i, (row, claim) in enumerate(zip(ref, stored, strict=True)):
        limit = i + 1 if causal else len(v)
        equal(sum(row.probabilities), 1, "probability mass")
        for j, x in enumerate(row.probabilities):
            equal(x > 0 if j < limit else x == 0, True, "support")
        for x, col in zip(row.output, zip(*v[:limit], strict=True), strict=True):
            equal(min(col) <= x <= max(col), True, "convex bounds")
        equal(row.maximum, claim["m"] + offsets[i], "maximum")
        equal(row.mass, F(claim["mass"]) * base ** offsets[i], "shifted mass")
        equal(row.moments, tuple(F(x) * base ** offsets[i] for x in claim["moments"]),
              "shifted moments")
        equal(row.output, tuple(map(F, claim["output"])), "shifted output")
        scale = base ** (-row.maximum)
        expected.append((row.maximum, row.mass * scale,
                         tuple(a * scale for a in row.moments), row.output))
    return expected


def check_case(case, counts):
    q, k, base = case["q"], case["k"], F(case["base"])
    n, causal = len(q), case["causal"]
    v = [list(map(F, row)) for row in case["v"]]
    irregular = tuple(i for i in range(1, n) if i % 4 in (0, 1)) + (n,)
    grids = [(ends(n, r), ends(n, c)) for r in SIZES for c in SIZES]
    grids.append((irregular, irregular))
    if n == 5:
        grids.extend(product(partitions(n), repeat=2))
    grids = tuple(dict.fromkeys(grids))
    for shifts in ([0] * n, case["offsets"]):
        ref = dense.materialize(q, k, v, base, shifts, causal)
        expected = check_dense(ref, v, causal, base, shifts, case["rows"])
        counts["dense_rows"] += n
        for rows, cols in grids:
            result = list(online.stream(q, k, v, base, shifts, causal, rows, cols))
            equal(result, expected, f"online n={n} rows={rows} cols={cols}")
            counts["grids"] += 1
        transformed = online.stream(q, k, list(map(affine, v)), base, shifts,
                                    causal, irregular, ends(n, 3))
        for actual, row in zip(transformed, ref, strict=True):
            equal(actual[-1], affine(row.output), "affine value map")
            counts["affine_rows"] += 1

        splits = dict.fromkeys([*(ends(n, size) for size in SIZES), irregular])
        if n == 5:
            splits.update(dict.fromkeys(partitions(n)))
        for stops in splits:
            leaves = tuple(range(len(stops)))
            plans = trees(leaves)
            if n == 5:
                plans = all_trees(leaves)
                if len(leaves) == 4:
                    plans = tuple(plan for perm in permutations(leaves)
                                  for plan in all_trees(perm))
            for i, query in enumerate(q):
                states = decode.partials(query, k, v, base, shifts[i],
                                         i + 1 if causal else n, stops[:-1])
                for tree in plans:
                    equal(decode.evaluate(states, tree, base), expected[i],
                          f"decode n={n} row={i} splits={stops} tree={tree}")
                    counts["tree_rows"] += 1


def integer_base_test():
    # With plain integer ** and /, a negative score could silently give a float.
    q, k, v = [[1], [1]], [[-1], [0]], [[1], [0]]
    args = (q, k, v, 2, [0, 0], False)
    target = (F(1, 3),)
    for row in dense.materialize(*args):
        equal(row.output, target, "integer base dense")
    for state in online.stream(*args, iter((1, 2)), iter((1, 2))):
        equal(state[3], target, "integer base online")
    for cuts, tree in (([], 0), ([1], (1, 0))):
        states = decode.partials(q[0], k, v, 2, 0, 2, cuts)
        equal(decode.evaluate(states, tree, 2)[3], target, "integer base decode")


def verify(rows):
    integer_base_test()
    equal([len(all_trees(tuple(range(n)))) for n in range(1, 6)],
          [1, 1, 3, 11, 45], "ordered tree counts")
    counts = dict(dense_rows=0, grids=0, affine_rows=0, tree_rows=0)
    for case in rows:
        check_case(case, counts)
    return counts
