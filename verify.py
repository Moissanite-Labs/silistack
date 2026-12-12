"""Check the mathematical witnesses directly, independently of byte regeneration."""

from fractions import Fraction as Q
from itertools import accumulate, permutations
import json
from math import prod
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
verify_rounding = runpy.run_path(str(ROOT / "rounding.py"))["verify"]


def require(condition, claim):
    if not condition:
        raise ValueError(claim)


def reject_number(token):
    raise ValueError(f"non-integer JSON number {token}")


def unique_object(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate object key")
    return dict(pairs)


def decode(line):
    row = json.loads(line, parse_float=reject_number, parse_constant=reject_number,
                     object_pairs_hook=unique_object)
    require(type(row) is dict, "record type")
    pending = [row]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        else:
            require(type(value) in (int, str), "expected an integer or string")
    return row


def read(name):
    lines = (ROOT / "data" / (name + ".jsonl")).read_bytes().splitlines()
    return [decode(line) for line in lines]


def simplex(w):
    require(w and all(type(x) is int and x >= 0 for x in w)
            and w == sorted(w, reverse=True) and w[0] > 0, "ordered masses")
    total = sum(w)
    return [Q(x, total) for x in w]


def crossing(xs, p, m):
    require(0 < p <= 1 and 1 <= m <= len(xs), "non-empty prefix")
    require(sum(xs[:m-1]) < p <= sum(xs[:m]), "first crossing")


def relative(xs, tau, h):
    require(0 < tau <= 1 and 1 <= h <= len(xs), "non-empty relative support")
    require(xs[h-1] / xs[0] >= tau, "inclusive relative cutoff")
    require(h == len(xs) or xs[h] / xs[0] < tau, "maximal relative support")


def entropy(xs, scale):
    # exp(scale * H), computed as a product of reciprocal probabilities.
    require(all((scale * x).denominator == 1 for x in xs), "entropy scale")
    return prod((1 / x)**int(scale * x) for x in xs if x)


def top_filters(row, xs):
    k = row["k"]
    require(1 <= k <= len(xs), "Top-k length")
    require(row["top_k"] == [str(x / sum(xs[:k])) for x in xs[:k]], "Top-k law")
    crossing(xs, Q(row["p"]), row["nucleus"])


def min_filter(row, xs):
    relative(xs, Q(row["tau"]), row["min_p"])


def ordered_filters(row, xs):
    k, p = row["k"], Q(row["p"])
    a, b = row["k_then_p"], row["p_then_k"]
    crossing(xs[:k], p * sum(xs[:k]), a)
    require(b == min(k, row["nucleus"]) and a <= b, "composition order")


def renormalisation(row, xs):
    m, z, p = row["nucleus"], Q(row["mass"]), Q(row["p"])
    ys = map_law(row)
    require(len(ys) == len(xs) and z == sum(xs[:m]) and sum(ys) == 1, "retained mass")
    for i, (x, y) in enumerate(zip(xs, ys)):
        require(y * z == (x if i < m else 0), "conditional law")
        if i < m and z < 1:
            require(y > x, "strict probability increase")
    tv = Q(row["tv"])
    require(tv == sum(max(0, a - b) for a, b in zip(xs, ys)), "variation")
    require(tv == 1 - z <= 1 - p, "variation bound")


def contraction(row, xs):
    w, m = row["weights"], row["nucleus"]
    a, b = sum(w), sum(w[:m])
    before, after = map(Q, row["entropy_powers"])
    require(before == entropy(xs, a) and after == entropy(map_law(row), b),
            "entropy powers")
    if a > b:
        require(before**b > after**a, "strict contraction")
    else:
        require(before == after, "zero tail")
    require((after == 1) == (m == 1) == (Q(row["p"]) <= xs[0]), "greedy limit")
    if row["k"] == 1:
        require(row["top_k"] == ["1"], "greedy Top-k")


def map_law(row):
    return list(map(Q, row["law"]))


def grid(xs, draws):
    size = len(draws)
    edges = [Q(0), *accumulate(xs)]
    for j, i in enumerate(draws):
        require(0 <= i < len(xs) and edges[i] <= Q(j, size) < edges[i+1],
                "half-open categorical interval")
    return [Q(draws.count(i), size) for i in range(len(xs))]


def aligned_grid(row, xs):
    draws = row["draws"]
    require(len(draws) == sum(row["weights"][:row["nucleus"]]), "aligned grid size")
    ys = map_law(row)
    require(len(xs) == len(ys) and grid(ys, draws) == ys, "exact frequencies")


FILTER_TESTS = (top_filters, min_filter, ordered_filters, renormalisation,
                contraction, aligned_grid)


def check_filter(row):
    w = row["weights"]
    xs = simplex(w)
    require(sum(w) == 8 and len(w) <= 6, "simplex coverage")
    r = 16 * Q(row["p"])
    require(r.denominator == 1 and 1 <= r <= 16 and 16 * Q(row["tau"]) == 17 - r
            and row["k"] == 1 + (r - 1) % len(w), "filter parameters")
    for test in FILTER_TESTS:
        test(row, xs)


def flat_law(row):
    n, p, m = row["size"], Q(row["p"]), row["nucleus"]
    require(n >= 1 and 0 < p <= 1 and m - 1 < p * n <= m, "uniform ceiling")
    require(row["min_p"] == n, "uniform relative support")


def typical_order(xs, total, p, result):
    factor = entropy(xs, total)
    order = result["order"]
    require(sorted(order) == [i for i, x in enumerate(xs) if x], "positive vocabulary")
    scores = []
    for i in order:
        ratio = xs[i]**total * factor
        scores.append(max(ratio, 1 / ratio))
    require(list(map(str, scores)) == result["scores"], "typical scores")
    keys = list(zip(scores, order))
    require(keys == sorted(keys), "stable typical order")
    support = result["support"]
    require(support == order[:len(support)], "typical prefix")
    crossing([xs[i] for i in order], p, len(support))


def cooling(row):
    base, steps = simplex(row["base"]), row["steps"]
    require([s["beta"] for s in steps] == [1, 2, 3], "inverse temperatures")
    previous = None
    for step in steps:
        beta = step["beta"]
        ys = map_law(step)
        require(len(ys) == len(base) and sum(ys) == 1 and ys[0] > 0, "temperature law")
        require(all(y / ys[0] == (x / base[0])**beta for x, y in zip(base, ys)),
                "power ratios")
        scale = sum(x**beta for x in row["base"])
        power = entropy(ys, scale)
        require(str(power) == step["entropy_power"], "temperature entropy")
        m, h = step["nucleus"], step["min_p"]
        crossing(ys, Q(3, 4), m)
        relative(ys, Q(1, 2), h)
        typical_order(ys, scale, Q(1, 2), step["typical"])
        if previous:
            old, old_power, old_scale, old_m, old_h = previous
            require(all(a >= b for a, b in zip(accumulate(ys), accumulate(old))),
                    "ordered prefix masses")
            require(m <= old_m and h <= old_h, "support monotonicity")
            if len(set(base) - {0}) > 1:
                require(power**old_scale < old_power**scale, "cooling contracts entropy")
            else:
                require(ys == old, "flat temperature law")
        previous = ys, power, scale, m, h


def splitting(row):
    first, second = row["weights"]
    require(first == [12, 8, 4, 4] and second == first[:2] + [2]*4, "uniform split")
    rejected = row["case"] == "rejected_tail"
    tau, p = Q(row["tau"]), Q(row["p"])
    require(tau == Q(1, 2 if rejected else 3) and p == Q(13, 14), "split parameters")
    for i, w in enumerate((first, second)):
        xs = simplex(w)
        relative(xs, tau, row["min_p"][i])
        relative([7*x for x in xs], tau, row["scaled_min_p"][i])
        m = row["nucleus"][i]
        crossing(xs, p, m)
        z = Q(row["mass"][i])
        require(z == sum(xs[:m]) and Q(row["head"][i]) * z == xs[0], "split law")
    require(row["min_p"] == row["scaled_min_p"] == ([2, 2] if rejected else [4, 2]),
            "relative cutoff under splitting and scaling")
    require(row["nucleus"] == [4, 5] and row["mass"] == ["1", "13/14"]
            and row["head"] == ["3/7", "6/13"], "nucleus split sensitivity")


def symmetry(row):
    w, outcomes = row["weights"], row["outcomes"]
    xs = simplex(w)
    require(len(w) == 4 and len(outcomes) == 24, "tie family")
    if row["case"] == "top_k_tie":
        m = row["k"]
        require(m == 1, "greedy tie")
    else:
        m = 2
        crossing(xs, Q(row["p"]), m)
    require(xs[m-1] == xs[m] > 0, "straddling tie")
    group = [x if x >= xs[m-1] else 0 for x in xs]
    closed = [x / sum(group) for x in group]
    seen = set()
    for perm, outcome in zip(permutations(range(4)), outcomes):
        require(list(perm) == outcome["permutation"], "permutation coverage")
        # Count strictly better tokens and equal tokens earlier in the permutation.
        expected = []
        for i, x in enumerate(xs):
            rank = sum(y > x for y in xs) + sum(xs[j] == x for j in perm[:perm.index(i)])
            expected.append(x / sum(xs[:m]) if rank < m else Q(0))
        require(list(map(Q, outcome["naive"])) == expected, "index-order truncation")
        require(list(map(Q, outcome["group"])) == closed, "tie closure law")
        seen.add(tuple(expected))
    require(len(seen) == 2, "labelled obstruction")


def check_case(row):
    case = row["case"]
    if case in ("rejected_tail", "retained_tail"):
        splitting(row)
    elif case in ("top_k_tie", "top_p_tie"):
        symmetry(row)
    elif case == "composition":
        xs = simplex(row["weights"])
        k, p = row["k"], Q(row["p"])
        a, b = row["k_then_p"], row["p_then_k"]
        require(1 <= k < len(xs) and len(a) < len(b) <= k, "strict composition")
        crossing(xs[:k], p * sum(xs[:k]), len(a))
        crossing(xs, p, len(b))
        for values in (a, b):
            prefix = xs[:len(values)]
            require(list(map(Q, values)) == [x / sum(prefix) for x in prefix], "composed law")
    elif case == "typical":
        xs = simplex(row["weights"])
        require(xs == [Q(1, 2), Q(3, 10), Q(1, 5)] and Q(row["p"]) == Q(1, 2),
                "typical example")
        require(row["nucleus"] == [0] and row["typical"] == [1, 0], "distinct filters")
        scores = [x**10 * entropy(xs, 10) for x in xs]
        distances = [max(s, 1 / s) for s in scores]
        require(distances[1] < distances[0] < distances[2], "middle token first")
        crossing([xs[1], xs[0], xs[2]], Q(row["p"]), 2)
        crossing(xs, Q(row["p"]), 1)
    elif case == "unaligned":
        xs = simplex(row["weights"])
        require(row["grid"] == len(row["draws"]) == 2, "unaligned grid size")
        require(grid(xs, row["draws"]) != xs, "unaligned grid bias")
    else:
        raise ValueError("unknown counterexample")


def main():
    rows = read("filters")
    for row in rows:
        check_filter(row)
    keys = {(tuple(r["weights"]), Q(r["p"])) for r in rows}
    # There are 1, 5, 10, 15, 18 and 20 partitions of 8 into at most 1..6 parts.
    require(len(keys) == len(rows) == 69 * 16, "complete filter sweep")
    flats = read("uniform")
    for row in flats:
        flat_law(row)
    sizes = (1, 2, 3, 7, 16, 31, 128, 1024, 65537)
    levels = ("1/65537", "1/3", "1/2", "9/10", "1")
    require([(r["size"], r["p"]) for r in flats] == [(v, p) for v in sizes for p in levels],
            "flat family coverage")
    temperatures = read("temperature")
    for row in temperatures:
        cooling(row)
    require([r["base"] for r in temperatures] == [
        [5, 3, 2], [4, 2, 2, 1], [3, 2, 1, 0], [2, 1, 1],
        [3, 3, 1, 0], [1, 1, 1, 1], [1, 0], [1]], "temperature coverage")
    cases = read("obstructions")
    require([r["case"] for r in cases] == ["composition", "rejected_tail", "retained_tail",
            "top_k_tie", "top_p_tie", "typical", "unaligned"], "counterexample coverage")
    for row in cases:
        check_case(row)
    rounded, = read("rounding")
    verify_rounding(rounded)
    theorems = FILTER_TESTS + (flat_law, cooling, typical_order, splitting, symmetry)
    print(f"verified {len(theorems)} theorems, {len(cases) + 2} counterexamples, "
          f"{len(rows)} filter cases, {len(flats)} uniform cases, "
          f"{len(temperatures)} temperature families, both binary32 flips")


if __name__ == "__main__":
    main()
