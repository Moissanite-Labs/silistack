"""Replay the published two-dimensional witnesses from their data alone."""

import json
import struct
from fractions import Fraction as Q


def check(ok, claim):
    if not ok:
        raise ValueError(claim)


def numbers(obj):
    if type(obj) is dict:
        return {k: numbers(v) for k, v in obj.items()}
    if type(obj) is list:
        return [numbers(v) for v in obj]
    check(type(obj) in (str, int), "non-rational field")
    return Q(obj) if type(obj) is str else obj


def similarity(x, y):
    # In the plane, squared dot plus squared determinant is the product of norms squared.
    a, b = x
    c, d = y
    dot, det = a*c + b*d, a*d - b*c
    magnitude = 1 - Q(det**2, dot**2 + det**2)
    return -magnitude if dot < 0 else magnitude


def ranked(xs, r):
    # Scan all edges globally, taking only the first occurrence of each source.
    candidates = [(-similarity(x, y), i, j) for i, x in enumerate(xs) if i % 2 == 0
                  for j, y in enumerate(xs) if j % 2]
    order = {}
    for _, i, j in sorted(candidates):
        order.setdefault(i, j)
    return [[i, order[i]] for i in list(order)[:r]]


def distance(x, y):
    return (x[0] - y[0])**2 + (x[1] - y[1])**2


def mean(xs):
    return [Q(sum(column), len(xs)) for column in zip(*xs)]


def replay(trace, schedule, final_error):
    raw = xs = trace["input"]
    n = len(raw)
    groups = [[i] for i in range(n)]
    layers = trace["layers"]
    check([row["r"] for row in layers] == schedule, "schedule")
    for row in layers:
        m, r = len(xs), row["r"]
        check(0 <= r <= m // 2 and row["split"] == [len(xs[::2]), len(xs[1::2])], "split")
        edges = ranked(xs, r)
        check(row["edges"] == edges, "edge order")
        check(row["signed_squared_cosines"] == [similarity(xs[i], xs[j]) for i, j in edges], "scores")
        for i, j in edges:
            groups[j].extend(groups[i])
            groups[i] = []
        groups = [sorted(g) for g in groups if g]
        xs = [mean([raw[k] for k in g]) for g in groups]
        check(row["members"] == groups and row["centres"] == xs, "raw reconstruction")
        check(row["count"] == len(groups) == m - r and row["sizes"] == list(map(len, groups)), "sizes")
        check(sum(row["sizes"]) == n and row["moment"] == list(map(sum, zip(*raw))), "conservation")
        # Within-group SSE is the sum over unordered pairs divided by group size.
        sse = sum(Q(distance(raw[i], raw[j]), len(g)) for g in groups for i in g for j in g if i < j)
        check(row["squared_error"] == sse, "pairwise error")
        check(row["step_ratio"] == Q(len(xs), m)**2 and row["ratio_to_start"] == Q(len(xs), n)**2, "cost")
    total = sum(row["ratio_to_start"] for row in layers)
    check(trace["summed_cost_ratio"] * len(layers) == total, "total cost")
    check(layers[-1]["squared_error"] == final_error, "final error")
    return xs


def distribution(row, values, mass):
    total = sum(mass)
    check(row["mass"] == mass and row["normaliser"] == total and min(mass) > 0, "mass")
    probs = row["probabilities"]
    check([p * total for p in probs] == mass, "normalisation")
    output = [sum(p * x for p, x in zip(probs, column)) for column in zip(*values)]
    check(row["output"] == output and row["numerator"] == [x * total for x in output], "attention")
    return output


def attention(data):
    xs, sizes = data["values"], data["sizes"]
    check(data["pair"] == [0, 2] and xs[0] == xs[2] and sizes == [2, 1, 3, 2], "identical pair")
    check(len(data["queries"]) == 2 and list(map(len, xs)) == [2]*4, "attention shape")
    for query in data["queries"]:
        a, b, c, d = query["exp"]
        check(a == c, "identical logits")
        before = distribution(query["before"], xs, [2*a, b, 3*c, 2*d])
        after = distribution(query["after"], xs[1:], [b, 5*c, 2*d])
        check(before == after, "proportional identity")
    example = data["unit_example"]
    values, weighted = example["values"], example["weighted"]
    check(values == [[1], [1], [0]] and example["sizes"] == weighted["exp"] == [1]*3, "unit inputs")
    p = distribution(weighted["before"], values, [1]*3)
    q = distribution(weighted["after"], values[1:], [2, 1])
    u = distribution(example["unweighted"], values[1:], [1, 1])
    check(p == q and p[0] - u[0] == example["loss"] == Q(1, 6), "unweighted bias")


def binary(row, xs, fmt):
    # A format conversion proposes the encoding. Exact distances to both neighbours
    # certify the choice even if an intermediate conversion incurred double rounding.
    def rnd(q):
        packed = struct.pack(fmt, q)
        bits = int.from_bytes(packed, "little")

        def decode(k):
            return Q.from_float(struct.unpack(fmt, k.to_bytes(len(packed), "little"))[0])

        winner = min(range(bits - 1, bits + 2), key=lambda k: (abs(q - decode(k)), k % 2))
        check(bits == winner, "nearest even")
        return decode(bits)

    def inner(x, y):
        return rnd(rnd(x[0]*y[0]) + rnd(x[1]*y[1]))

    check(len(row["trace"]) == 2 and row["selected"] == [2, 1], "rounded edge")
    check(all(c > 0 and rnd(c) == c for x in xs for c in x), "exact coordinates")
    y = xs[1]
    final = [int.from_bytes(struct.pack(fmt, rnd(similarity(x, y))), "little") for x in xs[::2]]
    check(row["final_only_bits"] == final and final[0] == final[1], "final rounding tie")
    for x, edge in zip(xs[::2], row["trace"]):
        t = inner(x, y)
        n, d = rnd(t**2), rnd(inner(x, x) * inner(y, y))
        score = rnd(n / d)
        check([edge["dot"], edge["numerator"], edge["denominator"]] == [t, n, d], "rounded terms")
        check(edge["score"] == score and edge["bits"] == int.from_bytes(struct.pack(fmt, score), "little"), "bits")
    check(row["trace"][0]["score"] < row["trace"][1]["score"], "strict reversal")


def verify(merging, rounding):
    m = numbers(merging)
    replay(m["shared_target"], [2, 1, 1], 0)
    replay(m["negative_cosine"], [1], 4)
    check(m["shared_target"]["layers"][0]["edges"] == [[0, 1], [2, 1]], "shared target")
    check(m["negative_cosine"]["layers"][0]["signed_squared_cosines"] == [Q(-1, 5)], "signed rank")
    s = m["schedules"]
    first = replay(s["early"], [2, 1], Q(11, 6))
    second = replay(s["late"], [1, 2], 3)
    check(s["early"]["input"] == s["late"]["input"] and sorted(first) != sorted(second), "regrouping")
    check(s["fully_merged"] == mean(s["early"]["input"]), "global centroid")
    attention(m["attention"])
    v = m["variance"]
    x, y = v["vectors"]
    a, b = v["sizes"]
    check((a, b) == (2, 3) and len(x) == len(y) == 2, "variance inputs")
    centre = mean([x]*a + [y]*b)
    cost = a * distance(centre, x) + b * distance(centre, y)
    check(v["centre"] == centre and cost == v["squared_error"] == v["pair_formula"] == Q(100, 3), "variance")
    check(v["prune_to_second"] == a * distance(x, y) == Q(500, 9), "pruning")
    for name, alt in (("blindness", [0, 2]), ("greedy", [2, 1])):
        case = m[name]
        xs = case["vectors"]
        check(len(xs) == 3, "obstruction size")
        check(ranked(xs, 1) == [case["edge"]] == [[0, 1]] and case["alternative"] == alt, "obstruction")
        check(2 * case["error"] == distance(xs[0], xs[1]), "greedy error")
        check(2 * case["alternative_error"] == distance(xs[alt[0]], xs[alt[1]]), "alternative error")
        errors = case["error"], case["alternative_error"]
        check(errors == ((1, 0) if name == "blindness" else (Q(81, 2), Q(1, 2))), name)
    check(rounding["rounding"] == "nearest, ties to even after each product, sum and division", "policy")
    r = numbers({k: v for k, v in rounding.items() if k != "rounding"})
    xs = r["vectors"]
    check(r["r"] == 1 and r["edges"] == [[0, 1], [2, 1]] and len(xs) == 3, "candidates")
    scores = [similarity(x, xs[1]) for x in xs[::2]]
    check(r["exact"]["scores"] == scores and scores[0] > scores[1] and r["exact"]["selected"] == [0, 1], "exact")
    binary(r["binary16"], xs, "<e")
    binary(r["binary32"], xs, "<f")


if __name__ == "__main__":
    with open("certificates/merging.json", encoding="utf-8") as left, \
         open("certificates/rounding.json", encoding="utf-8") as right:
        verify(json.load(left), json.load(right))
    print("Independent certificate replay PASS")
