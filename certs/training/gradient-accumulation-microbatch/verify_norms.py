"""Reconstruct normalization domains, moments and affine derivatives from X."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt
from pathlib import Path


NORMS = ("layer", "group", "rms", "batch")
SPLITS = (1, 2, 4, 8)


def check(ok, context):
    if not ok:
        raise ValueError(context)


def vector(values):
    result = list(map(Q, values))
    check(len(values) == 4 and list(map(str, result)) == values, "noncanonical vector")
    return result


def moments(values, centered=True):
    center = sum(values) / len(values) if centered else Q()
    variance = sum((x - center)**2 for x in values) / len(values)
    return center, variance


def standardize(x, stats):
    center, variance = stats
    scale = Q(isqrt(variance.numerator), isqrt(variance.denominator))
    check(scale > 0 and scale**2 == variance, "positive rational root required")
    return (x - center) / scale


def columns(x):
    return [moments(col) for col in zip(*x, strict=True)]


def pooled(parts):
    # Combine sufficient statistics including the between-part term.
    n = sum(map(len, parts))
    result = []
    for stats in zip(*(columns(part) for part in parts), strict=True):
        mu = sum(len(p) * s[0] for p, s in zip(parts, stats)) / n
        var = sum(len(p) * (v + (u - mu)**2)
                  for p, (u, v) in zip(parts, stats)) / n
        result.append((mu, var))
    return result


def normalize(x, norm, shared=None):
    if norm == "batch":
        stats = shared if shared is not None else columns(x)
        return [[standardize(t, s) for t, s in zip(row, stats)] for row in x]
    width = 2 if norm == "group" else 4
    result = []
    for row in x:
        out = []
        for k in range(0, 4, width):
            group = row[k:k + width]
            stats = moments(group, centered=norm != "rms")
            out.extend(standardize(t, stats) for t in group)
        result.append(out)
    return result


def evaluate(parts, upstream, gamma, beta, norm, shared=None):
    y = []
    dg, db = [Q()] * 4, [Q()] * 4
    for block, dy in zip(parts, upstream, strict=True):
        unit = normalize(block, norm, shared)
        y.extend([[g*t + b for g, t, b in zip(gamma, row, beta)] for row in unit])
        for j in range(4):
            dg[j] += sum(u[j] * h[j] for u, h in zip(dy, unit, strict=True))
            db[j] += sum(u[j] for u in dy)
    return y, dg, db


def residual(a, b):
    return sum(abs(u - v) for u, v in zip(a, b, strict=True))


def verify(row):
    check(set(row) == {"case", "m", "norm", "x", "dy", "gamma", "beta",
                       "y", "dgamma", "dbeta"}, "schema")
    norm, m = row["norm"], row["m"]
    check(norm in NORMS and type(m) is int and m in SPLITS, "layout")
    x, dy = [list(map(vector, row[name])) for name in ("x", "dy")]
    gamma, beta = vector(row["gamma"]), vector(row["beta"])
    check(len(x) == len(dy) == 16 and all(gamma), "input")
    size = len(x) // m
    parts = [x[i:i + size] for i in range(0, len(x), size)]
    upstream = [dy[i:i + size] for i in range(0, len(dy), size)]
    y, dg, db = evaluate(parts, upstream, gamma, beta, norm)
    check(y == list(map(vector, row["y"])), "forward")
    check(dg == vector(row["dgamma"]), "scale gradient")
    check(db == vector(row["dbeta"]), "shift gradient")

    full = evaluate([x], [dy], gamma, beta, norm)
    out_gap = sum(residual(v, w) for v, w in zip(y, full[0], strict=True))
    grad_gap = residual(dg, full[1])
    check(db == full[2], "shift gradient must agree")
    if norm != "batch" or m == 1:
        check(out_gap == grad_gap == 0, "row-local residual")
    else:
        global_stats = columns(x)
        for block in parts:
            for (u, v), (mu, var) in zip(columns(block), global_stats):
                check(u != mu and v != var, "missing batch moment shift")
        check(out_gap > 0 and grad_gap > 0, "missing batch dependence")
        combined = pooled(parts)
        check(combined == global_stats, "pooled moments")
        check(evaluate(parts, upstream, gamma, beta, norm, combined) == full,
              "full-batch synchronization")
    return out_gap, grad_gap


def corrupt(row, key):
    target = row[key]
    if key == "x":
        # A small perturbation can leave two-feature GroupNorm unchanged.
        return [[str(-Q(a)), *rest] for a, *rest in target]
    if key in ("dy", "y"):
        return [[str(Q(target[0][0]) + 1), *target[0][1:]], *target[1:]]
    return [str(Q(target[0]) + 1), *target[1:]]


def main():
    seen, inputs, mutated = set(), {}, set()
    invariant = dependent = mutations = 0
    for line in (Path(__file__).parent / "data/norms.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        case, m, norm = row["case"], row["m"], row["norm"]
        key = (case, norm, m)
        check(key not in seen, "duplicate")
        seen.add(key)
        raw = [row[k] for k in ("x", "dy", "gamma", "beta")]
        check(inputs.setdefault(case, raw) == raw, "inconsistent probe")
        out_gap, grad_gap = verify(row)
        if m > 1:
            dependent += out_gap > 0 and grad_gap > 0
            invariant += out_gap == 0 and grad_gap == 0
        if (norm, m) not in mutated:
            for k in ("x", "dy", "gamma", "beta", "y", "dgamma", "dbeta"):
                try:
                    verify({**row, k: corrupt(row, k)})
                except ValueError:
                    mutations += 1
                else:
                    raise ValueError(f"accepted mutation of {k}")
            mutated.add((norm, m))
    check(inputs and seen == set(product(inputs, NORMS, SPLITS)), "coverage")

    # A control where local BatchNorm actually commutes with splitting.
    x = [[Q(1), Q(2), Q(3), Q(4)], [Q(-1), Q(-2), Q(-3), Q(-4)]]
    check(normalize(x * 2, "batch") == normalize(x, "batch") * 2, "repeated moments")
    print(f"norms PASS rows={len(seen)} tensors={len(inputs)} invariant={invariant} "
          f"batch_changed={dependent} synced={dependent} mutations={mutations}")


if __name__ == "__main__":
    main()
