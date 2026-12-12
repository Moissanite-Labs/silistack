"""Reconstruct the full certificate stream without importing the producer."""

import hashlib
import json
from collections import Counter
from fractions import Fraction as F
from itertools import product, zip_longest
from math import prod
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


class Invalid(ValueError):
    """A failed identity or invalid certificate."""


def require(condition, context):
    if not condition:
        raise Invalid(context)


def geometric(a, k):
    return F(k + 1) if a == 1 else (1 - a ** (k + 1)) / (1 - a)


def prefix_rows():
    for k in range(5):
        for numerators in product(range(5), repeat=k):
            # Count equiprobable length-k strings of base-4 digits surviving j tests.
            counts = [prod(numerators[:j]) * 4 ** (k - j) for j in range(k + 1)]
            tails = [F(n, 4**k) for n in counts]
            pmf = [x - y for x, y in zip(tails, tails[1:] + [0])]
            mean = sum(tails)
            require(min(pmf) >= 0 and sum(pmf) == 1, "invalid stop probabilities")
            require(mean == sum(i * p for i, p in enumerate(pmf, 1)), "stop mean")
            rates = [F(n, 4) for n in numerators]
            if len(set(rates)) <= 1:
                a = rates[0] if k else F(0)
                require(mean == geometric(a, k), "uniform prefix")
            yield dict(rates=rates, pmf=pmf, mean=mean)


def marginal(a, c, k):
    return (1 + k * c) * a ** (k + 1) - c * geometric(a, k)


def optimum(a, c):
    """Bracket the first nonpositive marginal, allowing an unbounded depth domain."""
    if a == 1:
        return (None, False) if c < 1 else (0, c == 1)
    lo, hi = -1, 1
    while marginal(a, c, hi) > 0:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if marginal(a, c, mid) > 0:
            lo = mid
        else:
            hi = mid
    require(hi == 0 or marginal(a, c, hi - 1) > 0, "earlier optimum")
    require(marginal(a, c, hi) <= 0 and marginal(a, c, hi + 1) < 0, "later optimum")
    return hi, marginal(a, c, hi) == 0


def sign(x):
    return (x > 0) - (x < 0)


def depth_rows():
    rates = [F(n, 20) for n in (0, 5, 10, 15, 16, 18, 20)]
    costs = [(2, 0), (10, 10), (30, 10), (25, 25), (100, 0), (150, 50), (200, 50)]
    for a in rates:
        for h, v in costs:
            head, kv = F(h, 200), F(v, 200)
            c = head + kv
            best, tied = optimum(a, c)
            # Independently compare actual speeds through and beyond the optimum.
            stop = max(13, (best or 0) + 2)
            speeds = [geometric(a, k) / (1 + k * c) for k in range(stop + 1)]
            if best is not None:
                require(speeds.index(max(speeds)) == best, "depth search")
                require((speeds.count(max(speeds)) > 1) == tied, "tie classification")
            for k, speed in enumerate(speeds[:-1]):
                mean = geometric(a, k)
                require(mean == sum(a**j for j in range(k + 1)), "geometric sum")
                m = marginal(a, c, k)
                delta = speeds[k + 1] - speed
                require(delta * (1 + c * k) * (1 + c * (k + 1)) == m, "speed difference")
                threshold = c * speed
                require(sign(delta) == sign(a ** (k + 1) - threshold), "break-even")
                drop = (1 - a) * a ** (k + 1) * (1 + (k + 1) * c)
                require(m - marginal(a, c, k + 1) == drop, "monotone marginal")
                if k <= 12:
                    yield dict(alpha=a, head=head, kv=kv, k=k, mean=mean, speed=speed,
                               threshold=threshold, delta=delta, best=best, tied=tied)


def markov_rows(stats):
    # Four mutually exclusive paths, with the second outcome defined even after failure.
    for f, b, d in product(range(5), repeat=3):
        yy, yn = F(f * b, 16), F(f * (4 - b), 16)
        ny, nn = F((4 - f) * d, 16), F((4 - f) * (4 - d), 16)
        require(yy + yn + ny + nn == 1, "Markov normalization")
        first, second = yy + yn, yy + ny
        mean = 3 * yy + 2 * yn + ny + nn
        independent = 1 + first * (1 + second)
        bias = mean - independent
        require(bias == yy - first * second == first * (1 - first) * F(b - d, 4),
                "bias differs from covariance")
        stats[sign(bias)] += 1
        yield dict(first=first, after_yes=F(b, 4), after_no=F(d, 4), second=second,
                   joint=yy, mean=mean, independent=independent, bias=bias)


def tv(p, q):
    return sum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2


def rejection(p, q):
    """Check all token flows, including unreachable correction and proposal branches."""
    p, q = list(map(F, p)), list(map(F, q))
    require(p and len(p) == len(q) and min(p + q) >= 0 and sum(p) == sum(q) == 1, "simplex")
    distance = tv(p, q)
    rate = 1 - distance
    overlap = [min(x, y) for x, y in zip(p, q)]
    require(rate == sum(overlap), "overlap")
    accept = [m / y if y else F(0) for m, y in zip(overlap, q)]
    rejected = [y * (1 - a) for y, a in zip(q, accept)]
    residual = [(x - m) / distance for x, m in zip(p, overlap)] if distance else None
    if distance:
        require(min(residual) >= 0 and sum(residual) == 1, "residual normalization")
    require(sum(rejected) == distance, "rejection rate")
    # Sum proposal-to-output joint masses over every possible source token i.
    output = []
    naive = []
    for j, x in enumerate(p):
        corrected = residual[j] if distance else F(0)
        output.append(sum((q[i] * accept[i] if i == j else 0) + r * corrected
                          for i, r in enumerate(rejected)))
        naive.append(overlap[j] + distance * x)
    require(output == p and tv(output, p) == 0, "target marginal")
    naive_tv = tv(naive, p)
    # If p != q, zero distortion is equivalent to q = rate * p on supp(p).
    exact = p == q or all(y == rate * x for x, y in zip(p, q) if x)
    require((naive_tv == 0) == exact, "naive resampling exception")
    mode = q.index(max(q))
    greedy_tv = 1 - p[mode]
    require(tv(p, [F(i == mode) for i in range(len(p))]) == greedy_tv, "greedy shift")
    return dict(p=p, q=q, accept=accept, rate=rate, residual=residual, output=output,
                tv=distance, naive_tv=naive_tv, greedy_tv=greedy_tv)


def sampling_witnesses():
    p = [F(2, 3), F(1, 3)]
    q = p[::-1]
    row = rejection(p, q)
    require(row["naive_tv"] == F(1, 9) and row["greedy_tv"] == F(2, 3), "sampler shift")
    # Keep the proposal only when it is the most likely target token.
    # Even a fresh target draw on mismatch leaves extra mass on this token.
    g = p.index(max(p))
    greedy = [q[g] * (j == g) + (1 - q[g]) * x for j, x in enumerate(p)]
    require(tv(p, greedy) == q[g] * (1 - p[g]) == F(1, 9), "argmax verification")
    # A sparse target can match even after an incorrect fallback, with partial overlap.
    sparse = rejection([*p, F(0), F(0)], [F(1, 3), F(1, 6), F(1, 4), F(1, 4)])
    require(sparse["rate"] == F(1, 2) and sparse["naive_tv"] == 0, "sparse exception")
    require(rejection((1,), (1,))["residual"] is None, "single token")


def rejection_rows(stats):
    simplex = [[F(x, 6) for x in row] for row in product(range(7), repeat=3) if sum(row) == 6]
    for p, q in product(simplex, repeat=2):
        row = rejection(p, q)
        stats["naive"] += row["naive_tv"] > 0
        stats["exceptions"] += p != q and row["naive_tv"] == 0
        stats["greedy"] += row["greedy_tv"] > 0
        yield row


def encode(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) + "\n").encode()


def compare(observed, expected, label):
    # Canonical bytes also rule out duplicate keys, floats and bool/int substitutions.
    require(observed == expected, f"certificate mismatch at {label}")


def mutations(row):
    for key, value in row.items():
        if isinstance(value, list):
            for index, cell in enumerate(value):
                changed = value.copy()
                changed[index] = cell + F(1, 97)
                yield {**row, key: changed}
        elif value is None:
            yield {**row, key: 0}
        elif type(value) is bool:
            yield {**row, key: not value}
        else:
            yield {**row, key: value + 1}


def main():
    sampling_witnesses()
    stats = Counter()
    streams = {"depth": depth_rows(), "markov": markov_rows(stats),
               "prefix": prefix_rows(), "rejection": rejection_rows(stats)}
    expected_files = {name + ".jsonl" for name in streams} | {"SHA256SUMS"}
    require({p.name for p in DATA.iterdir()} == expected_files, "dataset inventory")
    counts, manifest, caught = {}, [], 0
    for name, rows in streams.items():
        path = DATA / (name + ".jsonl")
        raw = path.read_bytes()
        manifest.append(f"{hashlib.sha256(raw).hexdigest()}  {path.name}\n")
        lines = raw.splitlines(keepends=True)
        for i, (line, row) in enumerate(zip_longest(lines, rows), 1):
            label = f"{name} line {i}"
            require(line is not None and row is not None, f"missing or extra {label}")
            expected = encode(row)
            compare(line, expected, label)
            for changed in mutations(row):
                try:
                    compare(encode(changed), expected, label)
                except Invalid:
                    caught += 1
                else:
                    raise Invalid(f"mutation survived at {label}")
        counts[name] = len(lines)
    require((DATA / "SHA256SUMS").read_bytes() == "".join(manifest).encode(), "checksums")
    require(counts == dict(depth=637, markov=125, prefix=781, rejection=784), "coverage")
    require([stats[i] for i in (1, -1, 0)] == [30, 30, 65], "bias coverage")
    require([stats[k] for k in ("naive", "exceptions", "greedy")] == [648, 108, 756],
            "sampler coverage")
    print(f"exact rows={sum(counts.values())} {counts} expectation_residual=0 output_tv=0")
    print(f"Markov positive={stats[1]} negative={stats[-1]} zero={stats[0]} "
          f"naive_shift={stats['naive']} unequal_exceptions={stats['exceptions']} "
          f"greedy_shift={stats['greedy']} mutations_caught={caught}")


if __name__ == "__main__":
    try:
        main()
    except Invalid as problem:
        raise SystemExit(str(problem)) from problem
