"""Deterministic fixtures. All fractions on disk are canonical strings."""
from fractions import Fraction as Q
from itertools import product
from math import gcd

import gradients
from certificates import certify, require
from imbalance import bottleneck
from schedules import SCHEMES, schedule


def schemes(chunks):
    for name in SCHEMES:
        if name == "Interleaved":
            for v in chunks:
                yield name, v
        else:
            yield name, 1


def specifications():
    for p in range(2, 9):
        for multiple in (1, 2, 4, 8):
            for name, v in schemes((2, 3, 4)):
                yield name, p, multiple * p, v, (1, 1, 1)
        for i, durations in enumerate(((3, 1, 2), (1, 4, 2), (3, 4, 1), (2, 3, 5))):
            for name, v in schemes((2 + i % 3,)):
                yield name, p, 2 * p, v, durations
        for m in sorted({p + 1, 2 * p - 2, 2 * p - 1} - {p}):
            yield "ZB-H2", p, m, 1, (1, 1, 1)
            yield "ZB-H2", p, m, 1, (4, 5, 2)
        yield "Interleaved", p, p + 1, 3, (1, 2, 1)

    # Exercise a second SIMD tile and longer accumulation streams.
    yield "Interleaved", 11, 44, 2, (2, 1, 3)
    for name in ("GPipe", "1F1B", "ZB-H2"):
        yield name, 8, 256, 1, (1, 1, 1)


def record(name, p, m, v, durations):
    args = name, p, m, v, durations
    events = schedule(*args)
    return {"scheme": name, "p": p, "m": m, "v": v, "ticks": durations,
            "events": events, "certificate": certify(*args, events),
            "sync": gradients.synchronous(p, m, v, events)}


def weight_order(events):
    return [j for s, j, op, _, _ in events if s == 0 and op == "W"]


def encode_native(row, index, stream):
    name, p, m, v = (row[k] for k in ("scheme", "p", "m", "v"))
    stats = row["certificate"]
    bubble = Q(stats["bubble"])
    print(p, m, v, *row["ticks"], stats["makespan"], bubble.numerator,
          bubble.denominator, int(not name.startswith("ZB-")), file=stream)
    print(*stats["peaks"], file=stream)
    for s, j, op, t, u in row["events"]:
        print(s, j, "FBW".index(op), t, u, file=stream)
    order = weight_order(row["events"])
    if m == 64 and name in ("GPipe", "1F1B"):
        values = [2**24] + [1] * 62 + [-2**24]
        expected = Q(31, 4) * 8
    else:
        # Sum the visits to the first parameter, scaled by 2m^2.
        values = [p * i * ((p + 1) * i - 2 * m) for i in range(1, m + 1)]
        expected = Q(row["sync"]["gradient"][0]) * (2 * m * m)
        if name.startswith("ZB-"):
            # Exercise other valid reduction permutations as well as FIFO/LIFO.
            step = next(k for k in range(2, m + 2) if gcd(k, m) == 1)
            order = [order[(index + step * j) % m] for j in range(m)]
    require(expected == sum(values) and sorted(order) == list(range(m)), "native export")
    for value, j in zip(values, order):
        print(value, j, file=stream)
    print(int(expected), file=stream)


def obstructions():
    for p in range(2, 9):
        yield gradients.staleness(p)
    orders = [weight_order(schedule(name, 8, 64)) for name in ("GPipe", "1F1B")]
    yield gradients.drift(*orders)


def slow_cases():
    for p in (2, 4, 8):
        for rank, alpha, whole in product(range(p), (Q(1, 3), Q(1, 2), Q(2)), (False, True)):
            for name, v in schemes((2,)):
                yield bottleneck(name, p, 4 * p, v, rank, alpha, whole)
