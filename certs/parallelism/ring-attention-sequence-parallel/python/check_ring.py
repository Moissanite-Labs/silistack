"""Replay the directed ring and check both exact online reductions against dense rows."""

import json
from copy import deepcopy
from fractions import Fraction
from functools import reduce
from pathlib import Path
from typing import NamedTuple


GRID = (2, 3, 4, 5, 8, 16)
DATA = Path(__file__).resolve().parents[1] / "data" / "ring.jsonl"


class Invalid(ValueError):
    """A violated certificate invariant."""


def require(condition, name):
    if not condition:
        raise Invalid(name)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate field")
    return obj


def vector(xs, size):
    require(type(xs) is list and len(xs) == size, "shape")
    return xs


def rational(s):
    require(type(s) is str, "fraction type")
    x = Fraction(s)
    require(str(x) == s, "noncanonical fraction")
    return x


def replay(record, devices, block, dim, width):
    """Simulate forwarding. Each slot holds the index of one resident KV pair."""
    visits = vector(record["visits"], devices)
    for path in visits:
        vector(path, devices)
        require(all(type(r) is int for r in path), "index type")
        require(set(path) == set(range(devices)), "permutation")

    current = list(range(devices))
    paths = [[] for _ in current]
    peak = 0
    kv_bytes = 2 * block * dim * width
    for t in range(devices):
        for p, r in enumerate(current):
            require(r == (p - t) % devices == visits[p][t], "directed schedule")
            paths[p].append(r)
        if t + 1 < devices:
            incoming = [None] * devices
            for p, r in enumerate(current):
                incoming[(p + 1) % devices] = r
            for p in range(devices):
                require(incoming[p] is not None and current[p] != incoming[p], "slots")
                peak = max(peak, 2 * kv_bytes)
            current = incoming

    full = 2 * (devices * block) * dim * width
    require(type(record["kv_peak"]) is int and record["kv_peak"] == peak, "peak KV")
    require(type(record["kv_full"]) is int and record["kv_full"] == full, "full KV")
    require(Fraction(full, peak) == Fraction(devices, 2), "memory ratio")
    return paths


class State(NamedTuple):
    exponent: int
    mass: Fraction
    output: tuple


def ordinary(x, y):
    mass = x.mass + y.mass
    a, b = x.mass / mass, y.mass / mass
    return State(0, mass, tuple(a * u + b * v for u, v in zip(x.output, y.output)))


def shifted(x, y):
    high = max(x.exponent, y.exponent)
    a = x.mass / (1 << (high - x.exponent))
    b = y.mass / (1 << (high - y.exponent))
    out = tuple((a * u + b * v) / (a + b) for u, v in zip(x.output, y.output))
    return State(high, a + b, out)


def check_orders(merge, blocks, paths, dense):
    canonical = reduce(merge, blocks)
    require(canonical == dense, "canonical vs dense")
    for path in paths:
        ring = [blocks[r] for r in path]
        require(reduce(merge, ring) == canonical, "ring vs canonical")
        x, y = ring[:2]
        z = ring[2 % len(ring)]
        xy = merge(x, y)
        require(xy == merge(y, x), "commutativity")
        require(merge(xy, z) == merge(x, merge(y, z)), "associativity")


def verify(record, devices):
    require(set(record) == {
        "P", "B", "d", "bytes", "visits", "weights", "values", "dense",
        "max_exp", "scaled_mass", "kv_peak", "kv_full",
    }, "fields")
    header = tuple(record[k] for k in ("P", "B", "d", "bytes"))
    require(all(type(x) is int for x in header) and header == (devices, 3, 3, 2), "grid")
    _, block, dim, width = header
    size = devices * block
    paths = replay(record, devices, block, dim, width)
    for key in ("values", "weights", "dense", "scaled_mass", "max_exp"):
        vector(record[key], size)
    values = [tuple(map(rational, vector(v, dim))) for v in record["values"]]

    for i, row in enumerate(record["weights"]):
        raw = []
        scaled = []
        for j, item in enumerate(vector(row, size)):
            num, den, exp = vector(item, 3)
            require(all(type(x) is int for x in item), "weight type")
            require(0 < den <= num < 2 * den and -9 <= exp <= 9, "weight domain")
            a = Fraction(num, den)
            raw.append(State(0, a * Fraction(2) ** exp, values[j]))
            scaled.append(State(exp, a, values[j]))

        # Materialize a dense row without invoking either online merge.
        mass = sum(x.mass for x in raw)
        out = tuple(sum(x.mass * x.output[k] for x in raw) / mass for k in range(dim))
        highest = max(x.exponent for x in scaled)
        low_mass = mass / Fraction(2) ** highest
        require(tuple(map(rational, vector(record["dense"][i], dim))) == out, "dense")
        m = record["max_exp"][i]
        require(type(m) is int and m == highest, "maximum")
        require(rational(record["scaled_mass"][i]) == low_mass, "shifted mass")

        for merge, tokens, target in (
            (ordinary, raw, State(0, mass, out)),
            (shifted, scaled, State(highest, low_mass, out)),
        ):
            blocks = [reduce(merge, tokens[j:j + block]) for j in range(0, size, block)]
            check_orders(merge, blocks, paths, target)
    return size


def reject(expected, test, *args):
    try:
        test(*args)
    except Invalid as error:
        require(str(error) == expected, f"unexpected failure for {expected}")
    else:
        raise Invalid(f"missed corruption in {expected}")


def mutations(sample):
    """Test the semantic checks directly, independently of file digests."""
    def plus_one(s):
        return str(rational(s) + 1)

    cases = [
        (("P",), 4, "grid"),
        (("visits", 0, 1), 0, "permutation"),
        (("visits", 0), [0, 1, 2], "directed schedule"),
        (("weights", 0), sample["weights"][0][:-1], "shape"),
        (("weights", 0, 0, 0), True, "weight type"),
        (("weights", 0, 0, 1), 0, "weight domain"),
        (("weights", 0, 0, 2), 10, "weight domain"),
        (("values", 0, 0), plus_one(sample["values"][0][0]), "dense"),
        (("dense", 0, 0), plus_one(sample["dense"][0][0]), "dense"),
        (("max_exp", 0), sample["max_exp"][0] + 1, "maximum"),
        (("scaled_mass", 0), plus_one(sample["scaled_mass"][0]), "shifted mass"),
        (("kv_peak",), sample["kv_peak"] // 2, "peak KV"),
        (("kv_full",), sample["kv_full"] + 1, "full KV"),
    ]
    for path, value, expected in cases:
        bad = deepcopy(sample)
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        reject(expected, verify, bad, 3)

    # Also inject faults inside the reduction, after validating the schedule.
    def unscaled(x, y):
        return ordinary(x, y)._replace(exponent=max(x.exponent, y.exponent))

    blocks = [State(e, Fraction(1), (Fraction(e + 1),)) for e in range(3)]
    target = State(2, Fraction(7, 4), (Fraction(17, 7),))
    check_orders(shifted, blocks, sample["visits"], target)
    reject("canonical vs dense", check_orders, unscaled, blocks, sample["visits"], target)
    reject("ring vs canonical", check_orders, shifted, blocks, [[0, 2, 2]], target)
    return len(cases) + 2


def main():
    rows = [json.loads(line, object_pairs_hook=unique_object)
            for line in DATA.read_text(encoding="utf-8").splitlines()]
    require(len(rows) == len(GRID), "record count")
    sizes = [verify(row, p) for row, p in zip(rows, GRID)]
    starts = sum(n * p for n, p in zip(sizes, GRID))
    killed = mutations(rows[1])
    print(f"ring PASS pairs={sum(p*p for p in GRID)} duplicate=0 missed=0 "
          f"dense_rows={sum(sizes)} row_starts={starts} residual=0 "
          f"commutative={2*starts} associative={2*starts} mutations={killed}")


if __name__ == "__main__":
    main()
