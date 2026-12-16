"""Interpret a native --dump stream in normalized rational coordinates."""

from fractions import Fraction as F
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact import (add, counts, eye, fields, mul, norm2, project, require, scale,
                   sequence, square, transpose, zero)


def integer(x):
    require(type(x) is int, "expected integer native word")
    return x


def read_matrix(a, m, n, denominator=1):
    return [[F(integer(x), denominator) for x in sequence(row, n)] for row in sequence(a, m)]


def replay(case):
    fields(case, "h p g m n r full_slots projected_slots compressed lifted ema full_ema defect")
    h = integer(case["h"])
    require(1 <= h <= 17, "basis scale")
    p = read_matrix(case["p"], 4, 2, h)
    pt = transpose(p)
    require(mul(pt, p) == eye(2), "native basis")
    full, reduced = zero(4, 7), zero(2, 7)
    for raw in sequence(case["g"], 3):
        g = read_matrix(raw, 4, 7)
        require(all(abs(x) <= 20 for row in g for x in row), "native gradient bound")
        coords = mul(pt, g)
        full = scale(F(1, 3), add(g, full, 2))
        reduced = scale(F(1, 3), add(coords, reduced, 2))
        require(project(p, full) == mul(p, reduced), "native EMA lift")
    lifted = mul(p, coords)
    require(coords == read_matrix(case["compressed"], 2, 7, h), "native compression")
    require(lifted == read_matrix(case["lifted"], 4, 7, h*h), "native lift")
    require(norm2(g) == norm2(coords) + norm2(add(g, lifted, -1)), "native energy")
    require(full == read_matrix(case["full_ema"], 4, 7, 27), "native full EMA")
    require(reduced == read_matrix(case["ema"], 2, 7, 27*h), "native compressed EMA")
    defect = add(mul(p, square(coords)), square(lifted), -1)
    require(defect == read_matrix(case["defect"], 4, 7, h**4), "native square defect")
    m, n, r = (integer(case[key]) for key in ("m", "n", "r"))
    require(1 <= r <= min(m, n) <= max(m, n) <= 32768, "native dimensions")
    slots, projected, threshold = counts(m, n, r)
    require(integer(case["full_slots"]) == slots and
            integer(case["projected_slots"]) == projected, "native slots")
    require(F(projected, slots) == r / threshold, "native ratio")


if __name__ == "__main__":
    seen = set()
    for line in sys.stdin:
        record = json.loads(line)
        require(json.dumps(record, separators=(",", ":")) + "\n" == line, "native encoding")
        key = json.dumps(record, sort_keys=True)
        require(key not in seen, "duplicate native record")
        seen.add(key)
        replay(record)
    require(len(seen) == 16, "expected 16 distinct native records")
    print(f"PASS independent rational replay of {len(seen)} native records")
