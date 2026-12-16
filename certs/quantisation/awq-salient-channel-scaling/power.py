"""Exact five-point INT4 search with orthogonal activation rows."""

from copy import deepcopy
from fractions import Fraction as F
from math import isqrt


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _rational(value):
    _require(type(value) is str, "rational encoding")
    try:
        result = F(value)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc
    _require(str(result) == value, "noncanonical rational")
    return result


def verify(case):
    """Check scaled fourth powers and rounding cells, then form each output."""
    _require(type(case) is dict and case.keys() == {"w", "a", "grid", "winners"},
             "power fields")
    a, w, grid = case["a"], case["w"], case["grid"]
    for vector in (a, w):
        _require(type(vector) is list and len(vector) == 17 and
                 all(type(x) is int for x in vector), "power vector")
    mean = F(sum(a), len(a))
    _require(a == [256] + [1] * 16 and mean == 16, "activation spectrum")
    _require(type(grid) is list and len(grid) == 5, "grid length")
    scores = {"sse": [], "proxy": []}
    for k, row in enumerate(grid):
        _require(type(row) is dict and
                 row.keys() == {"alpha", "s", "q", "delta", "sse", "proxy"},
                 "grid fields")
        _require(_rational(row["alpha"]) * 4 == k, "alpha grid")
        q = row["q"]
        _require(type(q) is list and type(row["s"]) is list and
                 len(q) == len(row["s"]) == len(w), "grid vectors")
        s = [_rational(v) for v in row["s"]]
        d = _rational(row["delta"])
        _require(d > 0 and max(abs(x * y) for x, y in zip(w, s)) == 7*d,
                 "group step")
        residuals = []
        for x, v, z, c in zip(a, w, s, q):
            _require(z > 0 and z**4 == (x / mean)**k, "power scale")
            _require(type(c) is int and abs(c) <= 7, "INT4 range")
            twice = 2 * abs(v*z - c*d)
            _require(twice < d or (twice == d and c % 2 == 0), "rounding cell")
            residuals.append((v - c*d/z) * x)
        sse = sum(sum(-e if (j & t).bit_count() % 2 else e
                      for j, e in enumerate(residuals))**2 for t in range(32))
        proxy = sum((d*x/z)**2 for x, z in zip(a, s)) / 12
        for metric, value in (("sse", sse), ("proxy", proxy)):
            _require(_rational(row[metric]) == value, metric)
            scores[metric].append(value)
    expected = {key: [str(F(k, 4)) for k, v in enumerate(values) if v == min(values)]
                for key, values in scores.items()}
    _require(case["winners"] == expected, "grid minimizers")


def sweep(rows):
    """Independently test the family, then remove an irrational common factor."""
    for r, case in enumerate(rows):
        if r <= 4:
            _require(case["w"] == [1] + [4**r]*16, "weight family")
            alpha = [str(F(r, 4))]
            _require(case["winners"] == dict(sse=alpha, proxy=alpha)
                     and case["grid"][r]["sse"] == "0", "strict grid optimum")
        elif r == 5:
            _require(case["winners"] == dict(sse=["3/4"], proxy=["1/2"])
                     and F(case["grid"][3]["sse"]) > 0, "metric disagreement")
        elif r == 6:
            _require(case["winners"] == dict(sse=["1/2", "3/4"], proxy=["3/4"]),
                     "grid tie")

    # a=(16,1) has mean 17/2. Its reduced denominator is no fourth power.
    # Use s=(2^k,1) and retain the omitted normalization as its fourth power.
    mean = F(17, 2)
    _require(isqrt(isqrt(mean.denominator))**4 != mean.denominator, "fourth root")
    interior = 0
    for peak in range(1, 65):
        losses = []
        for k in range(5):
            scale = 2**k
            maximum = max(scale, peak)
            step = F(maximum, 7)
            # Infer the normalized step without taking any root.
            d4 = max((16 / mean)**k, peak**4 / mean**k) / 7**4
            loss = 0
            for v, x, z in ((1, 16, scale), (peak, 1, 1)):
                _require(z**4 / mean**k == (x / mean)**k, "normalized scale")
                code = round(v*z / step)
                error = v - code*step/z
                _require((step/z)**4 == d4 / (x / mean)**k, "effective step")
                closest = min(abs(7*v*z - c*maximum) for c in range(8))
                _require(abs(error) * (7*z) == closest, "nearest code")
                loss += (x * error)**2
            losses.append(loss)
        interior += min(losses[1:-1]) < min(losses[0], losses[-1])
    _require(0 < interior < 64, "ratio alone cannot select alpha")
    return dict(power_points=5 * (len(rows) + 64), ratio16_interior=interior)


def mutations(rows):
    # At alpha=0 the salient code is exactly halfway between 0 and 1.
    # Changing 0 to 1 preserves both losses, so only the parity check catches it.
    case = rows[-1]
    _require(case["w"] == [1] + [14]*16, "parity fixture")
    faults = [("a", 0, 255), ("w", 0, 3), ("grid", 3, case["grid"][2]),
              ("winners", "sse", ["1"]), ("winners", "proxy", ["1/4"])]
    row = ("grid", 1)
    faults += [row + change for change in
               [("alpha", "1"), ("s", 0, "-2"), ("delta", "2"), ("q", 1, 1),
                ("q", 0, 8), ("sse", "1"), ("proxy", "0")]]
    faults.append(("grid", 0, "q", 0, 1))
    for *path, key, value in faults:
        corrupt = deepcopy(case)
        target = corrupt
        for name in path:
            target = target[name]
        target[key] = value
        try:
            verify(corrupt)
        except ValueError:
            continue
        raise RuntimeError(f"grid corruption survived {path} {key}")
    return len(faults)
