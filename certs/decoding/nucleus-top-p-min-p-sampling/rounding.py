"""Isolate binary32 addition error on a simplex with exactly representable entries."""

from bisect import bisect_left
from itertools import accumulate


def _round_units(n):
    """Round n / 2**25 to 24 significant bits and return its numerator."""
    step = 1 << max(0, n.bit_length() - 24)
    q, r = divmod(n, step)
    if 2 * r > step or (2 * r == step and q % 2):
        q += 1
    return q * step


def generate():
    b = 2**20
    masses = [16*b + 2, 6*b + 1, 4*b + 1, 3*b + 1, 2*b + 1, b - 6]
    exact = list(accumulate(masses))
    rounded = list(accumulate(masses, lambda s, w: _round_units(s + w)))

    def crossing(t):
        return {"threshold": t, "exact": 1 + bisect_left(exact, t),
                "binary32": 1 + bisect_left(rounded, t)}

    return {"denominator": 32*b, "masses": masses, "exact_prefix": exact,
            "binary32_prefix": rounded, "early": crossing(22*b + 4),
            "late": crossing(31*b + 6)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(data):
    """Check each rounding cell and both minimal crossings without reusing the adder."""
    fields = {"denominator", "masses", "exact_prefix", "binary32_prefix", "early", "late"}
    _require(type(data) is dict and data.keys() == fields, "binary32 fields")
    d = data["denominator"]
    _require(type(d) is int and d == 2**25, "binary32 scale")
    for key in ("masses", "exact_prefix", "binary32_prefix"):
        row = data[key]
        _require(type(row) is list and len(row) == 6 and all(type(x) is int for x in row), key)

    masses = data["masses"]
    _require(sum(masses) == d and masses[-1] > 0, "unit mass")
    _require(all(x > y for x, y in zip(masses, masses[1:])), "strict order")
    # All positive numerators below 2**24 fit. Between 1/2 and 1 the
    # representable numerators are even, and ties favour multiples of four.
    _require(all(w < d // 2 or w % 2 == 0 for w in masses), "inexact input")
    exact, rounded = data["exact_prefix"], data["binary32_prefix"]
    previous = 0
    for i, (mass, s, r) in enumerate(zip(masses, exact, rounded)):
        _require(s == sum(masses[:i+1]), "exact prefix")
        raw = previous + mass
        _require(d // 2 <= raw <= d and r % 2 == 0, "binary32 spacing")
        _require(raw == r or (abs(raw - r) == 1 and r % 4 == 0), "round to nearest even")
        previous = r

    for direction, delta in (("early", -1), ("late", 1)):
        cut = data[direction]
        _require(type(cut) is dict and cut.keys() == {"threshold", "exact", "binary32"}
                 and all(type(x) is int for x in cut.values()), "crossing fields")
        t = cut["threshold"]
        _require(d // 2 <= t <= d and t % 2 == 0, "inexact threshold")
        for key, prefix in (("exact", exact), ("binary32", rounded)):
            m = cut[key]
            _require(1 <= m <= len(prefix) and max(prefix[:m-1], default=0) < t <= prefix[m-1],
                     "first crossing")
        _require(cut["binary32"] - cut["exact"] == delta, direction)


if __name__ == "__main__":
    verify(generate())
    print("binary32 first crossings verified one token early and one token late")
