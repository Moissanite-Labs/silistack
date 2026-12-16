"""Check parameter certificates by budget inequalities, without rounding a width."""

from copy import deepcopy
from fractions import Fraction as Q


def check(condition):
    if not condition:
        raise ValueError("width or work budget")


def verify(row):
    check(set(row) == {"d", "dense", "multiple", "ideal", "ratio", "params",
                       "flops", "aligned"})
    d, n, a = row["d"], row["dense"], row["multiple"]
    check(d > 0 and n > 0 and a in (64, 128, 256))
    ideal = Q(row["ideal"])
    budget = row["params"]
    check(row["ideal"] == str(ideal) and 3 * ideal == 2 * n)
    check(ideal * 3 * d == budget == d * n + n * d)
    check(row["ratio"] == str(ideal / d))
    check((n == 4 * d) == (ideal == Q(8, 3) * d))
    check(row["flops"] == 4 * n * d == 6 * d * ideal)
    check(set(row["aligned"]) == {"floor", "nearest", "ceil"})
    step = 3 * d * a
    for policy, choice in row["aligned"].items():
        check(set(choice) == {"width", "params", "flops", "delta", "relative"})
        h, p, f = choice["width"], choice["params"], choice["flops"]
        check(h > 0 and h % a == 0)
        check(d * h + d * h + h * d == p and f == 6 * h * d)
        diff = p - budget
        check(diff == choice["delta"] and 2 * diff == f - row["flops"])
        check(choice["relative"] == str(Q(diff, budget)))
        check((diff == 0) == (2 * n % (3 * a) == 0))
        if policy == "nearest":  # Break exact ties towards the larger multiple.
            check(-step < 2 * diff <= step)
        elif policy == "floor":
            check(-step < diff <= 0)
        else:
            check(0 <= diff < step)


def mutations(row):
    for field in ("ideal", "ratio", "params", "flops"):
        bad = deepcopy(row)
        bad[field] = str(Q(row[field]) + 1) if isinstance(row[field], str) else row[field] + 1
        yield bad
    for policy, original in row["aligned"].items():
        # Forge a fully consistent budget for a valid multiple on the wrong side.
        bad = deepcopy(row)
        h = original["width"] + (1 if policy == "floor" else -1) * row["multiple"]
        p = 3 * row["d"] * h
        delta = p - row["params"]
        bad["aligned"][policy] = dict(width=h, params=p, flops=p * 2, delta=delta,
                                      relative=str(Q(delta, row["params"])))
        yield bad
