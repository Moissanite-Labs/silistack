"""Exact amplification, curvature, workload bounds and a binary32 cancellation."""

from copy import deepcopy
from fractions import Fraction as Q
from math import comb


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probability(b, r, s):
    """Probability of at least one complete band of independent row matches."""
    if type(b) is not int or type(r) is not int or min(b, r) < 1:
        raise ValueError("positive band count and width required")
    if type(s) not in (int, Q) or not 0 <= s <= 1:
        raise ValueError("expected a rational similarity in [0, 1]")
    return 1 - (1 - s**r)**b


def histogram(b, r):
    """Count accepted binary masks by Hamming weight, without probability weights."""
    bands = [((1 << r) - 1) << (j * r) for j in range(b)]
    bins = [0] * (1 + b * r)
    for mask in range(1 << (b * r)):
        for band in bands:
            if mask & band == band:
                bins[mask.bit_count()] += 1
                break
    return bins


def inflection(b, r):
    # The pair (power, r) describes the algebraic root exactly. Locate it by
    # integer bisection to give two *strict* signs, even for a dyadic root.
    power = Q(r - 1, b * r - 1)
    scale = 1 << 24
    lo, hi = 0, scale
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if (b * r - 1) * mid**r < (r - 1) * scale**r:
            lo = mid
        else:
            hi = mid
    if Q(hi, scale)**r == power:
        hi += 1
    return dict(power=str(power), left=str(Q(lo, scale)), right=str(Q(hi, scale)))


def curve(b, r):
    row = dict(b=b, r=r, values=[str(probability(b, r, Q(i, 20))) for i in range(21)])
    if b * r <= 16:
        row["accepted_by_weight"] = histogram(b, r)
    if min(b, r) > 1:
        row["inflection"] = inflection(b, r)
    return row


def design():
    # At most a million unrelated pairs (s <= 1/10) and exactly a thousand true
    # neighbours (s >= 9/10). Compare in order of total signature length.
    feasible = []
    tested = 0
    for rows in range(1, 65):
        for b in range(1, rows + 1):
            if rows % b:
                continue
            r = rows // b
            tested += 1
            if (probability(b, r, Q(9, 10)) >= Q(99, 100)
                    and probability(b, r, Q(1, 10)) * 10**6 <= 10):
                feasible.append([b, r])
    b, r = feasible[0]
    true = 1000 * probability(b, r, Q(9, 10))
    false = 10**6 * probability(b, r, Q(1, 10))
    return dict(tested=tested, feasible=feasible, shortest_rows=b * r,
                missed_max=str(1000 - true), spurious_max=str(false),
                expected_count_ratio_min=str(true / (true + false)))


def cancellation():
    # In [1/2, 1], binary32 lattice spacing is 2^-24. round(Fraction)
    # uses integer division and breaks midpoint ties towards an even integer.
    step = Q(1, 2**24)
    inner = [round((1 - Q(1, 2**r)) / step) for r in (24, 25, 26)]
    b, r, pairs = 64, 26, 10**7
    x = Q(1, 2**r)
    exact = probability(b, r, Q(1, 2))
    return dict(b=b, r=r, s="1/2", x=str(x), inner_units=inner,
                rounded_result=str(1 - (inner[-1] * step)**b),
                exact=str(exact), lower=str(b * x - comb(b, 2) * x**2),
                upper=str(b * x), pairs=pairs, expected=str(pairs * exact))


def generate():
    return dict(curves=[curve(b, r) for b in range(1, 9) for r in range(1, 9)],
                too_narrow=str(probability(32, 1, Q(1, 5))),
                too_wide=str(probability(32, 32, Q(4, 5))),
                design=design(), binary32=cancellation())


def counts(b, r):
    """Inclusion-exclusion over the specified complete bands in a k-subset."""
    return [sum((-1)**(j + 1) * comb(b, j) * comb((b - j) * r, k - j * r)
                for j in range(1, k // r + 1)) for k in range(b * r + 1)]


def derivatives(b, r, row):
    # Differentiate the inclusion-exclusion polynomial term by term. Check
    # coefficients against both factored derivatives, not sampled slopes.
    for j in range(1, b + 1):
        first = (-1)**(j + 1) * comb(b, j) * r * j
        require(first == b * r * (-1)**(j - 1) * comb(b - 1, j - 1), "first derivative")
        second = first * (r * j - 1)
        if b == 1:
            require(second == r * (r - 1), "single band")
        elif r == 1:
            require(second == (-1)**(j + 1) * b * (b - 1) * comb(b - 2, b - j),
                    "single row")
        else:
            # Coefficient of s^(r*j-2) in the product for P''.
            a = comb(b - 2, j - 1)
            c = comb(b - 2, b - j)
            require(second == b * r * (-1)**(j - 1) * ((r - 1) * a + (b * r - 1) * c),
                    "curvature factorisation")
    if min(b, r) > 1:
        point = row["inflection"]
        require(set(point) == {"power", "left", "right"}, "inflection fields")
        x, lo, hi = (Q(point[key]) for key in ("power", "left", "right"))
        require(0 < x < 1 and (b * r - 1) * x == r - 1, "inflection power")
        require(0 < lo < hi < 1 and hi - lo <= Q(1, 2**23), "root isolation")
        # Evaluate the unfactored second derivative on the two rationals.
        for s, sign in ((lo, 1), (hi, -1)):
            d2 = sum((-1)**(j + 1) * comb(b, j) * r * j * (r * j - 1) * s**(r * j - 2)
                     for j in range(1, b + 1))
            require(sign * d2 > 0, "inflection sign")


def verify_curves(curves):
    require(len(curves) == 64, "curve count")
    values = {}
    for index, row in enumerate(curves):
        b, r = 1 + index // 8, 1 + index % 8
        keys = {"b", "r", "values"}
        if b * r <= 16:
            keys.add("accepted_by_weight")
        if min(b, r) > 1:
            keys.add("inflection")
        require(set(row) == keys and (row["b"], row["r"]) == (b, r), "curve inventory")
        derivatives(b, r, row)
        bins = counts(b, r)
        if b * r <= 16:
            require(row["accepted_by_weight"] == bins, "accepted mask histogram")
        require(len(row["values"]) == 21, "similarity coverage")
        for i, value in enumerate(row["values"]):
            total = sum(n * i**k * (20 - i)**(b * r - k) for k, n in enumerate(bins))
            p = Q(total, 20**(b * r))
            require(value == str(p), "weighted candidate count")
            if i:
                require(values[b, r, i - 1] < p, "similarity monotonicity")
            if 0 < i < 20:
                s = Q(i, 20)
                if b > 1:
                    gain = p - values[b - 1, r, i]
                    require(gain == s**r * (1 - s**r)**(b - 1) > 0, "band monotonicity")
                if r > 1:
                    loss = values[b, r - 1, i] - p
                    x, y = 1 - s**(r - 1), 1 - s**r
                    series = sum(x**j * y**(b - 1 - j) for j in range(b))
                    require(loss == s**(r - 1) * (1 - s) * series > 0, "row monotonicity")
                    if i > 1:
                        # A wider band retains a larger fraction of the more
                        # similar class. Cross multiply to avoid division.
                        require(p * values[b, r - 1, i - 1] >
                                values[b, r, i - 1] * values[b, r - 1, i],
                                "relative retention")
            else:
                require(p == i // 20, "endpoint")
            values[b, r, i] = p


def coloured_count(b, r, hits, colours):
    """Count accepted length-br words with 'hits' matching symbols per row."""
    total = colours**(r * b)
    misses = (colours**r - hits**r)**b
    return Q(total - misses, total)


def verify_design(data):
    feasible = []
    tested = 0
    for r in range(1, 65):
        for b in range(1, 64 // r + 1):
            tested += 1
            if (coloured_count(b, r, 1, 10) <= Q(1, 100000)
                    and coloured_count(b, r, 9, 10) >= Q(99, 100)):
                feasible.append([b, r])
    feasible.sort(key=lambda pair: (pair[0] * pair[1], pair[0]))
    require(tested == 280 and len(feasible) == 6 and feasible[0] == [7, 6], "search result")
    true = 1000 * coloured_count(7, 6, 9, 10)
    false = 10**6 * coloured_count(7, 6, 1, 10)
    require(1000 - true < 5 and false < 7 and 100 * true > 99 * (true + false),
            "shortest design bounds")
    require(data == dict(tested=tested, feasible=feasible, shortest_rows=42,
                         missed_max=str(1000 - true), spurious_max=str(false),
                         expected_count_ratio_min=str(true / (true + false))), "workload bounds")


def verify_binary32(data):
    # Compare exact distances to adjacent significands. The upper neighbour
    # is even, so wins the tie at r=25. At r=26 all remaining operations
    # have inputs equal to one and the final subtraction is exact.
    unit = 1 << 24
    for r, expected in zip((24, 25, 26), (unit - 1, unit, unit), strict=True):
        q = 2**r
        nearest = min((unit - 1, unit),
                      key=lambda t: (abs(t * q - (q - 1) * unit), t % 2))
        require(nearest == expected, "nearest-even rounding")
    p = coloured_count(64, 26, 1, 2)
    q = 2**26
    low = Q(64 * q - 2016, q**2)
    high = Q(64, q)
    require(0 < low < p < high and 9 < 10**7 * low < 10**7 * high < 10, "pair exposure")
    require(data == dict(b=64, r=26, s="1/2", x=str(Q(1, q)),
                         inner_units=[unit - 1, unit, unit], rounded_result="0",
                         exact=str(p), lower=str(low), upper=str(high),
                         pairs=10**7, expected=str(10**7 * p)), "cancellation witness")


def verify(data):
    require(set(data) == {"curves", "too_narrow", "too_wide", "design", "binary32"},
            "amplification fields")
    narrow = coloured_count(32, 1, 1, 5)
    wide = coloured_count(32, 32, 4, 5)
    require(data["too_narrow"] == str(narrow) and narrow > Q(99, 100), "false positives")
    require(data["too_wide"] == str(wide) and wide < Q(1, 10), "misses")
    verify_design(data["design"])
    verify_binary32(data["binary32"])
    verify_curves(data["curves"])


def mutations(data):
    for name, path, value in (
        ("lost endpoint", ("curves", 0, "values", 20), "0"),
        ("wrong probability", ("curves", 3, "values", 10), "1/2"),
        ("wrong mask count", ("curves", 9, "accepted_by_weight", 2), 1),
        ("wrong root", ("curves", 9, "inflection", "power"), "1/4"),
        ("one-sided bracket", ("curves", 9, "inflection", "left"),
         data["curves"][9]["inflection"]["right"]),
        ("swapped tail", ("too_wide",), data["too_narrow"]),
        ("wrong minimum", ("design", "shortest_rows"), 41),
        ("lost midpoint tie", ("binary32", "inner_units", 1), 2**24 - 1),
        ("false zero", ("binary32", "exact"), "0"),
        ("false positive bound", ("binary32", "lower"), "1"),
    ):
        altered = deepcopy(data)
        item = altered
        for key in path[:-1]:
            item = item[key]
        item[path[-1]] = value
        yield name, altered
