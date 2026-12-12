"""Fixed-rate lattice quantisers on finite uniform sets.

Scalar levels may be arbitrary reals. For fixed sorted levels, choosing a
nearest level minimises each squared error and partitions the distinct values
into intervals (resolve ties to the left). The best level on each interval is
its weighted mean. As splitting an interval cannot increase the cost, four
non-empty intervals suffice for every marginal here. Positive axis weights
preserve the minimisers. All codeword coordinates below are in quarters.
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product


def _scalar(axis):
    """Dynamic programme over weighted intervals of distinct coordinates."""
    counts = Counter(axis)
    moments = [(0, 0, 0)]
    for x, count in sorted(counts.items()):
        n, total, squares = moments[-1]
        moments.append((n + count, total + count*x, squares + count*x*x))

    def cost(i, j):
        n, s, ss = (b - a for a, b in zip(moments[i], moments[j], strict=True))
        return ss - Q(s*s, n)

    best = {0: Q(0)}
    for k in range(1, 5):
        best = {j: min(value + cost(i, j) for i, value in best.items() if i < j)
                for j in range(k, len(moments))}
    return best[len(counts)]


def _measure(points, centres, weights, denominator):
    def distance(p, c):
        return sum(w * (4*x - y)**2 for w, x, y in zip(weights, p, c, strict=True))

    winners = [min((distance(p, c), c) for c in centres) for p in points]
    vector = Q(sum(cost for cost, _ in winners), 16 * denominator)
    scalar = sum(w * _scalar(axis) for w, axis in zip(weights, zip(*points), strict=True))
    return str(vector), str(scalar / denominator), len({c for _, c in winners})


def _record(points, centres):
    d = len(points[0])
    vector, scalar, active = _measure(points, centres, (1,)*d, 1)
    return {"points": len(points), "centres": len(centres), "dimension": d,
            "index_bits": 2*d, "active": active,
            "vector_sse": vector, "scalar_sse": scalar}


def generate():
    line = [(i, i) for i in range(16)]
    octagon = [(x, y) for x, y in product(range(-4, 5), repeat=2) if abs(x)+abs(y) <= 5]
    # Translation by (1/2, 0) of the span of (2, 0) and (1, 7/4).
    a2 = [(8*i + 4*j + 2, 7*j) for i, j in product(range(-4, 5), repeat=2)
          if (1 + 4*i + 2*j)**2 + 12*j*j <= 61]
    planar = _record(octagon, a2)
    vector, scalar, _ = _measure(octagon, a2, (49, 48), 49)
    planar.update(metric_vector_sse=vector, metric_scalar_sse=scalar)

    ball = [p for p in product(range(-7, 8, 2), repeat=4) if sum(x*x for x in p) <= 64]
    # (5/2) times the even-sum lattice translated by (1/2, 0, 0, 0).
    # Outside the enumerated box the squared norm in quarters exceeds 25*41.
    candidates = [(10*a + 5, 10*b, 10*c, 10*d)
                  for a, b, c, d in product(range(-4, 5), repeat=4)
                  if (a + b + c + d) % 2 == 0]
    d4 = sorted(candidates, key=lambda p: (sum(x*x for x in p), p))[:256]
    return {"diagonal": _record(line, [(4*i, 4*i) for i in range(16)]),
            "a2": planar, "d4": _record(ball, d4)}


def _all_cuts(axis):
    """Check all triples of cuts by summing deviations from each mean."""
    counts = Counter(axis)
    xs = sorted(counts)

    def loss(block):
        mean = Q(sum(x * counts[x] for x in block), sum(counts[x] for x in block))
        return sum(counts[x] * (x - mean)**2 for x in block)

    return min(loss(xs[:a]) + loss(xs[a:b]) + loss(xs[b:c]) + loss(xs[c:])
               for a, b, c in combinations(range(1, len(xs)), 3))


def _check(record, points, centres, planar=False):
    """Independent distance check by expanding each weighted quadratic."""
    d = len(points[0])
    if len(set(centres)) != 4**d:
        raise ValueError("wrong fixed-rate book")
    marginals = [Counter(axis) for axis in zip(*points, strict=True)]
    if any(axis != marginals[0] for axis in marginals):
        raise ValueError("asymmetric marginal")
    per_axis = _all_cuts(marginals[0].elements())
    expected = {"dimension": d, "points": len(points), "centres": 4**d,
                "index_bits": 2*d, "active": 4**d}

    def check_metric(weights, divisor, prefix):
        # Each row stores scores against every centre for one input coordinate.
        rows = [{x: [w*(16*x*x - 8*x*y + y*y) for y in column] for x in axis}
                for w, axis, column in zip(weights, marginals, zip(*centres), strict=True)]
        total = 0
        active = set()
        for p in points:
            axes = (row[x] for row, x in zip(rows, p, strict=True))
            scores = list(map(sum, zip(*axes, strict=True)))
            best = min(scores)
            total += best
            active.add(scores.index(best))
        vector = Q(total, 16 * divisor)
        scalar = per_axis * Q(sum(weights), divisor)
        if len(active) != 4**d or not 0 <= vector < scalar:
            raise ValueError("inactive centre or missing strict gain")
        if points == [(i, i) for i in range(16)] and vector != 0:
            raise ValueError("diagonal reconstruction failed")
        expected[prefix + "vector_sse"] = str(vector)
        expected[prefix + "scalar_sse"] = str(scalar)

    check_metric([1]*d, 1, "")
    if planar:
        # In diag(1, 48/49) the two rational generators have the A2 Gram
        # matrix. Under ordinary Euclidean distance they are slightly distorted.
        u, v = (2, 0), (1, Q(7, 4))

        def gram(a, b):
            return a[0]*b[0] + Q(48, 49)*a[1]*b[1]

        if (gram(u, u), gram(u, v), gram(v, v)) != (4, 2, 4):
            raise ValueError("incorrect A2 metric")
        check_metric([49, 48], 49, "metric_")
    if record != expected or any(type(record[k]) is not type(v) for k, v in expected.items()):
        raise ValueError("lattice certificate mismatch")


def verify(records):
    if type(records) is not dict or set(records) != {"diagonal", "a2", "d4"}:
        raise ValueError("incomplete lattice suite")
    line = list(zip(range(16), range(16)))
    _check(records["diagonal"], line, [(4*x, 4*y) for x, y in line])

    # Recover the planar book by row parity and its quadratic cutoff.
    octagon = [(x, y) for x in range(-4, 5)
               for y in range(max(-4, abs(x)-5), min(4, 5-abs(x))+1)]
    a2 = [(2*x, 7*y) for x, y in product(range(-7, 8, 2), range(-2, 3))
          if (x - 1 - 2*y) % 4 == 0 and x*x + 12*y*y <= 61]
    _check(records["a2"], octagon, a2, planar=True)

    # In fifths of a quarter-scaled codeword the last selected point is
    # (1, 0, 2, -6). The sum congruence encodes even parity before translation.
    odd = (-7, -5, -3, -1, 1, 3, 5, 7)
    ball = [(a, b, c, d) for a, b, c, d in product(odd, repeat=4)
            if a*a + b*b + c*c + d*d < 65]
    d4 = []
    for p in product(range(-5, 6, 2), *([range(-6, 7, 2)] * 3)):
        norm = sum(x**2 for x in p)
        if sum(p) % 4 == 1 and (norm, p) <= (41, (1, 0, 2, -6)):
            d4.append(tuple(5*x for x in p))
    _check(records["d4"], ball, d4)
