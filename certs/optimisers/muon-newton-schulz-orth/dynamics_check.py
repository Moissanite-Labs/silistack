"""Exact univariate identities, Bernstein bounds and orbit certificates."""

from fractions import Fraction as F
from math import ceil, comb, floor, prod

C3 = (F(3, 2), -F(1, 2), F(0))
C5 = (F(15, 8), -F(5, 4), F(3, 8))
MU = (F(6889, 2000), -F(191, 40), F(4063, 2000))
PAIR = (F(13, 4), -F(575, 144), F(625, 432))
# Ascending powers of the signed scalar coordinate.
P = (0, MU[0], 0, MU[1], 0, MU[2])
D = tuple(i * P[i] for i in range(1, 6))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schema(row, test, keys):
    require(type(row) is dict and set(row) == {"test", *keys.split()}
            and row["test"] == test, f"{test} schema")


def rationals(xs, length):
    require(type(xs) is list and len(xs) == length and all(type(x) is str for x in xs),
            "rational vector shape")
    values = tuple(map(F, xs))
    require(list(map(str, values)) == xs, "canonical rationals")
    return values


def value(coeff, x):
    return sum(a * x**k for k, a in enumerate(coeff))


def bernstein(coeff, left, right):
    """Exact convex-hull bounds on q([left,right]), including singleton boxes."""
    n = len(coeff) - 1
    shifted = [(right-left)**j * sum(comb(k, j) * coeff[k] * left**(k-j)
                                  for k in range(j, n+1)) for j in range(n+1)]
    controls = [sum(shifted[j] * F(comb(i, j), comb(n, j)) for j in range(i+1))
                for i in range(n+1)]
    return min(controls), max(controls)


def bands():
    # Prove a forward invariant band, even where the unit residual can grow.
    for i in range(10, 121):
        low, high = bernstein(P, F(i, 100), F(i+1, 100))
        require(F(1, 10) < low <= high < F(121, 100), "invariant band")

    # Prove both signs of |1-p(s)^2| < 9(1-s^2)/10 on [1/10,3/4].
    square = [sum(P[j]*P[k-j] for j in range(max(0, k-5), min(k, 5)+1))
              for k in range(11)]
    for sign in (-1, 1):
        q = [sign*x for x in square]
        q[0] += F(9, 10) - sign
        q[2] -= F(9, 10)
        for i in range(2, 15):
            require(bernstein(q, F(i, 20), F(i+1, 20))[0] > 0, "residual contraction")

    # h(s^2) is the gain before any change of sign.
    for baseline in (C3, C5):
        gain = tuple(x-y for x, y in zip(MU, baseline))
        require(bernstein(gain, F(0), F(1, 4))[0] > 0, "small-mode advantage")


def residual(row, order):
    schema(row, "residual", "order coeff factor")
    require(type(row["order"]) is int and row["order"] == order, "residual order")
    h = rationals(row["coeff"], order)
    require(h == (C3[:2] if order == 2 else C5), "classical map")
    factor = rationals(row["factor"], order)
    # Each side has degree at most 2*order-1 in z. Distinct exact nodes suffice.
    for z in range(2*order):
        require(1 - z*value(h, z)**2 == (1-z)**order * value(factor, z),
                "polynomial identity")
    require(value(factor, 1) == (F(3, 4) if order == 2 else F(5, 8)), "leading error")
    require(bernstein(factor, F(0), F(3 if order == 2 else 1))[0] > 0,
            "positive cofactor")


def orbit(row, name, coeff, start, length):
    schema(row, name, "coeff trace")
    require(rationals(row["coeff"], 3) == coeff, "orbit coefficients")
    trace = row["trace"]
    require(type(trace) is list and len(trace) == length, "orbit length")
    x = F(start)
    for pair in trace:
        s, defect = rationals(pair, 2)
        require(s == x and defect == s**4 - 2*s*s + 1, "signed orbit and defect")
        x = s * value(coeff, s*s)
        if name == "cubic":
            if 0 <= s <= 1:
                require(s <= x <= 1 and ((s == x) == (s in (0, 1))), "cubic gain")
            if 1 < s and s*s < 3:
                require(0 < x < 1, "basin entry")
            if s*s > 5:
                require(x*s < 0 and abs(x) > abs(s) and 5*abs(x) > abs(s)**3,
                        "sign-alternating blowup")
        elif name == "quintic":
            require(s < x < 1, "quintic contraction")
    if name == "cubic" and start == 2:
        require(all(pair == ["-1", "0"] for pair in trace[1:]), "wrong polar sign")
    if name == "cubic" and start == F(5, 2):
        require(trace[1][0] == "-65/16", "first explosive step")
    if name == "steep":
        require(trace[1][0] == "701/1000" and F(trace[2][0]) > 1, "overshoot")
    if name == "period2":
        require(trace[0] == trace[2] and trace[1][0] == "6/5", "rational period")
        multiplier = prod(sum((2*j+1)*v*x**(2*j) for j, v in enumerate(coeff))
                          for x in (F(3, 5), F(6, 5)))
        require(multiplier == -F(1, 8), "two-cycle stability")


def image(interval):
    lo, hi = interval
    require(lo <= hi, "reversed enclosure")
    dmin, dmax = bernstein(D, lo, hi)
    require(dmin > 0 or dmax < 0, "branch monotonicity")
    a, b = sorted((value(P, lo), value(P, hi)))
    return a, b, max(abs(dmin), abs(dmax))


def period4(row):
    schema(row, "period4", "trace boxes")
    boxes, path = (tuple(rationals(t, 2) for t in row[k]) for k in ("boxes", "trace"))
    require(len(boxes) == 4 and len(path) == 18 and path[0] == (1, 1), "period schedule")
    scale = 10**12
    for entry, nxt in zip(path, path[1:]):
        a, b, _ = image(entry)
        require((floor(a*scale), ceil(b*scale)) == (nxt[0]*scale, nxt[1]*scale),
                "outward rounding")
    require(boxes[0][0] < path[-1][0] <= path[-1][1] < boxes[0][1], "basin entry")
    ordered = sorted(boxes)
    require(all(x[1] < y[0] for x, y in zip(ordered, ordered[1:])), "primitive period")
    bound = F(1)
    for i, box in enumerate(boxes):
        lo, hi = box
        require(0 < lo < hi and (hi < 1 if i % 2 == 0 else lo > 1), "alternation")
        require(min((1-lo**2)**2, (1-hi**2)**2) > F(1, 125), "defect floor")
        a, b, lipschitz = image(box)
        target = boxes[(i+1) % 4]
        require(target[0] < a < b < target[1], "cycle enclosure")
        bound *= lipschitz
    require(bound < F(1, 5), "four-step Lipschitz bound")


def flat(row, root_rank):
    schema(row, "flat", "rank after5 steps_to_half_lower_bound")
    r, k = row["rank"], row["steps_to_half_lower_bound"]
    require(type(r) is int and r == root_rank**2 and type(k) is int and 0 <= k < 32,
            "flat spectrum")
    s = F(1, root_rank)
    require(s * F(3, 2)**k >= F(1, 2) and (k == 0 or s * F(3, 2)**(k-1) < F(1, 2)),
            "half-height bound")
    for _ in range(5):
        s = (3*s-s**3)/2
    require(row["after5"] == str(s*s), "five-step slowdown")


def check(records):
    require(type(records) is list and len(records) == 18, "dynamics count")
    residual(records[0], 2)
    residual(records[1], 3)
    for i, x in enumerate([0, F(1, 3), F(5, 3), 2, F(5, 2)]):
        orbit(records[i+2], "cubic", C3, x, 6)
    orbit(records[7], "quintic", C5, F(2, 3), 5)
    orbit(records[8], "steep", MU, 1, 5)
    orbit(records[9], "period2", PAIR, F(3, 5), 3)
    period4(records[10])
    for row, root in zip(records[11:], [2, 4, 16, 64, 256, 4096, 65536], strict=True):
        flat(row, root)
    bands()
