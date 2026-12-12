"""Verify activation certificates by branch algebra, polynomial identities and jets."""

from copy import deepcopy
from fractions import Fraction as Q


def check(ok):
    if not ok:
        raise ValueError("activation certificate")


def rational(s):
    check(type(s) is str)
    q = Q(s)
    check(s == str(q))
    return q


class Jet:
    """The pair (a, b) represents a + b ε with ε² = 0."""

    def __init__(self, a, b=0):
        self.a, self.b = Q(a), Q(b)

    def __add__(self, other):
        if isinstance(other, Jet):
            return Jet(self.a + other.a, self.b + other.b)
        return Jet(self.a + other, self.b)

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, Jet):
            return Jet(self.a * other.a, self.b * other.a + self.a * other.b)
        return Jet(self.a * other, self.b * other)

    __rmul__ = __mul__

    def inverse(self):
        return Jet(1 / self.a, -self.b / self.a**2)


def activate(name, t):
    x = t.a
    if name == "relu":
        return t if x > 0 else Jet(0)
    if name == "hard":
        if x <= -3:
            return Jet(0)
        if x >= 3:
            return t
        return (t + 3) * t * Q(1, 6)
    if name == "cubic_gelu":
        if x <= -2:
            return Jet(0)
        if x >= 2:
            return t
        return (t + 2) * (t + 2) * (4 + (-1) * t) * t * Q(1, 32)
    u = t if x <= 0 else -1 * t
    if name == "rational":
        neg = u * (2 + (-2) * u).inverse()
    else:
        check(name == "squared_tail")
        r = (4 + (-1) * u).inverse()
        neg = 8 * u * r * r
    return neg if x <= 0 else t + neg


NAMES = {"hard", "rational", "squared_tail", "cubic_gelu", "relu"}


def point(row):
    check(set(row) == {"kind", "x", "value_slope"} and set(row["value_slope"]) == NAMES)
    x = rational(row["x"])
    for name, pair in row["value_slope"].items():
        f = activate(name, Jet(x, 1))
        corner = (name == "relu" and x == 0) or (name == "hard" and abs(x) == 3)
        check(pair == [str(f.a), None if corner else str(f.b)])
        if name == "hard":
            check((f.a < 0) == (-3 < x < 0))
            if -3 < x < 3:
                check((f.b < 0) == (x < Q(-3, 2)) and (f.b == 0) == (x == Q(-3, 2)))
        if x < 0 and name in {"rational", "squared_tail"}:
            check(f.a < 0)
            if name == "rational":
                check(f.b > 0 and f.a > Q(-1, 2))
            else:
                check((f.b > 0) == (x > -4) and (f.b == 0) == (x == -4))


def batch(row):
    check(set(row) == {"kind", "x", "w", "b", "v", "c", "z", "result",
                       "silu_floor", "gelu_floor"})
    w = list(map(rational, row["w"]))
    x = [list(map(rational, features)) for features in row["x"]]
    b, v = rational(row["b"]), rational(row["v"])
    c = list(map(rational, row["c"]))
    check(w and len(x) == len(c) == len(row["z"]) > 1 and v > 0)
    check(all(len(vec) == len(w) and min(vec) > 0 for vec in x) and min(c) > 0)
    check(set(row["result"]) == NAMES)
    # An inscribed regular hexagon gives pi > 3 sqrt(3)/2 > 5/2.
    # The peak normal density is therefore below 1/sqrt(5) < 9/20.
    check(27 > 25 and Q(1, 5) < Q(9, 20)**2)
    check(len(row["silu_floor"]) == len(row["gelu_floor"]) == len(x))
    for i, value in enumerate(row["z"]):
        t = -rational(value)
        check(0 < t <= Q(1, 2))
        s, g = rational(row["silu_floor"][i]), rational(row["gelu_floor"][i])
        check(s > 0 and (2 - t) * s == (1 - t)**2)
        check(g > 0 and 10 * g == 5 - 9 * t)
    for name, result in row["result"].items():
        check(set(result) == {"output", "dz", "dw", "db", "dv"})
        check(len(result["output"]) == len(result["dz"]) == len(x))
        check(len(result["dw"]) == len(w))
        # Coordinate derivatives of the entire loss, including the outgoing weight.
        for j, gradient in enumerate(result["dw"] + [result["db"], result["dv"]]):
            weights = [Jet(a, int(j == k)) for k, a in enumerate(w + [b, v])]
            loss = Jet(0)
            for i, features in enumerate(x):
                z = sum((p * a for p, a in zip(weights, features)), weights[-2])
                check(str(z.a) == row["z"][i])
                y = weights[-1] * activate(name, z)
                loss += c[i] * y
                if j == 0:
                    dz = activate(name, Jet(z.a, c[i] * v)).b
                    check([str(y.a), str(dz)] == [result["output"][i], result["dz"][i]])
                    check((dz == y.a == 0) if name == "relu" else (y.a < 0 < dz))
            check(rational(gradient) == loss.b)
            check(loss.b == 0 if name == "relu" else loss.b != 0)


def multiply(a, b):
    p = [0] * (len(a) + len(b) - 1)
    for i, s in enumerate(a):
        for j, t in enumerate(b):
            p[i + j] += s * t
    return p


def diff(p):
    return [i * p[i] for i in range(1, len(p))] or [0]


def subtract(a, b):
    n = max(len(a), len(b))
    c = [x - y for x, y in zip(a + [0] * (n - len(a)), b + [0] * (n - len(b)))]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def bound(row):
    check(set(row) == {"kind", "name", "bound", "at", "gap", "slope_numerator"})
    name = row["name"]
    # On the hard interior and on the two rational negative half-lines D > 0.
    polynomials = {"hard": ([0, 3, 1], [6]), "rational": ([0, 1], [2, -2]),
                   "squared_tail": ([0, 8], multiply([4, -1], [4, -1]))}
    check(name in polynomials)
    n, d = polynomials[name]
    lower = rational(row["bound"])
    gap = subtract(n, multiply([lower], d))
    deriv = subtract(multiply(diff(n), d), multiply(n, diff(d)))
    check(gap == list(map(rational, row["gap"])) and deriv == row["slope_numerator"])
    check(lower < 0)
    if name == "rational":
        # Strict gap everywhere. Degree loss gives equality only in the limit.
        check(row["at"] is None and gap == [1] and len(gap) < len(d) and deriv == [2])
        return
    r = rational(row["at"])
    check(r < 0 and (name != "hard" or r > -3))
    check(gap[-1] > 0 and gap == multiply([-r, 1], [-r * gap[-1], gap[-1]]))
    # Both cofactors are positive on the relevant domain.
    cofactor = [12] if name == "hard" else [32, -8]
    check(deriv == multiply([-r, 1], cofactor))


def adam(row):
    check(set(row) == {"kind", "history", "m1", "v1", "corrected", "root", "after"})
    g = row["history"]
    check(g in (-1, 0))
    m = v = 0
    a, b = Q(1, 2), Q(1, 3)
    for t, grad in enumerate((g, 0), start=1):
        m = a * m + (1 - a) * grad
        v = b * v + (1 - b) * grad**2
        if t == 1:
            check(row["m1"] == str(m) and row["v1"] == str(v))
    m, v = m / (1 - a**2), v / (1 - b**2)
    check(row["corrected"] == [str(m), str(v)])
    s = rational(row["root"])
    check(s >= 0 and s * s == v)
    after = rational(row["after"])
    check((after + Q(1, 2)) * (s + Q(1, 6)) == -2 * m)
    check(after == Q(-1, 2) if g == 0 else after > 0)


def verify(row):
    cases = {"batch": batch, "point": point, "bound": bound, "adam": adam}
    check(row["kind"] in cases)
    cases[row["kind"]](row)


def mutations(row):
    if row["kind"] == "point":
        for name in sorted(NAMES):
            for field in (0, 1):
                bad = deepcopy(row)
                pair = bad["value_slope"][name]
                pair[field] = "0" if pair[field] is None else str(Q(pair[field]) + 1)
                yield bad
    elif row["kind"] == "batch":
        for field in ("silu_floor", "gelu_floor"):
            bad = deepcopy(row)
            bad[field][0] = "0"
            yield bad
        for name, values in row["result"].items():
            for key, value in values.items():
                bad = deepcopy(row)
                target = bad["result"][name]
                if isinstance(value, list):
                    target[key][-1] = str(Q(value[-1]) + 1)
                else:
                    target[key] = str(Q(value) + 1)
                yield bad
        bad = deepcopy(row)
        bad["b"] = "1"
        yield bad
    else:
        for key, value in row.items():
            if key in {"kind", "name", "history"}:
                continue
            bad = deepcopy(row)
            if isinstance(value, list):
                bad[key][-1] = value[-1] + 1 if type(value[-1]) is int else str(Q(value[-1]) + 1)
            else:
                bad[key] = "0" if value is None else str(Q(value) + 1)
            yield bad
