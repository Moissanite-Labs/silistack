"""Check exact KL, high-temperature and entropy certificates independently."""

import json
from copy import deepcopy
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_rational(value):
    require(type(value) is str, "expected rational string")
    number = Q(value)
    require(str(number) == value, "noncanonical rational")
    return number


def vector(items, *, integral=False):
    require(type(items) is list and 2 <= len(items) <= 10, "bad class count")
    if integral:
        require(all(type(x) is int for x in items), "expected integer vector")
        return items
    return [parse_rational(x) for x in items]


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def fields(row, **expected):
    require(row.keys() == expected.keys(), "unexpected or missing field")
    for key, value in expected.items():
        # Separate integer, boolean, decimal and fractional-string encodings.
        require(wire(row[key]) == wire(value), f"wrong {key}")


def log_bounds(x, terms):
    """Enclose ln(x) on [1,2] by a positive series with geometric tail."""
    require(1 <= x <= 2, "log range reduction")
    w = (x - 1) / (x + 1)
    term = 2 * w
    lower = Q(0)
    for odd in range(1, 2 * terms, 2):
        lower += term / odd
        term *= w * w
    return lower, lower + term / ((2 * terms + 1) * (1 - w * w))


@lru_cache(maxsize=None)
def log_two(terms):
    return log_bounds(Q(2), terms)


def exponent(ratio):
    k = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    require(Q(2) ** k == ratio, "ratio outside the exact log2 domain")
    return k


def directed(p, q, powers, distance):
    low, high = log_two(12)
    bits = Q(0)
    pearson = Q(0)
    for x, y, k in zip(p, q, powers):
        # Local Bregman gap x ln(x/y) - x + y. Summing cancels the affine part.
        gap = x * k * (low if k >= 0 else high) - x + y
        require(gap >= 0 and (gap == 0) == (x == y), "local Gibbs inequality")
        bits += x * k
        pearson += (x - y)**2 / y
    require(bits >= 0 and (bits == 0) == (p == q), "Gibbs equality")
    require(distance**2 <= 2 * bits * low, "Pinsker lower bound")
    require(bits * high <= pearson, "Pearson upper bound")
    return bits, pearson


def distributions(row):
    p, q = vector(row["p"]), vector(row["q"])
    require(len(p) == len(q) and min(p + q) > 0, "invalid support")
    require(sum(p) == sum(q) == 1, "invalid normalization")
    return p, q


def pairs(row):
    p, q = distributions(row)
    k = [exponent(x / y) for x, y in zip(p, q)]
    distance = sum(abs(x - y) for x, y in zip(p, q))
    f, pq = directed(p, q, k, distance)
    r, qp = directed(q, p, [-e for e in k], distance)
    fields(row, p=p, q=q, k=k, f=f, r=r, d=abs(f - r), l1=distance, chi_pq=pq, chi_qp=qp)
    return p == q, f != r, any(x.denominator & (x.denominator - 1) for x in p + q)


def reduce_ratio(x):
    k = x.numerator.bit_length() - x.denominator.bit_length()
    if Q(2) ** k > x:
        k -= 1
    return k, x / Q(2) ** k


def fixed_log(y, bits):
    """Enclose 2^bits ln(y) by summing x^i/i for x = 1 - 1/y <= 1/2.

    Flooring the scaled powers at each step costs less than two units by
    geometric decay. Each floored term therefore loses less than three.
    The scaled tail after bits terms is at most 1/(bits+1).
    """
    require(1 <= y <= 2, "log range reduction")
    num, den = y.numerator - y.denominator, y.numerator
    if not num:
        return 0, 0
    power = 1 << bits
    lower = 0
    for i in range(1, bits + 1):
        power = power * num // den
        lower += power // i
    return lower, lower + 3 * bits + 1


def nats_floor(p, q):
    bits = 128
    l2, h2 = fixed_log(Q(2), bits)
    low = high = Q(0)
    for x, y in zip(p, q):
        k, reduced = reduce_ratio(x / y)
        lo, hi = fixed_log(reduced, bits)
        low += x * (lo + min(k * l2, k * h2))
        high += x * (hi + max(k * l2, k * h2))
    low /= 1 << bits
    high /= 1 << bits
    pinsker = sum(abs(x - y) for x, y in zip(p, q)) ** 2 / 2
    pearson = sum((x - y) ** 2 / y for x, y in zip(p, q))
    require(pinsker <= low <= high <= pearson, "rational KL bounds")
    require((low == 0) == (p == q), "rational KL strictness")
    scale = 1 << 64
    result = (low * scale) // 1
    require(high * scale < result + 1, "KL floor unresolved")
    return result


def rational(row):
    p, q = distributions(row)
    require(len(p) <= 7, "rational class count")
    f, r = nats_floor(p, q), nats_floor(q, p)
    fields(row, p=p, q=q, f=f, r=r)
    distance = sum(abs(x - y) for x, y in zip(p, q))
    nonpower = any(reduce_ratio(x / y)[1] != 1 for x, y in zip(p, q))
    return p == q, 0 < distance <= Q(1, 512), nonpower and f != r


def centered(z):
    mean = sum(z) / len(z)
    return [x - mean for x in z]


def jets(z, shift):
    """Differentiate p_i' = p_i (z_i - E_p[z]) at the uniform law."""
    n = len(z)
    c = centered(z)
    v = sum(x * x for x in c) / n
    moved = [x + shift for x in z]
    require(centered(moved) == c, "translation changed centered logits")
    for i, j in combinations(range(n), 2):
        # This difference times beta is the log probability ratio at any beta.
        require(moved[i] - moved[j] == z[i] - z[j], "translation changed odds")
    result = [[Q(1, n), x / n, (x * x - v) / (2 * n)] for x in c]
    # Independently differentiate the quotient in the translated gauge.
    mean = sum(moved) / n
    moment = sum(x**2 for x in moved) / n
    first = [(x - mean) / n for x in moved]
    second = [(x**2 - moment) / (2*n) - mean * d for x, d in zip(moved, first)]
    require([r[1] for r in result] == first and [r[2] for r in result] == second,
            "translation changed a gradient coefficient")
    require([sum(column) for column in zip(*result)] == [1, 0, 0], "jet mass")
    return result


def log_tail(coefs):
    # The common constant log(1/K) cancels in each log ratio.
    a, b, c = coefs
    return b / a, c / a - (b / a) ** 2 / 2


def kl_quadratic(pt, ps):
    linear = quadratic = Q(0)
    for p, q in zip(pt, ps):
        require(p[0] == q[0], "KL constant term")
        u, v = log_tail(p)
        w, x = log_tail(q)
        linear += p[0] * (u - w)
        quadratic += p[0] * (v - x) + p[1] * (u - w)
    require(linear == 0, "KL linear term")
    return quadratic


def taylor(row):
    t, s = vector(row["t"]), vector(row["s"])
    a, b = parse_rational(row["a"]), parse_rational(row["b"])
    n = len(t)
    require(n == len(s), "unequal class counts")
    pt, ps = jets(t, a), jets(s, b)
    g0 = [q[1] - p[1] for p, q in zip(pt, ps)]
    g1 = [q[2] - p[2] for p, q in zip(pt, ps)]
    loss = kl_quadratic(pt, ps)

    delta = [y - x for x, y in zip(t, s)]
    raw = sum(x * x for x in delta)
    center = sum((x - y) ** 2 for x, y in combinations(delta, 2)) / n
    gauge = sum(delta) ** 2 / n
    require(raw == center + gauge and (gauge == 0) == (sum(t) == sum(s)), "gauge")
    require(2 * n * loss == center == sum(x**2 for x in centered(delta)), "KL quadratic")
    require(g0 == [x / n for x in centered(delta)], "MSE gradient")
    require(sum(g0) == sum(g1) == 0, "gradient gauge")
    fields(row, t=t, s=s, a=a, b=b, pt=pt, ps=ps, g0=g0, g1=g1,
           loss=loss, raw=raw, center=center, gauge=gauge)
    return center == 0 < gauge, center > 0, any(g1)


def thermal(u, beta):
    powers = [beta * x for x in u]
    require(all(x.denominator == 1 and abs(x) <= 60 for x in powers), "exponent")
    base = int(min(powers))
    weights = [1 << (int(x) - base) for x in powers]
    total = sum(weights)
    partition = total * Q(2) ** base
    p = [Q(w, total) for w in weights]
    mean = sum(x * w for x, w in zip(u, p))
    var = sum(p[i] * p[j] * (u[i] - u[j]) ** 2 for i, j in combinations(range(len(u)), 2))
    require((var > 0) == (min(u) < max(u)), "variance strictness")

    target = u.index(max(u))
    mass = 1 - p[target]
    dark = [(w, x) for i, (w, x) in enumerate(zip(p, u)) if i != target]
    dark_mean = sum(w * x for w, x in dark) / mass
    within = sum(w * (x - dark_mean) ** 2 for w, x in dark)
    between = p[target] * mass * (u[target] - dark_mean) ** 2
    require(var == within + between, "variance split")

    # dp/d beta divided by ln(2). Zero total makes the normalizer term vanish.
    tangent = [w * (x - mean) for w, x in zip(p, u)]
    require(sum(tangent) == 0, "probability derivative")
    slope = -sum(d * e for d, e in zip(tangent, powers))
    require(slope == -beta * var <= 0, "entropy derivative")
    if beta == 0:
        require(partition == len(u) and len(set(p)) == 1, "uniform entropy maximum")
    return p, partition, mean, var, slope


def entropy_change(ratio, offset, constant):
    """Prove log2(ratio) + offset is positive, or exactly zero for ties."""
    k, y = reduce_ratio(ratio)
    c = k + offset
    if constant:
        require(y == 1 and c == 0, "constant entropy")
        return
    for terms in (6, 12, 24, 48, 96):
        lower, _ = log_bounds(y, terms)
        lo, hi = log_two(terms)
        if lower + c * (lo if c >= 0 else hi) > 0:
            return
    raise ValueError("strict entropy decrease unproved")


def temperature(row):
    u = vector(row["u"], integral=True)
    lo, hi = parse_rational(row["lo"]), parse_rational(row["hi"])
    require(0 <= lo < hi, "inverse temperatures")
    p, zp, mp, vp, dp = thermal(u, lo)
    q, zq, mq, vq, dq = thermal(u, hi)
    constant = min(u) == max(u)
    entropy_change(zp / zq, hi * mq - lo * mp, constant)
    fields(row, u=u, lo=lo, hi=hi, p=p, q=q, zp=zp, zq=zq,
           mp=mp, mq=mq, vp=vp, vq=vq, dp=dp, dq=dq)
    return constant, lo == 0 and not constant, lo > 0 and not constant


def mutations(row):
    """Corrupt every field, including each of the three Taylor orders."""
    for key, value in row.items():
        columns = range(3) if key in ("pt", "ps") else [None]
        for column in columns:
            bad = deepcopy(row)
            if key in ("a", "b"):
                # Every rational shift is valid. Reject a noncanonical encoding.
                bad[key] = "2/2"
            elif column is not None:
                bad[key][0][column] = str(Q(value[0][column]) + 1)
            elif type(value) is list:
                x = value[0]
                bad[key][0] = x + 1 if type(x) is int else str(Q(x) + 1)
            elif type(value) is int:
                bad[key] = value + 1
            else:
                bad[key] = str(Q(value) + 1)
            yield key, bad
    yield "extra field", dict(row, extra=0)
    if "k" in row:
        yield "non-power ratio", dict(row, p=["1/3", "2/3"], q=["1/2", "1/2"])
        yield "boolean", dict(row, k=[bool(x) for x in row["k"]])


def run(check, expected=256):
    name = check.__name__
    path = Path(__file__).resolve().parent / "data" / f"{name}.jsonl"
    coverage = [False] * 3
    count = 0
    rejected = 0
    with path.open("rb") as stream:
        for count, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                require(type(row) is dict and line == (wire(row) + "\n").encode(), "encoding")
                flags = check(row)
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
                raise ValueError(f"{name} line {count}: {error}") from error
            coverage = [a or b for a, b in zip(coverage, flags)]
            for key, bad in mutations(row):
                try:
                    check(bad)
                except ValueError:
                    rejected += 1
                else:
                    raise ValueError(f"{name} line {count} missed corruption of {key}")
    require(count == expected and all(coverage), f"{name} missing cases")
    print(f"{name} rows={count} mutations_rejected={rejected} PASS")


if __name__ == "__main__":
    for checker in (pairs, taylor, temperature):
        run(checker)
    run(rational, 64)
