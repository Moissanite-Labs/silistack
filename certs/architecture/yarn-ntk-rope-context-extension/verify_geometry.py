"""Check the geometry file independently using interval and integer identities."""

from fractions import Fraction as F
import json
from math import gcd
from pathlib import Path
import sys

FILE = Path(__file__).resolve().parent / "data" / "geometry.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def reject(token):
    raise ValueError(f"unexpected token {token}")


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


def fields(record, names):
    require(type(record) is dict and record.keys() == set(names.split()), "field set")


def array(value, size):
    require(type(value) is list and len(value) == size, "array length")
    return value


def integer(value):
    require(type(value) is int, "integer expected")
    return value


def fraction(value):
    require(type(value) is str and 1 <= len(value) <= 1024
            and all(ch in "0123456789/-" for ch in value), "fraction string expected")
    q = F(value)
    require(str(q) == value, "non-canonical fraction")
    return q


def interval(values):
    lo, hi = map(fraction, array(values, 2))
    require(lo <= hi, "reversed endpoints")
    return lo, hi


def check_pi(values):
    # tan(atan(1/2) + atan(1/3)) = 1. Bound each by consecutive partial sums.
    lo, hi = interval(values)
    lower = upper = 0
    for q, terms in ((2, 96), (3, 64)):
        t = F(4, q)
        for k in range(terms):
            lower += t / (2*k+1)
            t /= -q*q
        upper += t / (2*terms+1)
    require(3 < lo < lower < lower + upper < hi < 4, "pi bounds")
    require(hi - lo == F(1, 10**50) and (lo*10**50).denominator == 1, "pi precision")
    return lo, hi


def product(left, right):
    """Multiply Gaussian integer numerators and their positive denominators."""
    a, b, c = left
    x, y, z = right
    return a*x - b*y, a*y + b*x, c*z


def transpose(rotation):
    a, b, c = rotation
    return a, -b, c


def power(step, m):
    base = transpose(step) if m < 0 else step
    out = (1, 0, 1)
    n = abs(m)
    while n:
        if n & 1:
            out = product(out, base)
        base = product(base, base)
        n >>= 1
    return out


def check_rotations(row, rate):
    u, v = map(integer, array(row["step"], 2))
    require(u > 0 and v > 0 and gcd(u, v) == 1 and u*rate == 2*v, "Cayley parameter")
    step = (u*u-v*v, 2*u*v, u*u+v*v)
    powers = {m: power(step, m) for m in range(-10, 11)}
    for a, b, c in powers.values():
        # The two columns are perpendicular by construction. Test their length,
        # positive orientation and the norm of a non-axis-aligned vector.
        require(a*a + b*b == c*c and c > 0, "orthogonality and determinant")
        require((2*a + 3*b)**2 + (2*b - 3*a)**2 == 13*c*c, "squared norm")
    for m in range(-5, 6):
        for n in range(-5, 6):
            a, b, c = product(transpose(powers[n]), powers[m])
            x, y, z = powers[m-n]
            require((a*z, b*z) == (c*x, c*y), "relative rotation")
    # <R(5-3) (2,-3), (-5,7)> with the rotation on the query alone.
    a, b, c = powers[2]
    require(fraction(row["dot"]) * c == -31*a - b, "relative dot product")


def check_crossing(entry, theta, length, limit, pi):
    lo, hi = pi
    j = 1
    while j*hi < 2*length*theta:
        j += 1
    require(1 <= j <= 4 and 2*length*theta < j*lo, "training quadrant")
    if entry is None:
        require(2*limit*theta < j*lo, "missing crossing")
        return "stays"
    boundary, m = map(integer, array(entry, 2))
    require(j == boundary and length < m <= limit, "boundary index or position")
    require(2*(m-1)*theta < j*lo and j*hi < 2*m*theta < (j+1)*lo, "first crossing")
    return "new" if j < 4 else "wrap"


def coefficient(r, alpha, beta):
    require(0 < alpha < beta, "ramp thresholds must be positive and ordered")
    if r <= alpha:
        return F(0)
    if r >= beta:
        return F(1)
    return 1 - F(beta-r, beta-alpha)


def check_table(table, config, pi):
    fields(table, "base dimension length scale pairs")
    base, count, length, scale = config
    require((fraction(table["base"]), integer(table["dimension"]), integer(table["length"]),
             fraction(table["scale"])) == (base, 2*count, length, scale), "configuration")
    limit = length * scale
    require(scale > 1 and limit.denominator == 1, "extended length")
    rows = array(table["pairs"], count)
    previous = None
    counts = dict.fromkeys(("high", "ramp", "low", "new", "wrap", "stays"), 0)
    for i, row in enumerate(rows):
        fields(row, "i theta cycles band linear gamma rate enclosure crossing step dot")
        theta = fraction(row["theta"])
        require(integer(row["i"]) == i and theta > 0 and theta**count * base**i == 1,
                "positive base root")
        rlo, rhi = interval(row["cycles"])
        require(2*rlo*pi[1] == 2*rhi*pi[0] == length*theta, "wavelength enclosure")
        r = length*theta/sum(pi)
        g0, g, g1 = (coefficient(t, 1, 32) for t in (rlo, r, rhi))
        require(fraction(row["gamma"]) == g and 0 <= g0 <= g <= g1 <= 1, "ramp value")
        linear = fraction(row["linear"])
        require(0 < linear < theta and (2*linear - linear)*scale == 2*theta - theta,
                "linear local separation")
        require(limit*linear == length*theta, "linear coverage")
        rate = fraction(row["rate"])
        lo, hi = interval(row["enclosure"])
        for value, weight in ((lo, g0), (rate, g), (hi, g1)):
            require(value*scale == theta*(1 + (scale-1)*weight), "ramp identity")
        require(linear <= lo <= rate <= hi <= theta, "frequency bounds")
        if previous is not None:
            prev_lo, prev_g0 = previous
            require(hi < prev_lo and g1 <= prev_g0, "strict frequency order")
        previous = lo, g0
        if rlo >= 32:
            band = "high"
            require(lo == theta, "local preservation")
        elif rhi <= 1:
            band = "low"
            require(hi*limit == length*theta, "low band coverage")
            counts[check_crossing(row["crossing"], theta, length, limit, pi)] += 1
        else:
            band = "ramp"
            require(1 < rlo < rhi < 32 and linear < lo < hi < theta, "strict interpolation")
        require(row["band"] == band, "band classification")
        require(band == "low" or row["crossing"] is None, "spurious boundary")
        counts[band] += 1
        check_rotations(row, rate)
    require(rows[0]["band"] == "high" and min(counts[b] for b in ("low", "ramp")) > 0,
            "missing band")
    return counts


def check_inversion(witness, rows):
    fields(witness, "indices enclosures")
    indices = list(map(integer, array(witness["indices"], 2)))
    require(indices == [4, 5], "inversion indices")
    boxes = list(map(interval, array(witness["enclosures"], 2)))
    for i, box in zip(indices, boxes):
        theta = fraction(rows[i]["theta"])
        # With reversed thresholds the clamped weight is the complement.
        lo, hi = interval(rows[i]["enclosure"])
        require(box == (theta*33/32 - hi, theta*33/32 - lo), "reversed ramp")
    require(boxes[0][1] < boxes[1][0], "no strict inversion")


def verify(data):
    doc = json.loads(data, object_pairs_hook=unique, parse_float=reject, parse_constant=reject)
    fields(doc, "alpha beta pi tables inverted")
    require((integer(doc["alpha"]), integer(doc["beta"])) == (1, 32), "standard ramp")
    for r, expected in ((0, 0), (1, 0), (F(33, 2), F(1, 2)), (32, 1), (33, 1)):
        require(coefficient(r, 1, 32) == expected, "clamping at band edges")
    pi = check_pi(doc["pi"])
    configs = [(65536, 16, 4096, F(32)), (531441, 12, 4096, F(8)),
               (F(282429536481, 16777216), 24, 4096, F(64)), (4096, 12, 2048, F(3, 2))]
    tables = array(doc["tables"], len(configs))
    totals = {}
    for table, config in zip(tables, configs):
        for name, count in check_table(table, config, pi).items():
            totals[name] = totals.get(name, 0) + count
    check_inversion(doc["inverted"], tables[0]["pairs"])
    return totals


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("expected at most one certificate path")
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else FILE
    result = verify(path.read_bytes())
    total = sum(result[key] for key in ("high", "ramp", "low"))
    print(f"geometry OK {result}, {total} rotations, {121*total} offset products, 1 inversion")
