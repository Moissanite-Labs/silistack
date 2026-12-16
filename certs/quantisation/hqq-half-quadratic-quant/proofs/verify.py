"""Check optimality, descent and storage certificates without importing the generator."""

from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys


def require(condition, claim):
    if not condition:
        raise ValueError(claim)


def reject_number(token):
    raise ValueError("non-integer JSON number")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def exact(x):
    if type(x) is int:
        return x
    if isinstance(x, str):
        value = Q(x)
        require(value.denominator > 1 and str(value) == x, "non-canonical rational")
        return value
    if isinstance(x, list):
        return [exact(v) for v in x]
    if isinstance(x, dict):
        return {k: exact(v) for k, v in x.items()}
    raise ValueError("only integers and reduced fractions are allowed")


def load(directory, name):
    text = (directory / (name + ".json")).read_text(encoding="ascii")
    return exact(json.loads(text, parse_float=reject_number, parse_constant=reject_number,
                            object_pairs_hook=unique))


def fields(obj, names):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), "unexpected fields")


def errors(w, q, s, z):
    return [v - s*k + s*z for v, k in zip(w, q, strict=True)]


def location(row, w, q, s):
    fields(row, "weights codes scale mean median")
    require((row["weights"], row["codes"], row["scale"]) == (w, q, s), "location inputs")
    n = len(q)
    mu = row["mean"]
    lo, hi = row["median"]
    require(sum(errors(w, q, s, mu)) == 0, "mean normal equation")
    # Optimal breakpoints have no more than half the observations on either side.
    knots = {k - Q(v, s) for k, v in zip(q, w, strict=True)}
    admissible = []
    for t in knots:
        r = errors(w, q, s, t)
        if 2 * max(sum(v < 0 for v in r), sum(v > 0 for v in r)) <= n:
            admissible.append(t)
    require((lo, hi) == (min(admissible), max(admissible)), "full median interval")

    square = sum(x*x for x in errors(w, q, s, mu))
    absolute = sum(map(abs, errors(w, q, s, lo)))
    for t in knots | {mu, Q(lo + hi, 2), lo - 1, hi + 1}:
        r = errors(w, q, s, t)
        require(sum(x*x for x in r) - square == n * (s*(t - mu))**2, "quadratic gap")
        loss = sum(map(abs, r))
        require(loss >= absolute and (loss == absolute) == (lo <= t <= hi), "median gap")


def separation(row, n, m):
    fields(row, "size outlier mean median l1 l2")
    require((row["size"], row["outlier"]) == (n, m), "separation inputs")
    shift = Q(m, n)
    require(row["mean"] == 1 - Q(2, 3)*shift, "mean drift")
    require(row["median"] == [1, 1], "majority anchor")
    require(row["l1"] == dict(inlier_absolute=0, trimmed_absolute=0,
                              huber=m - Q(1, 2)), "median reconstruction")
    inliers = (n - 1)*shift
    require(row["l2"] == dict(inlier_absolute=inliers, trimmed_absolute=inliers,
                              huber=2*inliers - Q(n, 2)), "mean reconstruction")
    for key in row["l1"]:
        require(row["l1"][key] < row["l2"][key], "strict robust separation")


def joint(row):
    fields(row, "codes weights scale zero absolute two_thirds ls_scale ls_zero squared")
    q, w = row["codes"], row["weights"]
    require(q == [0, 0, 1, 1, 1, 2] and w == [Q(k, 9) for k in (-2, -2, 4, 4, 4, 586)],
            "joint design and multiplicities")
    r = errors(w, q, row["scale"], row["zero"])
    require(r == [0]*5 + [64] and row["absolute"] == 64, "joint robust fit")
    require(row["two_thirds"] > 0 and row["two_thirds"]**3 == r[-1]**2, "rational power")
    # With two distinct codes, the intercept and slope are identifiable.
    r = errors(w, q, row["ls_scale"], row["ls_zero"])
    require(row["ls_scale"] > 0 and sum(r) == 0 and
            sum(k*x for k, x in zip(q, r, strict=True)) == 0, "joint normal equations")
    require(row["squared"] == sum(x*x for x in r), "joint squared loss")


def optima(data):
    fields(data, "locations separation joint")
    rows = data["locations"]
    first = [Q(k, 21) for k in (-20, -5, 10)]
    designs = [
        ([7], [2], Q(3, 2)),
        ([0, 1, 2], [0]*3, 1),
        ([10, 1, 2], [0]*3, 1),
        ([Q(-4, 7), 1, 0, Q(1, 3)], [0, 3, 2, 0], Q(2, 3)),
        (first + [-17, 19], list(range(5)), Q(5, 7)),
        (first + [10**24, 10**48], list(range(5)), Q(5, 7)),
    ]
    for row, inputs in zip(rows, designs, strict=True):
        location(row, *inputs)
    require(rows[1]["median"] == [-1]*2 and rows[2]["median"] == [-2]*2,
            "one replacement changes the median")
    require(rows[4]["median"] == rows[5]["median"] == [Q(4, 3)]*2,
            "two replacements preserve the anchored median")
    grid = product((3, 4, 7, 64), (2, Q(37, 3), 2**80))
    for row, (n, k) in zip(data["separation"], grid, strict=True):
        separation(row, n, k*n)
    joint(data["joint"])


def objective(r, e, beta):
    square = sum((x - a)**2 for x, a in zip(r, e, strict=True))
    return sum(map(abs, e)) + Q(beta*square, 2)


def trace(record, w, q, s, beta, z, e, count):
    fields(record, "weights codes scale beta zero auxiliary initial steps")
    require([record[k] for k in ("weights", "codes", "scale", "beta", "zero", "auxiliary")]
            == [w, q, s, beta, z, e], "trajectory inputs")
    require(len(record["steps"]) == count, "trajectory length")
    r = errors(w, q, s, z)
    loss = objective(r, e, beta)
    require(record["initial"] == loss, "initial objective")
    for step in record["steps"]:
        fields(step, "auxiliary zero after_shrink loss margin")
        u, y = step["auxiliary"], step["zero"]
        # A dual subgradient at the proposed minimiser certifies shrinkage,
        # including both ties. This does not reimplement the shrink function.
        dual = [beta*(x - a) for x, a in zip(r, u, strict=True)]
        require(all(abs(g) <= 1 and g*a == abs(a) for g, a in zip(dual, u, strict=True)),
                "shrink subgradient")
        middle = objective(r, u, beta)
        require(middle == step["after_shrink"], "shrink objective")
        slack = sum(abs(a) - g*a for a, g in zip(e, dual, strict=True))
        penalty = Q(beta, 2) * sum((a - b)**2 for a, b in zip(e, u, strict=True))
        require(slack >= 0 and loss - middle == slack + penalty, "shrink descent identity")
        new_r = errors(w, q, s, y)
        require(sum(new_r) == sum(u), "zero-point normal equation")
        require((sum(dual) == 0) == (y == z), "clipped balance")
        require(abs(y - z) <= Q(1, beta*s), "step bound")
        final = objective(new_r, u, beta)
        margin = Q(len(w)*beta, 2) * (s*(y - z))**2
        require(final == step["loss"] and middle - final == step["margin"] == margin,
                "quadratic descent margin")
        require(loss >= final and (loss == final) == (z == y and e == u), "strict descent")
        z, e, r, loss = y, u, new_r, final
    return z, e


def splitting(data):
    fields(data, "mixed ties stationary small large")
    trace(data["mixed"], [Q(-7, 3), Q(1, 2), Q(17, 5), 9, 0], [0, 1, 3, 2, 0],
          Q(4, 3), Q(3, 2), Q(1, 2), [1, -2, 0, Q(1, 5), 0], 8)
    trace(data["ties"], [-2, -1, 0, 1, 2], [0]*5, 1, 1, 0, [0]*5, 2)
    w, q = [12, 0, 0], [0]*3
    point = (Q(-1, 2), [Q(21, 2), 0, 0])
    require(trace(data["stationary"], w, q, 1, 1, *point, 1) == point, "non-median fixed point")
    for row, d in zip(data["small"], (12, 24, 10**30), strict=True):
        z, e = trace(row, w, q, 1, Q(1, d), 0, [0]*3, 2)
        require(z == -4 and e == [0]*3, "small penalty collapse")
    for row, b in zip(data["large"], (2, 2**20, 2**100), strict=True):
        z, _ = trace(row, w, q, 1, b, 2, [0]*3, 1)
        require(b*(z - 2) == -1, "large penalty slowdown")


def nearest(x, word):
    def value(bits):
        exponent = bits >> 10
        significand = (bits & 1023) + (1024 if exponent else 0)
        return Q(significand << max(1, exponent), 1 << 25)

    require(type(word) is int and 0 <= word <= 31743 and 0 <= x <= 65504, "binary16 range")
    y = value(word)
    for adjacent in (word - 1, word + 1):
        if 0 <= adjacent <= 31743:
            distance = abs(x - value(adjacent))
            require(abs(x - y) < distance or (abs(x - y) == distance and word % 2 == 0),
                    "rounding interval or tie parity")
    return y


def storage(data):
    fields(data, "boundary rounding metadata")
    probes = (0, Q(1, 2**25), Q(3, 2**25), Q(1, 2**14), Q(2049, 2048), Q(2051, 2048), 65504)
    for (x, bits), probe in zip(data["boundary"], probes, strict=True):
        require(x == probe, "rounding probe")
        nearest(x, bits)
    case = data["rounding"]
    fields(case, "scale zero scale_bits zero_bits codes weights residuals absolute")
    w, q = case["weights"], case["codes"]
    require(w == [Q(-2, 9), Q(4, 9)] and q == [0, 1], "rounding design")
    require(errors(w, q, case["scale"], case["zero"]) == [0, 0], "exact fit")
    s = nearest(case["scale"], case["scale_bits"])
    z = nearest(case["zero"], case["zero_bits"])
    r = errors(w, q, s, z)
    require(r == case["residuals"] and sum(map(abs, r)) == case["absolute"] == Q(1, 6144),
            "binary16 degradation")
    for row, (b, g) in zip(data["metadata"], product((2, 4), (32, 64, 128)), strict=True):
        fields(row, "bits size plain double")
        require((row["bits"], row["size"]) == (b, g), "metadata layout")
        require(g * row["plain"] == g*b + 2*16, "two half words")
        require(256*g * row["double"] == 256*g*b + 2*(256*8 + 32), "two secondary tables")
        require(row["double"] < row["plain"], "metadata reduction")


def main(directory):
    optima(load(directory, "optima"))
    splitting(load(directory, "splitting"))
    storage(load(directory, "storage"))
    print("Verified witnesses for 7 theorems and 5 counterexamples (20 alternating steps)")


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "certificates"
    try:
        main(base)
    except (ValueError, TypeError, ArithmeticError, KeyError, IndexError) as error:
        raise SystemExit(f"certificate rejected: {error}") from None
