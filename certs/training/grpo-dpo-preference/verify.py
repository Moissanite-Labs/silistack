"""Check the committed certificates independently of the producer."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


class Invalid(ValueError):
    """A certificate failed a specific proof obligation."""


def check(condition, reason):
    if not condition:
        raise Invalid(reason)


def fields(row, names):
    check(type(row) is dict and row.keys() == set(names.split()), "field set")


def rational(value):
    check(type(value) is str, "rational must be a string")
    try:
        result = Q(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise Invalid("invalid rational") from exc
    check(str(result) == value, "noncanonical rational")
    return result


def vector(values, size):
    check(type(values) is list and len(values) == size, "vector shape")
    return [rational(x) for x in values]


def dpo(row):
    fields(row, "policy reference beta shift rewards margin swapped gradient weight")
    w, l = vector(row["policy"], 2)
    u, v = vector(row["reference"], 2)
    b, c = rational(row["beta"]), rational(row["shift"])
    check(b > 0 and max(w, l, u, v) <= 0, "log scores or temperature")
    a, z = vector(row["rewards"], 2)
    check(a + b * u == c + b * w and z + b * v == c + b * l, "implicit rewards")
    m = rational(row["margin"])
    check(m == a - z == b * ((w - l) - (u - v)), "partition cancellation")
    check(rational(row["swapped"]) == b * ((l - w) - (v - u)) == -m, "swap")

    # Affine differences are exact derivatives. Vary the shared shift too.
    dw, dl = vector(row["gradient"], 2)
    for x, y, h in ((1, 0, 3), (0, 1, -7), (0, 0, 1)):
        shifted = b * (w + x - u) + c + h - (b * (l + y - v) + c + h)
        check(shifted - m == x * dw + y * dl, "margin differential")
    if (w, l) == (u, v):
        check(m == 0, "reference tie")
    if m == 0:
        # d[-log sigmoid(m)]/dm = -1/(1+exp(m)), and exp(0) = 1.
        weight = rational(row["weight"])
        check(2 * weight == 1 and (-weight * dw, -weight * dl) == (-b / 2, b / 2),
              "tie gradient")
    else:
        check(row["weight"] is None, "nonzero margin has no rational weight")


def group(row):
    fields(row, "rewards lengths cap mean centered energy variance grpo_sq dr")
    sizes, cap = row["lengths"], row["cap"]
    check(type(sizes) is list and len(sizes) >= 2 and type(cap) is int, "group shape")
    check(all(type(n) is int and 0 < n <= cap for n in sizes), "length domain")
    g = len(sizes)
    rewards = vector(row["rewards"], g)
    mean = rational(row["mean"])
    centered = vector(row["centered"], g)
    check(all(a + mean == r for a, r in zip(centered, rewards)), "translation")
    check(sum(centered) == 0 and sum(rewards) == g * mean, "conservation")
    energy, var = rational(row["energy"]), rational(row["variance"])
    check(energy == sum(r * r for r in rewards) - g * mean**2, "second moment")
    check(energy == sum(a * a for a in centered) == g * var >= 0, "energy")
    check((energy == 0) == (len(set(rewards)) == 1), "unanimity iff zero")
    dr = vector(row["dr"], g)
    check(all(cap * d == a for d, a in zip(dr, centered)), "constant normalization")
    if not var:
        check(not any(centered) and not any(dr) and row["grpo_sq"] is None,
              "0/0 must be marked singular")
    else:
        sq = vector(row["grpo_sq"], g)
        check(all(s * n * n * var == a * a for s, n, a in zip(sq, sizes, centered)),
              "per-token squared coefficients")
        check(sum(s * n * n for s, n in zip(sq, sizes)) == g, "unit mean square")


def ppo(row):
    fields(row, "ratio eps advantage clipped raw objective active left right")
    r, e, a = map(rational, (row["ratio"], row["eps"], row["advantage"]))
    check(r > 0 and 0 < e < 1, "PPO domain")
    raw, obj, c = map(rational, (row["raw"], row["objective"], row["clipped"]))
    lo, hi = 1 - e, 1 + e
    check(c == (lo if r < lo else hi if r > hi else r), "projected ratio")
    # A single hinge, with the sign of A selecting the only relevant boundary.
    excess = a * (r - 1) - abs(a) * e
    check(raw == a * r and raw - obj == max(0, excess), "hinge penalty")
    check(obj == min(raw, a * c) <= raw, "pessimism")
    active = (a > 0 and r > hi) or (a < 0 and r < lo)
    check(row["active"] is active and active == (obj < raw), "strict mask")
    left, right = rational(row["left"]), rational(row["right"])
    check(left == (0 if active or (a < 0 and r == lo) else a), "left derivative")
    check(right == (0 if active or (a > 0 and r == hi) else a), "right derivative")
    if (a > 0 and r < lo) or (a < 0 and r > hi):
        check(left == right == a and obj == raw, "adverse side must stay linear")


def log_bounds(r):
    """Factor r into 16 ratios. Bound each log by rational functions."""
    low = high = Q(0)
    product = Q(1)
    for i in range(16):
        t = (16 + (i + 1) * (r - 1)) / (16 + i * (r - 1))
        product *= t
        # For t >= 1, 2(t-1)/(t+1) <= log(t) <= (t - 1/t)/2.
        # Taking reciprocals reverses the roles for t < 1.
        a, b = 2 * (t - 1) / (t + 1), (t - 1 / t) / 2
        low += min(a, b)
        high += max(a, b)
    check(product == r and low <= high, "log factorization")
    return low, high


def kl(row):
    fields(row, "ratio log k1 k3")
    r = rational(row["ratio"])
    check(r > 0, "log domain")
    lo, hi = log_bounds(r)
    check(vector(row["log"], 2) == [lo, hi], "log enclosure")
    a, b = vector(row["k1"], 2)
    c, d = vector(row["k3"], 2)
    check(a + hi == b + lo == 0 and c - a == d - b == r - 1, "estimator bounds")
    if r == 1:
        check(a == b == c == d == 0, "KL tie")
    else:
        check((b < 0 if r > 1 else a > 0), "sample k1 sign")
        check(hi < r - 1 and 0 < c <= d, "strict k3 bound")


def decoded(bits, p):
    """Finite nonnegative value, with the infinity code extended to 2^128."""
    exponent, fraction = divmod(bits, 1 << (p - 1))
    if exponent == 0:
        return fraction * Q(2)**(-125 - p)
    return (1 + Q(fraction, 1 << (p - 1))) * Q(2)**(exponent - 127)


def rounding_cell(x, bits, p):
    """Test membership in a rounding cell without implementing a quantizer."""
    infinity = 255 << (p - 1)
    check(type(bits) is int and 0 <= bits <= infinity and x >= 0, "encoding")
    value = decoded(bits, p)
    if bits:
        lower = (decoded(bits - 1, p) + value) / 2
        check(x > lower or (x == lower and bits % 2 == 0), "lower midpoint")
    if bits == infinity:
        return None
    upper = (value + decoded(bits + 1, p)) / 2
    check(x < upper or (x == upper and bits % 2 == 0), "upper midpoint")
    return value


def precision(row):
    check(type(row) is dict and "p" in row and "kind" in row, "precision header")
    p = row["p"]
    check(type(p) is int and p in (8, 24), "precision")
    if row["kind"] == "overflow":
        fields(row, "p kind logs exp_bits extreme_log magnitude_bits")
        w, v = vector(row["logs"], 2)
        check((w, v) == (-1, -90), "finite log inputs")
        # Both scores and their difference are small exact integers. Prove
        # exp(w-v) > 2^128 using a log bound instead of an exponential series.
        lo, hi = log_bounds(Q(2))
        check(88 < 127 * lo and 128 * hi < w - v, "exponential threshold")
        check(rounding_cell(Q(2**128), row["exp_bits"], p) is None, "exp overflow")
        magnitude = -rational(row["extreme_log"])
        check(magnitude == 2**128 and rounding_cell(magnitude, row["magnitude_bits"], p)
              is None, "unrepresentable log input")
    elif row["kind"] == "collapse":
        fields(row, "p kind rewards reward_bits eps eps_bits")
        a, b = vector(row["rewards"], 2)
        codes = row["reward_bits"]
        check(type(codes) is list and len(codes) == 2, "reward encodings")
        check(a == 1 and b - a == Q(1, 2**p), "reward half step")
        check(rounding_cell(a, codes[0], p) == rounding_cell(b, codes[1], p) == 1,
              "jitter erased")
        eps = rational(row["eps"])
        check(eps == Q(2)**(-126 - p) and rounding_cell(eps, row["eps_bits"], p) == 0,
              "positive epsilon lost to underflow")
    else:
        fields(row, "p kind std eps eps_bits exact sum_bits coefficient_bits")
        s, eps = rational(row["std"]), rational(row["eps"])
        check(row["kind"] == "drift" and s in (1, Q(1, 65536)) and eps > 0,
              "drift inputs")
        exact = rational(row["exact"])
        check(exact * (s + eps) == s, "real coefficient")
        e = rounding_cell(eps, row["eps_bits"], p)
        check(e is not None and e > 0, "epsilon representation")
        denominator = rounding_cell(s + e, row["sum_bits"], p)
        check(denominator is not None and denominator >= s, "rounded denominator")
        result = rounding_cell(s / denominator, row["coefficient_bits"], p)
        check(result is not None and result != exact, "coefficient drift")
        if e <= s / 2**p:
            check(denominator == s and result == 1 > exact, "epsilon absorbed")
        if eps == s / 2**p:
            direct = rounding_cell(exact, row["coefficient_bits"] - 1, p)
            check(direct == 1 - Q(1, 2**p) < result, "extra rounding step")


# Counts and output fields are part of the verification contract. The verifier
# never imports the generator or executes code from a record.
SUITES = {
    "dpo": (384, dpo, "rewards margin swapped gradient weight"),
    "groups": (171, group, "mean centered energy variance grpo_sq dr"),
    "kl": (103, kl, "log k1 k3"),
    "ppo": (470, ppo, "clipped raw objective active left right"),
    "precision": (24, precision, "exp_bits magnitude_bits reward_bits eps_bits "
                  "exact sum_bits coefficient_bits"),
}


def load():
    files = {f"{name}.jsonl" for name in SUITES}
    check({f.name for f in DATA.iterdir()} == files | {"SHA256SUMS"}, "data inventory")
    manifest = (DATA / "SHA256SUMS").read_bytes().splitlines(keepends=True)
    check(len(manifest) == len(files), "manifest length")
    suites = {}
    for line, filename in zip(manifest, sorted(files)):
        contents = (DATA / filename).read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        check(line == f"{digest}  data/{filename}\n".encode("ascii"), f"{filename} digest")
        name = filename.split(".")[0]
        count, validate, _ = SUITES[name]
        lines = contents.splitlines(keepends=True)
        check(len(lines) == len(set(lines)) == count, f"{filename} coverage")
        rows = []
        for index, raw in enumerate(lines, 1):
            try:
                row = json.loads(raw)
                canonical = json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False)
                check((canonical + "\n").encode("ascii") == raw, "noncanonical JSON")
                validate(row)
            except ValueError as exc:
                raise Invalid(f"{filename} row {index} failed ({exc})") from exc
            rows.append(row)
        suites[name] = rows
    return suites


def witnesses(data):
    pairs = {(tuple(d["policy"]), tuple(d["reference"]), d["beta"], d["shift"]):
             (d["margin"], d["gradient"], d["weight"]) for d in data["dpo"]}
    for (p, q, beta, shift), (margin, gradient, weight) in pairs.items():
        check(pairs[p, q, beta, "0"] == (margin, gradient, weight), "shift invariance")
        check(rational(pairs[p[::-1], q[::-1], beta, shift][0]) == -rational(margin),
              "paired swap")
    check(any(p == q for p, q, _, _ in pairs), "reference coverage")

    groups = data["groups"]
    for value in ("0", "1"):
        check(any(set(g["rewards"]) == {value} and g["grpo_sq"] is None
                  for g in groups), "pass/fail singular witness")
    for k in (1, 8, 24, 30, 53, 100):
        delta = Q(1, 2**k)
        for base in (0, 1):
            jitter = next(g for g in groups if g["rewards"] == [str(base), str(base + delta)])
            check(jitter["grpo_sq"] == ["1", "1"] and jitter["cap"] == 1
                  and vector(jitter["dr"], 2) == [-delta / 2, delta / 2], "jitter gain")
    for sign in (1, -1):
        pair = next(g for g in groups if g["rewards"] == [str(sign), str(-sign)]
                    and g["lengths"] == [2, 8])
        short, long = vector(pair["grpo_sq"], 2)
        check(short == 16 * long == Q(1, 4), "length bias in either direction")
        check(vector(pair["dr"], 2) == [Q(sign, 8), Q(-sign, 8)], "length-neutral factor")
        # Independent orthogonal unit score vectors, one per token. Squared
        # Euclidean norms add. In contrast the L1 masses both equal one.
        check(2 * short == Q(1, 2) > 8 * long == Q(1, 8), "response squared norms")
        check(2**2 * short == 8**2 * long == 1, "response absolute masses")

    regions = set()
    for row in data["ppo"]:
        r, e, a = map(rational, (row["ratio"], row["eps"], row["advantage"]))
        cuts = [1 - e, 1 + e]
        region = sum((r > x) + (r >= x) for x in cuts)
        regions.add(((a > 0) - (a < 0), region))
    check(len(regions) == 15, "all advantage signs and ratio regions")
    ratios = {rational(d["ratio"]) for d in data["kl"]}
    check({Q(1), Q(2), Q(1, 2), Q(3, 2)} <= ratios, "KL witnesses")
    # q=(1/2,1/2), p=(1/4,3/4) have E_q[k3-k1] = 0 exactly.
    check(sum((r - 1) / 2 for r in (Q(1, 2), Q(3, 2))) == 0, "control variate")
    for p in (8, 24):
        rows = [d for d in data["precision"] if d["p"] == p]
        check({d["kind"] for d in rows} == {"overflow", "collapse", "drift"},
              "precision witnesses")
        check(any(d.get("std") == "1" and d["eps"] == "1/100000000" for d in rows),
              "small stabilizer")


def corrupt(value, index):
    if type(value) is list:
        changed = value.copy()
        i = index % len(value)
        changed[i] = corrupt(value[i], index)
        return changed
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value ^ 1
    if value is None:
        return "0"
    return str(rational(value) + 1)


def reject(validate, row, label):
    try:
        validate(row)
    except Invalid:
        return
    raise Invalid(f"surviving mutation ({label})")


def mutations(data):
    # Attack the semantic checks directly, bypassing the digest and JSON checks.
    total = 0
    for name, (_, validate, outputs) in SUITES.items():
        for index, row in enumerate(data[name]):
            for field in outputs.split():
                if field in row:
                    change = {field: corrupt(row[field], index)}
                    reject(validate, row | change, f"{name}[{index}].{field}")
                    total += 1
    tie = data["dpo"][0]
    pair = next(g for g in data["groups"] if g["rewards"] == ["1", "-1"])
    boundary = next(r for r in data["ppo"] if r["left"] != r["right"])
    for validate, row, change in (
        (dpo, tie, {"shift": "1"}),
        (dpo, tie, {"beta": "0"}),
        (dpo, tie, {"weight": "2/4"}),
        (dpo, tie, {"gradient": ["0", "0"]}),
        (group, pair, {"centered": ["2", "-2"]}),
        (group, pair, {"lengths": [0, 8]}),
        (group, pair, {"cap": True}),
        (group, pair, {"dr": ["1/2", "-1/8"]}),
        (group, pair, {"rewards": ["1"]}),
        (ppo, boundary, {"active": True}),
        (ppo, boundary, {"active": 0}),
        (ppo, boundary, {"eps": "1"}),
        (ppo, boundary, {"ratio": "0"}),
        (kl, data["kl"][0], {"ratio": "-1"}),
        (kl, data["kl"][0], {"log": ["1/0", "1"]}),
        (precision, data["precision"][0], {"p": 11}),
        (precision, data["precision"][0], {"unknown": 1}),
    ):
        reject(validate, row | change, str(change))
        total += 1
    return total


def integer(x):
    check(x.denominator == 1, "inexact native scaling")
    return x.numerator


def native_records(data):
    # Clear denominators exactly. Large rational cases stay in the Python suite.
    groups, samples = [], []
    for row in data["groups"]:
        g = len(row["lengths"])
        rewards = vector(row["rewards"], g)
        scale = lcm(*(r.denominator for r in rewards))
        scaled = [integer(r * scale) for r in rewards]
        if g <= 1024 and all(-2**31 <= x < 2**31 for x in scaled):
            out = [integer(a * g * scale) for a in vector(row["centered"], g)]
            groups.append([g, *scaled, *out])
    for row in data["ppo"]:
        r, e, a = map(rational, (row["ratio"], row["eps"], row["advantage"]))
        unit = lcm(r.denominator, e.denominator)
        radius, ratio = integer(e * unit), integer(r * unit)
        if max(unit + radius, ratio) < 2**31 and -2**31 <= a.numerator < 2**31:
            out = integer(rational(row["objective"]) * unit * a.denominator)
            samples.append([unit, radius, ratio, a.numerator, out, int(row["active"])])
    check(groups and samples, "native fixture coverage")
    return groups, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write checked native fixtures")
    options = parser.parse_args()
    data = load()
    witnesses(data)
    killed = mutations(data)
    groups, samples = native_records(data)
    if options.export:
        with options.export.open("w", encoding="ascii", newline="\n") as stream:
            print(len(groups), len(samples), file=stream)
            for record in groups + samples:
                print(*record, file=stream)
    print("verified", *(f"{name}={len(rows)}" for name, rows in data.items()),
          f"total={sum(map(len, data.values()))} mutations_rejected={killed}")
    print(f"native export groups={len(groups)} ppo={len(samples)}")


if __name__ == "__main__":
    main()
