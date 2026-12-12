"""Check the certificates from their defining equations. No producer imports."""

import hashlib
import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"


class Invalid(ValueError):
    """A certificate failed verification."""


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def natural(value):
    require(type(value) is int and value >= 0, "expected nonnegative integer")
    return value


def rational(value):
    require(type(value) is str, "expected rational string")
    try:
        number = Q(value)
    except (ZeroDivisionError, ValueError) as exc:
        raise Invalid("invalid rational") from exc
    require(str(number) == value, "noncanonical rational")
    return number


def vector(parse):
    def read(values):
        require(type(values) is list, "expected array")
        return tuple(map(parse, values))
    return read


# Position lists stay one-based throughout, including compact matrix row labels.
TYPES = {}
for parser, fields in (
    (natural, "c t d ff alpha beta l dense mod layers extra slack m k ways workspace_bytes"),
    (vector(vector(natural)), "shapes"),
    (rational, "tau changed_tau theta ratio rho attention ffn"),
    (vector(natural), "s changed_s capped changed_capped other depth mixed_depth bits"),
    (vector(rational), "x r out changed_out score_out f u grad ungated ungated_grad "
                       "capped_out changed_capped_out other_out mixed_out rounded"),
    (vector(vector(rational)), "a other_a full_a other_full_a"),
):
    TYPES.update(dict.fromkeys(fields.split(), parser))


def decode(name, raw):
    inputs, claims, _ = SUITES[name]
    require(type(raw) is dict and raw.keys() == set(inputs + claims), "field set")
    row = {}
    for field, value in raw.items():
        if field == "future":
            parse = rational if name == "leakage" else vector(rational)
        else:
            parse = TYPES[field]
        row[field] = parse(value)
    return row


def top(scores, chosen, c):
    """Certify optimality by the cut across all selected/dropped pairs."""
    n = len(scores)
    require(1 <= c <= n and len(chosen) == c, "capacity")
    require(0 < chosen[0] and chosen[-1] <= n and
            all(i < j for i, j in zip(chosen, chosen[1:])), "position order")
    for i in chosen:
        for j, score in enumerate(scores, 1):
            if j not in chosen:
                require((scores[i-1], -i) > (score, -j), "rank separation")
    return min(scores[i-1] for i in chosen)


def context(x, chosen, matrix=None):
    """Evaluate the normalized kernel from three running moments and a count."""
    count = 0
    p = q = h = Q(0)
    values = []
    if matrix is not None:
        require(len(matrix) == len(chosen), "attention height")
    for row, i in enumerate(chosen):
        v = x[i-1]
        count += 1
        p += v
        q += v*v
        h += v**3
        z = (1 + v*v)*count - 2*v*p + q
        require(z > 0, "normalizer")
        value = ((1 + v*v)*p - 2*v*q + h) / z
        if matrix is not None:
            weights = matrix[row]
            require(len(weights) == len(chosen) and sum(weights) == 1,
                    "attention width or row sum")
            for w, j in zip(weights, chosen):
                require(w*z == (1 + (v-x[j-1])**2 if j <= i else 0), "attention weight")
            require(sum(w*x[j-1] for w, j in zip(weights, chosen)) == value,
                    "matrix action")
        values.append(1 + value)
    return tuple(values)


def residual(x, r, chosen, out, matrix=None):
    require(len(x) == len(r) == len(out), "residual shape")
    delta = dict(zip(chosen, context(x, chosen, matrix)))
    for i, (v, score, y) in enumerate(zip(x, r, out), 1):
        if i in delta:
            require(y - v == score*delta[i], "routed update")
        else:
            require(y == v, "bypass perturbation")
    return delta


def blocks(b):
    x, r, c, s = b["x"], b["r"], b["c"], b["s"]
    tau = top(r, s, c)
    f = residual(x, r, s, b["out"], b["a"])
    require(tuple(f.values()) == b["f"] and len(f) == c, "compact FFN")
    u = b["u"]
    require(len(u) == len(x), "adjoint shape")
    require(b["ungated"] == tuple(v + f.get(i, 0) for i, v in enumerate(x, 1)),
            "ungated outputs")
    require(b["ungated_grad"] == (0,) * len(x), "ungated path")
    expected = tuple(a*f.get(i, 0) for i, a in enumerate(u, 1))
    require(b["grad"] == expected, "gate gradient")

    # In an open selection cell a one-coordinate perturbation smaller than
    # the boundary gap cannot change membership. Check actual loss secants.
    dropped = [v for i, v in enumerate(r, 1) if i not in s]
    gap = tau - max(dropped) if dropped else Q(1)
    if gap > 0:
        step = gap / 3
        for j, derivative in enumerate(expected):
            moved = r[:j] + (r[j]+step,) + r[j+1:]
            top(moved, s, c)
            change = sum(a*(v + moved[i]*f.get(i+1, 0) - y)
                         for i, (a, v, y) in enumerate(zip(u, x, b["out"])))
            require(change == step*derivative, "loss secant")
    return len(x), c


def costs(b):
    t, c, d, ff, a, beta, l = (b[key] for key in "t c d ff alpha beta l".split())
    require(1 <= c <= t and min(d, ff, a, beta, l) > 0, "cost domain")
    require(b["shapes"] == ((c, d), (c, c), (c, ff), (c, d)), "workspace shapes")
    require(b["workspace_bytes"] == (2*d + c + ff)*c*4, "workspace size")
    rho, dense, mod = Q(c, t), b["dense"], b["mod"]
    linear, quadratic = a*t*d*ff, beta*t*t*d
    require(dense == linear + quadratic, "dense cost")
    require(mod == rho*linear + rho**2*quadratic, "routed cost")
    require((b["rho"], b["ffn"], b["attention"]) == (rho, rho, rho**2),
            "component scaling")
    ratio = b["ratio"]
    require(ratio*dense == mod, "FLOP ratio")
    require(rho**2 < ratio < rho if c < t else ratio == 1, "strict cost bounds")
    n, slack = b["layers"], b["slack"]
    require(n == l + b["extra"] and 0 <= slack < mod and
            n*mod + slack == l*dense, "maximal depth")
    return t, c, d, ff, a, beta, l


def leakage(b):
    x, r, c, t, higher = (b[key] for key in "x r c t future".split())
    n = len(r)
    require(1 <= t < n and c < n and r == x and higher > r[-1], "future intervention")
    alt = r[:-1] + (higher,)
    s, other = b["s"], b["changed_s"]
    require(len(set(r)) == len(set(alt)) == n, "tied witness")
    require(top(r, s, c) == b["tau"] < b["changed_tau"] == top(alt, other, c),
            "order statistic")
    require(set(s) - set(other) == {t} and set(other) - set(s) == {n}, "displacement")
    residual(x, r, s, b["out"])
    residual(alt, alt, other, b["changed_out"])
    require(b["out"][t-1] != b["changed_out"][t-1] == x[t-1], "missing leak")
    # Hold even the last feature fixed, changing only its routing score.
    residual(x, alt, other, b["score_out"])
    require(b["score_out"][:-1] == b["changed_out"][:-1], "last feature influence")
    return n, t, c


def threshold(b):
    x, t, c, theta = (b[key] for key in "x t c theta".split())
    n = len(x)
    alt = x[:t] + b["future"]
    require(1 <= t < n and 1 <= c <= n and n == len(alt) and x != alt,
            "suffix intervention")
    for v, prefix in ((x, ""), (alt, "changed_")):
        chosen = tuple(i for i, score in enumerate(v, 1) if score > theta)
        for key, output, indices in (("s", "out", chosen), ("capped", "capped_out", chosen[:c])):
            require(b[prefix + key] == indices, "threshold decisions")
            residual(v, v, indices, b[prefix + output])
    for key in ("out", "capped_out"):
        require(b[key][:t] == b["changed_" + key][:t], "causal output")
    for key in ("s", "capped"):
        require([i for i in b[key] if i <= t] ==
                [i for i in b["changed_" + key] if i <= t], "causal mask")
    return n, t, c


def alternative(b):
    x, r, s, other = (b[key] for key in "x r s other".split())
    require(len(x) == len(r) and s != other, "selection did not change")
    for indices, prefix in ((s, ""), (other, "other_")):
        residual(x, r, indices, b[prefix+"out"], b[prefix+"a"])
    require(b["a"] != b["other_a"], "same compact attention")
    require(any(b["out"][i-1] != b["other_out"][i-1] for i in set(s) & set(other)),
            "no common query affected")


def ties(b):
    r, c, s, other = (b[key] for key in "r c s other".split())
    tau = top(r, s, c)
    m = r.count(tau)
    k = c - sum(v > tau for v in r)
    require((m, k, comb(m, k)) == (b["m"], b["k"], b["ways"]) and 0 < k < m,
            "tie multiplicity")
    require(len(other) == c and tuple(sorted(set(other))) == other and
            1 <= other[0] and other[-1] <= len(r), "alternative indices")
    require(sum(r[i-1] for i in s) == sum(r[i-1] for i in other), "suboptimal tie")
    alternative(b)
    return m, k


def depth(b):
    x, r, c, l, s = (b[key] for key in "x r c l s".split())
    n = len(x)
    require(len(r) == n and c < n and l > 0 and min(x+r) > 0, "stack domain")
    top(r, s, c)
    for prefix, dense in (("", 0), ("mixed_", l//2)):
        visits = tuple(l if i in s else dense for i in range(1, n+1))
        require(b[prefix+"depth"] == visits and min(visits) == dense and
                sum(visits) == n*dense + c*(l-dense), "depth accounting")
        # For f(v) = 1 + v each visit multiplies v + 1 by 1 + gate.
        expected = tuple((1+v) * 2**dense * (1+score)**(k-dense) - 1
                         for v, score, k in zip(x, r, visits))
        require(b[prefix+"out"] == expected, "stack state")
    return n, c, l


def binary_value(bits):
    # Positive finite encodings, including subnormals for the lower neighbour.
    exponent, significand = divmod(bits, 1 << 23)
    if exponent:
        significand += 1 << 23
    return significand * Q(2)**(max(1, exponent) - 150)


def full_attention(x, indices, matrix):
    """For the unmasked variant the whole row uses the same two moments."""
    keys = [x[i-1] for i in indices]
    n, p, q = len(keys), sum(keys), sum(v*v for v in keys)
    require(len(matrix) == n, "full attention height")
    for v, row in zip(keys, matrix):
        z = n*(1 + v*v) - 2*v*p + q
        require(len(row) == n and all(w*z == 1 + (v-k)**2 for w, k in zip(row, keys)),
                "full attention row")


def rounding(b):
    r, c, s, other, rounded, bits = (b[key] for key in "r c s other rounded bits".split())
    require(len(set(r)) == len(r) == len(bits) == len(rounded), "distinct inputs")
    for v, code, y in zip(r, bits, rounded):
        require(1 << 23 <= code < 0x7f7fffff and binary_value(code) == y, "binary32")
        # Membership in the candidate's exact rounding cell avoids conversion
        # through another format and tests the parity rule at both midpoints.
        lo = binary_value(code-1) + y
        hi = y + binary_value(code+1)
        require(lo < 2*v < hi if code & 1 else lo <= 2*v <= hi, "round to nearest even")
    top(r, s, c)
    top(rounded, other, c)
    lost, gained = set(s)-set(other), set(other)-set(s)
    require(len(lost) == len(gained) == 1, "rank flip")
    i, j = lost.pop()-1, gained.pop()-1
    require(j < i and rounded[i] == rounded[j], "rounded tie")
    exponent = (bits[i] >> 23) - 127
    unit = Q(2)**exponent
    require(unit <= r[j] < r[i] < 2*unit and (r[i]-r[j]) * 2**23 < unit, "sub-ULP")
    alternative(b)
    full_attention(b["x"], s, b["full_a"])
    full_attention(b["x"], other, b["other_full_a"])
    require(all(u != v for old, new in zip(b["full_a"], b["other_full_a"])
                for u, v in zip(old, new)), "unchanged unmasked coefficient")
    return c, exponent


def suite(inputs, claims, check):
    return inputs.split(), claims.split(), check


SUITES = {
    "blocks": suite("x r c u", "s a f out grad ungated ungated_grad", blocks),
    "costs": suite("t c d ff alpha beta l",
                   "dense mod ratio rho attention ffn layers extra slack shapes workspace_bytes", costs),
    "leakage": suite("x r c t future", "s changed_s tau changed_tau out changed_out score_out",
                     leakage),
    "threshold": suite("x future c t theta", "s changed_s out changed_out capped "
                       "changed_capped capped_out changed_capped_out", threshold),
    "ties": suite("x r c", "m k ways s other a other_a out other_out", ties),
    "depth": suite("x r c l", "s depth mixed_depth out mixed_out", depth),
    "rounding": suite("x r c", "bits rounded s other a other_a out other_out "
                      "full_a other_full_a", rounding),
}


def coverage():
    grids = {
        "blocks": Counter({(n, c): 4 for n in range(1, 10) for c in range(1, n+1)}),
        "costs": Counter(),
        "leakage": Counter((n, t, c) for n in range(2, 10)
                           for t in range(1, n) for c in range(1, n)),
        "threshold": Counter({(n, t, c): 4 for n in range(2, 8)
                              for t in range(1, n) for c in range(1, n+1)}),
        "ties": Counter((m, k) for m in range(2, 9) for k in range(1, m)),
        "depth": Counter((n, c, l) for n in range(2, 9) for c in range(1, n)
                         for l in (1, 2, 3, 7, 12, 17)),
        "rounding": Counter({(c, e): 6 for c in (2, 3, 5) for e in (-3, -1, 0, 1, 2, 5)}),
    }
    for t, d, l in product((8, 32, 128, 1024), (16, 128), (1, 12, 48)):
        for c in {1, t//8, t//4, t//2, t}:
            for a in (4, 6):
                for ff in (2*d, 4*d):
                    grids["costs"][t, c, d, ff, a, 8-a, l] = 1
    return grids


def corrupt(value):
    if isinstance(value, tuple):
        return (corrupt(value[0]),) + value[1:] if value else (1,)
    return value + 1


def reject(check, bad, label):
    try:
        check(bad)
    except Invalid:
        return
    raise Invalid(f"accepted mutation of {label}")


def targeted(samples):
    """Inject plausible faults in addition to perturbing individual fields."""
    # Replace the entire stable solution by another optimum, also swapping
    # its matrix and action. Only the total order rules this one out.
    row = samples["ties"]
    twin = dict(row)
    for field, alt in (("s", "other"), ("a", "other_a"), ("out", "other_out")):
        twin[field], twin[alt] = row[alt], row[field]
    yield (ties, twin, "coherent tie swap")
    row = samples["costs"]
    yield (costs, dict(row, layers=row["layers"]-1, extra=row["extra"]-1,
                       slack=row["slack"] + row["mod"]), "nonmaximal allocation")
    row = samples["blocks"]
    i = next(i for i in range(len(row["r"])) if i+1 not in row["s"])
    out = list(row["out"])
    out[i] += Q(1, 2**80)
    yield (blocks, dict(row, out=tuple(out)), "bypass")
    yield (blocks, dict(row, grad=row["ungated_grad"]), "missing gate path")
    yield (blocks, dict(row, c=0), "empty capacity")
    row = samples["leakage"]
    yield (leakage, dict(row, changed_out=row["out"]), "hidden future influence")
    row = samples["threshold"]
    yield (threshold, dict(row, capped=row["s"], capped_out=row["out"]), "ignored cap")
    row = samples["depth"]
    yield (depth, dict(row, mixed_out=row["out"], mixed_depth=row["depth"]), "lost dense layer")
    row = samples["rounding"]
    yield (rounding, dict(row, other=row["s"], other_a=row["a"], other_out=row["out"]),
           "ignored rounding")
    for value in (True, None, "1", -1):
        yield (natural, value, "integer type")
    for value in (False, 1, "2/2", "1/0", "0.5"):
        yield (rational, value, "rational type")


def verify():
    grids = coverage()
    paths = sorted(DATA.glob("*.jsonl"))
    require({p.stem for p in paths} == SUITES.keys(), "dataset file set")
    manifest = b""
    total = mutations = 0
    samples = {}
    budgets = Counter()
    for path in paths:
        name = path.stem
        _, claims, check = SUITES[name]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        manifest += f"{digest}  {path.name}\n".encode("ascii")
        rows = data.splitlines(keepends=True)
        require(len(set(rows)) == len(rows), f"{name} duplicate")
        seen = Counter()
        for number, line in enumerate(rows, 1):
            try:
                raw = json.loads(line)
                canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")) + "\n"
                require(canonical.encode("ascii") == line, "noncanonical JSONL")
                row = decode(name, raw)
                seen[check(row)] += 1
                if name == "threshold":
                    count = len(row["s"])
                    budgets[(count > row["c"]) - (count < row["c"])] += 1
                if ((name == "blocks" and row["c"] < len(row["x"]) and any(row["grad"]))
                        or (name == "threshold" and len(row["s"]) > row["c"])
                        or (name == "depth" and row["l"] >= 2)
                        or name not in {"blocks", "threshold", "depth"}):
                    samples[name] = row
                for field in claims:
                    reject(check, {**row, field: corrupt(row[field])}, field)
                    mutations += 1
            except (ValueError, ArithmeticError) as exc:
                raise Invalid(f"{path.name} line {number}: {exc}") from exc
        require(seen == grids[name], f"{name} coverage")
        total += len(rows)
        print(f"{name}={len(rows)}")
    require((DATA / "SHA256SUMS").read_bytes() == manifest, "SHA256SUMS")
    require(set(budgets) == {-1, 0, 1}, "missing budget outcome")
    for check, bad, label in targeted(samples):
        reject(check, bad, label)
        mutations += 1
    print(f"threshold under={budgets[-1]} exact={budgets[0]} over={budgets[1]}")
    print(f"certificates={total} mutations_rejected={mutations} SHA256SUMS=OK")


if __name__ == "__main__":
    verify()
