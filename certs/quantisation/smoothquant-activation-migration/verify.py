"""Independent semantic checker. All arithmetic, including binary32 emulation, is exact."""

import hashlib
import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parent / "data"


class Invalid(ValueError):
    """A certificate failed a semantic or format check."""


def need(ok, reason):
    if not ok:
        raise Invalid(reason)


def fields(obj, keys):
    need(type(obj) is dict and set(obj) == set(keys.split()), f"expected fields {keys}")


def rational(word):
    need(type(word) is str, "expected a rational string")
    value = F(word)
    need(str(value) == word, "noncanonical rational")
    return value


def vector(data):
    need(type(data) is list and data, "empty or invalid vector")
    return [rational(v) for v in data]


def matrix(data):
    need(type(data) is list and data, "empty or invalid matrix")
    rows = [vector(row) for row in data]
    need(all(len(row) == len(rows[0]) for row in rows), "ragged matrix")
    return rows


def transpose(rows):
    return [[row[j] for row in rows] for j in range(len(rows[0]))]


def product(x, w):
    """Lift each matrix to one integer lattice and accumulate rank-one updates."""
    dx = math.lcm(*(v.denominator for row in x for v in row))
    dw = math.lcm(*(v.denominator for row in w for v in row))
    y = [[0] * len(w[0]) for _ in x]
    for j, weights in enumerate(w):
        right = [u.numerator * (dw // u.denominator) for u in weights]
        for t, row in enumerate(x):
            left = row[j].numerator * (dx // row[j].denominator)
            for k, v in enumerate(right):
                y[t][k] += left * v
    return [[F(z, dx * dw) for z in row] for row in y]


def peaks(channels):
    return [max(map(abs, row)) for row in channels]


def inputs(obj):
    x, w = matrix(obj["x"]), matrix(obj["w"])
    need(len(x[0]) == len(w), "projection dimension")
    return x, w, peaks(transpose(x)), peaks(w)


def scales(data, d):
    s = vector(data)
    need(len(s) == d and min(s) > 0, "scale dimension or sign")
    return s


def migrate(x, w, s):
    return ([[v / t for v, t in zip(row, s, strict=True)] for row in x],
            [[t * v for v in row] for t, row in zip(s, w, strict=True)])


def gauge(obj):
    fields(obj, "x w s xh wh y")
    x, w, a, b = inputs(obj)
    s = scales(obj["s"], len(w))
    xh, wh, y = (matrix(obj[k]) for k in ("xh", "wh", "y"))
    need(min(a + b) > 0, "zero peak")
    need(len(xh) == len(x) and len(wh) == len(w), "migrated shape")
    # Undo the claimed transformation by clearing both sides of s = p/q.
    for j, t in enumerate(s):
        p, q = t.as_integer_ratio()
        for src, dst in zip(x, xh, strict=True):
            need(len(dst) == len(w) and dst[j] * p == src[j] * q, "activation transfer")
        need(len(wh[j]) == len(w[j]), "weight shape")
        for src, dst in zip(w[j], wh[j], strict=True):
            need(dst * q == src * p, "weight transfer")
    for u, v, c, d in zip(a, b, peaks(transpose(xh)), peaks(wh), strict=True):
        need(u * v == c * d, "peak product")
    need(max(peaks(xh)) * max(peaks(wh)) >= max(u * v for u, v in zip(a, b, strict=True)),
         "tensor peak-product lower bound")
    need(product(x, w) == y == product(xh, wh), "nonzero projection residual")
    return len(y) * len(y[0])


def minimax(obj):
    fields(obj, "a w s peak probes")
    a, w, s, peak = (rational(obj[k]) for k in ("a", "w", "s", "peak"))
    need(min(a, w, s, peak) > 0, "nonpositive minimax input")
    need(w * s**2 == a and a / s == w * s == peak and peak**2 == a * w, "optimum")
    sides = set()
    for pair in obj["probes"]:
        t, high = vector(pair)
        need(t > 0 and t != s, "probe at optimum or outside domain")
        sides.add(t < s)
        u, v = a / t, t * w
        need(high == max(u, v) and u * v == a * w, "probe peaks")
        # The factored difference is strictly positive on either side of s.
        need(high**2 - a * w == high * w * abs(t - s) * (t + s) / t > 0
             and high > peak, "strict minimax gap")
    need(sides == {False, True}, "missing side of optimum")
    return len(obj["probes"])


def fusion(obj):
    fields(obj, "z gamma beta s gf bf y")
    z, y = matrix(obj["z"]), matrix(obj["y"])
    d = len(z[0])
    s = scales(obj["s"], d)
    g, gf = vector(obj["gamma"]), vector(obj["gf"])
    bias = obj["beta"] is not None
    need((obj["bf"] is not None) == bias, "bias presence")
    b = vector(obj["beta"]) if bias else [F(0)] * d
    bf = vector(obj["bf"]) if bias else [F(0)] * d
    need(all(len(v) == d for v in (g, gf, b, bf)), "normalization dimension")
    for j in range(d):
        need(gf[j] * s[j] == g[j] and bf[j] * s[j] == b[j], "folded parameter")

    def affine(gain, shift):
        rows = [[row[j] * gain[j] for j in range(d)] for row in z]
        if bias:
            return [[row[j] + shift[j] for j in range(d)] for row in rows]
        return rows

    reference = [[row[j] / s[j] for j in range(d)] for row in affine(g, b)]
    need(reference == y == affine(gf, bf), "affine residual")
    return len(z) * d


def undefined_ratio(n, d):
    try:
        _ = n / d
    except ZeroDivisionError:
        return
    raise Invalid("expected division by zero")


def dead(obj):
    fields(obj, "x w s y")
    x, w, a, b = inputs(obj)
    s = scales(obj["s"], len(w))
    need({(u == 0, v == 0) for u, v in zip(a, b, strict=True)}
         == {(True, False), (False, True), (True, True), (False, False)}, "dead cases")
    for j, (u, v, t) in enumerate(zip(a, b, s, strict=True)):
        if not v:
            undefined_ratio(u, v)  # squared midpoint scale, including 0/0
        elif not u:
            zero = u / v
            need(zero == 0, "zero midpoint")
            undefined_ratio(x[0][j], zero)
        else:
            need(t**2 * v == u, "live midpoint")
            continue
        need(t == 1, "dead-channel guard")
    need(product(x, w) == matrix(obj["y"]) == product(*migrate(x, w, s)), "guarded residual")


def nearest(v):
    """Integer arithmetic with exact half-way parity, symmetric about zero."""
    n, d = abs(v).as_integer_ratio()
    k, r = divmod(n, d)
    if 2 * r > d or (2 * r == d and k % 2):
        k += 1
    return -k if v < 0 else k


def binary32(x):
    """Round a nonzero rational in the normal binary32 range. Return value and bits."""
    mag = abs(x)
    need(mag > 0, "zero in drift witness")
    exp = mag.numerator.bit_length() - mag.denominator.bit_length()
    if mag < F(2)**exp:
        exp -= 1
    significand = nearest(mag * F(2)**(23 - exp))
    if significand == 1 << 24:
        significand //= 2
        exp += 1
    need(-126 <= exp <= 127 and 2**23 <= significand < 2**24, "binary32 domain")
    bits = ((x < 0) << 31) | ((exp + 127) << 23) | (significand - 2**23)
    return (-1 if x < 0 else 1) * significand * F(2)**(exp - 23), f"{bits:08x}"


def drift(obj):
    fields(obj, "x w s base moved")
    x, w, s = (rational(obj[k]) for k in ("x", "w", "s"))
    need(s > 0 and all(binary32(v)[0] == v for v in (x, s, w)), "inexact input")
    original, base = binary32(x * w)
    moved, bits = binary32(binary32(x / s)[0] * binary32(s * w)[0])
    need((x / s) * (s * w) == x * w, "rational drift")
    need(original != moved and obj["base"] == base and obj["moved"] == bits, "drift bits")


def codes(data):
    need(type(data) is list and all(type(k) is int and -127 <= k <= 127 for k in data),
         "invalid symmetric INT8 code")
    return data


def saturated(level):
    return max(-127, min(127, nearest(level)))


def clip(obj):
    fields(obj, "v step codes")
    step = rational(obj["step"])
    need(step > 0, "clip step")
    levels = [v / step for v in vector(obj["v"])]
    need(min(levels) < -127 and max(levels) > 127, "missing saturation")
    expected = [saturated(u) for u in levels]
    need(codes(obj["codes"]) == expected, "clipping or tie")


def quantize(channels, steps):
    """One positive step per channel, repeated in the per-tensor case."""
    integers, decoded, loss = [], [], F(0)
    for row, step in zip(channels, steps, strict=True):
        line = [nearest(v / step) for v in row]
        need(max(map(abs, line)) <= 127, "unexpected saturation")
        values = [k * step for k in line]
        for original, restored in zip(row, values, strict=True):
            gap = original - restored
            need(2 * abs(gap) <= step, "half-step bound")
            loss += gap**2
        integers.append(line)
        decoded.append(values)
    return integers, decoded, loss / (len(channels) * len(channels[0]))


def evaluate(x, w, target, local):
    a, b = peaks(transpose(x)), peaks(w)
    dx = [(v if local else max(a)) / 127 for v in a]
    dw = [(v if local else max(b)) / 127 for v in b]
    cx, xq, ex = quantize(transpose(x), dx)
    cw, wq, ew = quantize(w, dw)
    prediction = product(transpose(xq), wq)
    # Expand (X + E)(W + F) and bound all three error terms.
    bound = sum(u * h / 2 + v * g / 2 + g * h / 4
                for u, v, g, h in zip(a, b, dx, dw, strict=True))
    out = F(0)
    for t, row in enumerate(target):
        for k, exact in enumerate(row):
            gap = exact - prediction[t][k]
            need(abs(gap) <= bound, "projection bound")
            out += gap**2
    return transpose(cx), cw, (ex, ew, out), bound, prediction


def clipping_control():
    """Unit weights give a literal identity scale at alpha zero."""
    x, w = [[F(128), F(1, 2)]], [[F(1)], [F(1)]]
    y = product(x, w)
    step = F(1, 254)  # deliberately calibrate X to the ordinary peak
    clipped = [[step * saturated(v / step) for v in x[0]]]
    need(clipped == [[F(1, 2), F(1, 2)]] and y[0][0] - product(clipped, w)[0][0] == F(255, 2),
         "clipped outlier")
    raw, _, (ex, ew, before), _, _ = evaluate(x, w, y, False)
    # Multiply both canonical midpoint scales by sqrt(2). Codes are unchanged.
    mid = migrate(x, w, [F(16), F(1)])
    cx, cw, (fx, fw, after), _, _ = evaluate(*mid, y, False)
    _, last, (_, _, end), _, _ = evaluate(*migrate(x, w, [F(128), F(1, 2)]), y, False)
    need(raw == [[127, 0]] and last == [[127], [0]], "unit weight endpoints")
    need(cx == [[127, 8]] and cw == [[127], [8]], "relative midpoint")
    need(after < before == end == F(1, 4) and fx * fw > ex * ew == 0,
         "empirical MSE product counterexample")


class Metrics(NamedTuple):
    dx: F
    dw: F
    ex: F
    ew: F
    out: F


def point(p, x, w, a, b, target):
    fields(p, "i s dx dw cx cw ex ew out pcx pcw pout")
    i = p["i"]
    need(type(i) is int and i in (-1, 0, 1, 2, 3, 4, 6), "alpha index")
    s = scales(p["s"], len(w))
    for u, v, t in zip(a, b, s, strict=True):
        # Check fourth powers directly, even for the half-grid cases.
        need(t == 1 if i == -1 else (t * v)**4 == (u * v)**i, "alpha scale")
    xh, wh = migrate(x, w, s)
    need(product(xh, wh) == target, "projection before rounding")
    dx, dw = rational(p["dx"]), rational(p["dw"])
    need(127 * dx == max(peaks(xh)) and 127 * dw == max(peaks(wh)), "tensor steps")
    cx, cw, errors, bound, _ = evaluate(xh, wh, target, False)
    need([codes(r) for r in p["cx"]] == cx and [codes(r) for r in p["cw"]] == cw,
         "tensor codes")
    need(tuple(rational(p[k]) for k in ("ex", "ew", "out")) == errors, "tensor losses")
    local_x, local_w, local, tighter, prediction = evaluate(xh, wh, target, True)
    need(tuple(rational(p[k]) for k in ("pcx", "pcw", "pout")) == local, "channel losses")
    need(tighter <= bound, "per-channel output bound")
    return Metrics(dx, dw, *errors), (local_x, local_w, prediction)


def fourth_power(v):
    return all(math.isqrt(math.isqrt(n))**4 == n for n in v.as_integer_ratio())


def frontier(a, b, results, best):
    products = [u * v for u, v in zip(a, b, strict=True)]
    need(max(products) > 1, "Pareto direction")
    need(all(fourth_power(u / v) and fourth_power(u * v)
             for u, v in zip(a, b, strict=True)), "quarter-grid domain")
    for i, (dx, dw, *_) in results.items():
        need((127 * dx)**4 == max(products)**(4-i)
             and (127 * dw)**4 == max(products)**i, "frontier envelopes")
        need(dx * dw / 4 == max(products) / (4 * 127**2), "product bound")
    pairs = list(pairwise(results.values()))
    need(all(u.dx > v.dx and u.dw < v.dw for u, v in pairs), "step tradeoff")
    flags = set()
    if all(u.ex > v.ex and u.ew < v.ew for u, v in pairs) and best == [2]:
        flags.add("strict")
    if any(u.ex < v.ex for u, v in pairs) and any(u.ew > v.ew for u, v in pairs):
        flags.add("reversal")
    if len(best) > 1:
        flags.add("tie")
    else:
        flags.add(best[0])
    return flags


def compression(a, b, results):
    m = a[0]
    need(a[1:] == [1] and b == [1, 1] and m in (16, 64, 100, 256), "outlier profile")
    dx, dw, ex, ew, before = results[0]
    hx, hw, fx, fw, after = results[2]
    root = math.isqrt(m.numerator)
    need(dx == root * hx and hw == root * dw and hx == hw, "compression factor")
    need(dx * dw == hx * hw and hx**2 + hw**2 < dx**2 + dw**2, "step bounds")
    need(fx + fw < ex + ew and fx * fw < ex * ew and after < before, "empirical reduction")
    return {m}


def collapse(x, w, points, results, best):
    need(len(w) > 1 and all(abs(r[0]) == 128 and all(abs(v) == F(1, 2) for v in r[1:])
                             for r in x), "collapse activation profile")
    need(results[-1][0] == F(128, 127) and best == [2], "collapse optimum")
    for p in points:
        i = p["i"]
        s = vector(p["s"])
        dx, dw, *_ = results[i]
        for t, row in enumerate(x):
            for j, v in enumerate(row[1:], 1):
                if i in (-1, 0):
                    need(2 * abs(v) < dx * s[j] and p["cx"][t][j] == 0, "activation erasure")
                if i == 2:
                    need(p["cx"][t][j] * v > 0, "lost activation sign")
        for j, row in enumerate(w[1:], 1):
            for k, v in enumerate(row):
                if i >= 4:
                    need(2 * abs(v) * s[j] < dw and p["cw"][j][k] == 0, "weight erasure")
                if i == 2:
                    need(p["cw"][j][k] * v > 0, "lost weight sign")
    return {"exact" if results[2][2:] == (0, 0, 0) else "rounded"}


GRIDS = {"compression": [0, 2], "frontier": [0, 1, 2, 3, 4], "collapse": [-1, 0, 2, 4, 6]}


def quant(obj):
    fields(obj, "kind x w points best")
    kind, points, best = obj["kind"], obj["points"], obj["best"]
    need(kind in GRIDS and [p["i"] for p in points] == GRIDS[kind], "grid")
    x, w, a, b = inputs(obj)
    need(min(a + b) > 0, "quantization domain")
    target = product(x, w)
    results = {}
    reference = None
    for p in points:
        results[p["i"]], local = point(p, x, w, a, b, target)
        if reference is None:
            reference = local
        need(reference == local, "per-channel codes or prediction changed under rescaling")
    optimum = min(r.out for r in results.values())
    need(best == [i for i, r in results.items() if r.out == optimum]
         and all(type(i) is int for i in best), "incomplete grid argmin")
    if kind == "frontier":
        return frontier(a, b, results, best)
    if kind == "compression":
        return compression(a, b, results)
    return collapse(x, w, points, results, best)


FAMILIES = {"clip": (clip, 6), "dead": (dead, 8), "drift": (drift, 12),
            "fusion": (fusion, 32), "gauge": (gauge, 80),
            "minimax": (minimax, 80), "quant": (quant, 17)}


def check_hashes(files, manifest):
    lines = [f"{hashlib.sha256(files[k]).hexdigest()}  {k}.jsonl\n" for k in sorted(FAMILIES)]
    need("".join(lines).encode("ascii") == manifest, "manifest mismatch")


def decode(blob, count):
    rows = []
    for line in blob.splitlines(keepends=True):
        row = json.loads(line)
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        need(line == canonical.encode("ascii"), "noncanonical JSONL")
        rows.append(row)
    need(len(rows) == count, "certificate count")
    return rows


def rejected(check, *args):
    try:
        check(*args)
    except Invalid:
        return 1
    raise RuntimeError(f"{check.__name__} accepted a mutation")


def change(data):
    """Perturb the first scalar in a field without changing its type or shape."""
    if type(data) is list:
        return [change(data[0]), *data[1:]]
    if type(data) is int:
        return data + (1 if data < 127 else -1)
    return str(F(data) + F(1, 2**101))


def mutations(name, row):
    check = FAMILIES[name][0]
    killed = rejected(check, dict(row, unknown=0))
    if name == "clip":
        for i, code in enumerate(row["codes"]):
            altered = row["codes"].copy()
            altered[i] = change(code)
            killed += rejected(check, dict(row, codes=altered))
    elif name == "quant":
        killed += rejected(check, dict(row, best=[]))
        killed += rejected(check, dict(row, points=row["points"][:-1]))
        x, w, a, b = inputs(row)
        target = product(x, w)
        for p in row["points"]:
            for key in p:
                value = 7 if key == "i" else change(p[key])
                killed += rejected(point, {**p, key: value}, x, w, a, b, target)
    elif name == "drift":
        for key in ("base", "moved"):
            killed += rejected(check, {**row, key: f"{int(row[key], 16) ^ 1:08x}"})
    else:
        claims = {"dead": "s y", "gauge": "x w s xh wh y",
                  "fusion": "gamma beta gf bf y", "minimax": "a w s peak probes"}
        for key in claims[name].split():
            if row[key] is not None:
                killed += rejected(check, {**row, key: change(row[key])})
        if "s" in row and name != "minimax":
            for bad in ("0", "-1"):
                killed += rejected(check, dict(row, s=[bad, *row["s"][1:]]))
        if name == "minimax":
            for i, (t, high) in enumerate(row["probes"]):
                probes = row["probes"].copy()
                probes[i] = [t, change(high)]
                killed += rejected(check, dict(row, probes=probes))
    return killed


def main():
    clipping_control()
    files = {k: (DATA / f"{k}.jsonl").read_bytes() for k in FAMILIES}
    need({p.name for p in DATA.iterdir()} == {f"{k}.jsonl" for k in files} | {"SHA256SUMS"},
         "unexpected data files")
    manifest = (DATA / "SHA256SUMS").read_bytes()
    check_hashes(files, manifest)
    killed = rejected(check_hashes, files, manifest[:-1])
    counts = Counter()
    coverage = {k: set() for k in GRIDS}
    drift_scales = set()
    for name, (check, n) in FAMILIES.items():
        bad = {**files, name: files[name][:-1]}
        killed += rejected(check_hashes, bad, manifest)
        rows = decode(files[name], n)
        for index, row in enumerate(rows, 1):
            try:
                result = check(row)
                killed += mutations(name, row)
            except (ValueError, RuntimeError) as err:
                raise Invalid(f"{name} row {index} failed: {err}") from err
            counts["rows"] += 1
            if name == "quant":
                coverage[row["kind"]].update(result)
                counts["points"] += len(row["points"])
            elif name == "drift":
                drift_scales.add(rational(row["s"]))
            elif name == "clip":
                counts[name] += len(row["codes"])
            elif name == "fusion":
                counts["bias"] += row["beta"] is not None
                counts[name] += result
            elif result is not None:
                counts[name] += result
    need({3, 7, 11} <= drift_scales and counts["bias"] == 16, "missing drift or affine cases")
    need(coverage["compression"] == {16, 64, 100, 256}, "missing compression factors")
    need(coverage["frontier"] == {0, 1, 2, 3, 4, "strict", "reversal", "tie"}, "grid coverage")
    need(coverage["collapse"] == {"rounded", "exact"}, "missing collapse cases")
    print(f"rational PASS rows={counts['rows']} projections={counts['gauge']} "
          f"probes={counts['minimax']} affine={counts['fusion']} "
          f"points={counts['points']} clip_codes={counts['clip']} "
          f"residual=0 mutations={killed}")


if __name__ == "__main__":
    main()
