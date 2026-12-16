"""Independent rational checker for matrix, group and native certificates."""

from fractions import Fraction as F
from itertools import product


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rational(value):
    require(type(value) is str, "expected rational string")
    try:
        result = F(value)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc
    require(str(result) == value, "noncanonical rational")
    return result


def qmax(bits):
    require(type(bits) is int and bits in (3, 4, 8), "bit width")
    return (1 << (bits - 1)) - 1


def rtne(weight, step):
    if step == 0:
        require(weight == 0, "zero step on nonzero channel")
        return 0
    n, d = (weight / step).as_integer_ratio()
    lo, rem = divmod(n, d)
    return lo + (2 * rem > d or (2 * rem == d and lo % 2 == 1))


def check_code(code, weight, step, limit):
    require(type(code) is int and -limit <= code <= limit, "code range")
    require(code == rtne(weight, step), "RTNE code")
    twice = 2 * abs(weight - step * code)
    require(twice <= step and (twice != step or code % 2 == 0), "rounding cell")


def verify_matrix(row):
    require(row.keys() == {"name", "bits", "width", "w", "x", "s", "y", "steps",
                           "codes", "yhat", "loss", "channel", "cap"}, "matrix fields")
    require(type(row["name"]) is str and row["name"], "matrix label")
    width, limit = row["width"], qmax(row["bits"])
    require(all(type(row[key]) is list for key in
                ("w", "x", "s", "y", "steps", "codes", "yhat", "channel", "cap"))
            and row["x"] and type(row["x"][0]) is list, "matrix arrays")
    s = list(map(rational, row["s"]))
    m, n, tokens = len(row["w"]), len(s), len(row["x"][0])
    require(m and tokens and type(width) is int and 1 <= width <= n, "matrix shape")
    require(min(s) > 0, "positive scales")

    def rect(key, height, length):
        table = row[key]
        require(len(table) == height and all(type(r) is list and len(r) == length for r in table), key)
        if key == "codes":
            return table
        return [list(map(rational, r)) for r in table]

    w = rect("w", m, n)
    x = rect("x", n, tokens)
    steps = rect("steps", m, (n + width - 1) // width)
    codes = rect("codes", m, n)
    y = rect("y", m, tokens)
    yhat = rect("yhat", m, tokens)
    channel, cap = [F(0)] * n, [F(0)] * n
    loss = F(0)
    for i, weights in enumerate(w):
        peaks = [F(0)] * len(steps[i])
        for j, v in enumerate(weights):
            group = j // width
            peaks[group] = max(peaks[group], abs(v) * s[j])
        require([d * limit for d in steps[i]] == peaks, "group maximum")
        original, transformed, error = ([F(0)] * tokens for _ in range(3))
        for j, v in enumerate(weights):
            d, code = steps[i][j // width], codes[i][j]
            check_code(code, v * s[j], d, limit)
            for t, value in enumerate(x[j]):
                term = value / s[j]
                original[t] += v * value
                transformed[t] += (v * s[j]) * term
                e = (code * d - s[j] * v) * term
                bound = d * abs(value) / (2 * s[j])
                require(abs(e) <= bound, "per-token envelope")
                error[t] += e
                channel[j] += e * e
                cap[j] += bound * bound
        require(original == transformed == y[i], "diagonal invariance")
        for t, residual in enumerate(error):
            require(y[i][t] + residual == yhat[i][t], "reconstructed output")
            loss += residual**2
    require(loss == rational(row["loss"]), "squared output error")
    require(channel == list(map(rational, row["channel"])), "channel energy")
    require(cap == list(map(rational, row["cap"])), "channel envelope")


def proxy(d, m, a, b, t, limit=7):
    # Move t into the two terms separately. Here a and b are squared RMS sums.
    return (a * max(d, m/t)**2 + b * max(m, d*t)**2) / (12 * limit**2)


def verify_group(row):
    require(row.keys() == {"bits", "w", "A", "B", "s", "whole", "split", "q",
                           "subq", "kink", "boundary", "trial"}, "group fields")
    require(all(type(row[key]) is list for key in ("w", "split", "q", "subq")),
            "group arrays")
    w, limit = list(map(rational, row["w"])), qmax(row["bits"])
    n = len(w)
    require(n >= 2 and n % 2 == 0 and w[0] != 0, "partition")
    whole, halves = rational(row["whole"]), list(map(rational, row["split"]))
    require(whole * limit == max(map(abs, w)), "parent step")
    require(len(halves) == 2 and max(halves) == whole, "child monotonicity")
    require(len(row["q"]) == len(row["subq"]) == n, "group codes")
    for r, step in enumerate(halves):
        indices = range(r * (n//2), (r+1) * (n//2))
        require(step * limit == max(abs(w[j]) for j in indices), "child step")
        for j in indices:
            check_code(row["q"][j], w[j], whole, limit)
            check_code(row["subq"][j], w[j], step, limit)

    d, m = abs(w[0]), max(map(abs, w[1:]))
    a, b, t, k = row["A"], row["B"], rational(row["s"]), rational(row["kink"])
    require(all(type(v) is int and v >= 0 for v in (a, b)), "RMS squares")
    require(t >= 1 and k == max(F(1), m/d), "kink")
    optimum, trial = rational(row["boundary"]), rational(row["trial"])
    require(optimum == proxy(d, m, a, b, k, limit), "boundary loss")
    require(trial == proxy(d, m, a, b, t, limit), "trial loss")
    require(optimum <= trial, "global minimum")
    require((trial == optimum) == (t == k or (t < k and not a) or
                                  (t > k and not b)), "flat branch")


def verify_native(row):
    """Recompute exported integer kernels in the original rational units."""
    scalars = {"dot", "hat7", "err49", "p", "r", "A", "B", "left", "right",
               "parent", "best", "trial"}
    require(row.keys() == scalars | {"w", "s", "x", "q", "v"} and
            all(type(row[name]) is int for name in scalars), "native fields")
    w, s, x, q, v = (row[key] for key in ("w", "s", "x", "q", "v"))
    require(all(len(seq) == 8 and all(type(n) is int for n in seq)
                for seq in (w, s, x, q, v)), "native arrays")
    require(all(c in (1, 2, 4, 8) for c in s), "native scale")
    require(0 <= min(v) <= max(v) <= 63 and v[0] > 0 and
            1 <= row["r"] <= row["p"] <= 64 and
            all(1 <= row[k] <= 4096 for k in ("A", "B")), "native sweep bounds")
    scaled = [a*b for a, b in zip(w, s)]
    inv = [F(a, b) for a, b in zip(x, s)]
    require(all(z.denominator == 1 for z in inv), "native divisibility")
    require(max(map(abs, w)) <= 31 and max(map(abs, inv)) <= 31, "native dot bounds")
    delta = F(max(map(abs, scaled)), 7)
    for code, value in zip(q, scaled):
        check_code(code, F(value), delta, 7)
    y = sum(a*b for a, b in zip(w, x))
    require(y == sum(a*b for a, b in zip(scaled, inv)) == row["dot"], "native dot")
    h = delta * sum(a*b for a, b in zip(q, inv))
    require(7*h == row["hat7"] and 49*(y-h)**2 == row["err49"], "native error")
    require((max(v[:4]), max(v[4:]), max(v)) ==
            (row["left"], row["right"], row["parent"]), "native partition")
    t = F(row["p"], row["r"])
    k = F(max(v), v[0])
    for key, z in (("best", k), ("trial", t)):
        loss = proxy(F(v[0]), F(max(v[1:])), row["A"], row["B"], z)
        require(loss * 588 * (row["p"] * row["r"])**2 == row[key], "native proxy")
    require(t >= 1 and row["best"] <= row["trial"], "native optimum")


def examples(rows):
    index = {r["name"]: r for r in rows}
    require(len(index) == len(rows), "duplicate label")

    def value(name, field, j=None):
        x = index[name][field]
        return rational(x if j is None else x[j])

    def energy(name, j=0):
        return value(name, "channel", j)

    def cap(name, j=0):
        return value(name, "cap", j)

    require(energy("grid-0") == 0 < energy("grid-1") == F(2048, 9), "new tie")
    require(cap("grid-1") * 9 == cap("grid-0") * 4, "contraction")
    require(energy("sharp-0") == cap("sharp-0") == 9 * energy("sharp-1")
            and energy("sharp-1") == cap("sharp-1"), "sharp contraction")
    require(energy("expand-1") == energy("expand-2") == 0, "extremum exactness")
    require(cap("expand-1") == cap("expand-2"), "saturated envelope")
    require(energy("expand-1", 2) > energy("expand-2", 2) == 0 and
            cap("expand-2", 2) * 4 == cap("expand-1", 2) * 9, "other channel")
    require(value("uniform-1", "loss") == F(2, 49) and
            value("uniform-4", "loss") == 0, "uniform activation counterexample")
    require(value("conflict-7", "loss") == 0, "simultaneous code alignment")
    require(index["forced-1"]["w"] == [["1", "4", "0"], ["4", "4", "4/7"]],
            "forced conflict weights")
    for scale in (1, 4, 7):
        case = index[f"forced-{scale}"]
        require(case["x"] == [["16"]*4, ["1", "-1"]*2, ["1", "1", "-1", "-1"]],
                "orthogonal inputs")
        require((case["yhat"][1] == case["y"][1]) == (scale == 1),
                "row two is exact only at one")
        require((case["yhat"][0] == case["y"][0]) == (scale != 1),
                "row one alignment")
    first, second = index["conflict-1"], index["conflict-4"]
    for i, candidate in enumerate((second, first)):
        require(candidate["yhat"][i] == candidate["y"][i], "exact row")
        require(candidate["yhat"][1-i] != candidate["y"][1-i], "inexact row")
    require(proxy(F(1), F(4), 256, 1, F(4)) < proxy(F(1), F(4), 256, 1, F(1))
            and proxy(F(4), F(4), 256, 1, F(1)) < proxy(F(4), F(4), 256, 1, F(4)),
            "distinct unique proxy optima")


def sweep():
    """Exercise branch equalities, grid nesting and scale symmetries."""
    trials = 0
    grid = {F(p, r) for r in range(1, 6) for p in range(r, 9*r + 1)}
    for d, m in product(map(F, range(1, 9)), map(F, range(13))):
        k = max(F(1), m/d)
        for t in grid | {k}:
            step = max(m, d*t) / 7
            if d*t <= m:
                require(step == m/7 and step/t == (m/7)/t, "fixed step")
            else:
                require(step/t == d/7 and rtne(d*t, step) == 7, "expansion")
                if m:
                    require(step / (m/7) == t*d/m > 1, "expansion ratio")
            for a, b in ((1, 4096), (256, 3), (0, 1), (1, 0)):
                baseline = proxy(d, m, a, b, k)
                gap = step**2 * (a/t**2 + b) / 12 - baseline
                # Signed difference on each branch, including the clipped kink.
                if t < k:
                    expected = m**2 * a * (1/t**2 - 1/k**2) / 588
                else:
                    expected = d**2 * b * (t**2 - k**2) / 588
                require(gap == expected >= 0, "proxy gap")
                if a and b:
                    require((gap == 0) == (t == k), "uniqueness")
                trials += 1
    require(proxy(F(0), F(1), 1, 1, F(2)) < proxy(F(0), F(1), 1, 1, F(1)),
            "zero target weight")

    partitions = regressions = nested = 0
    for upper in range(1, 33):
        coarse = F(upper, 7)
        for lower in range(upper + 1):
            fine = F(lower, 7)
            for weight in range(-lower, lower + 1):
                old, new = rtne(F(weight), coarse), rtne(F(weight), fine)
                before, after = abs(old * coarse - weight), abs(new * fine - weight)
                require(2 * after <= fine <= coarse and 2 * before <= coarse,
                        "partition envelope")
                if upper == 2 * lower:
                    require(after <= before and (before != 0 or new == 2 * old),
                            "nested grids")
                    nested += 1
                regressions += after > before
                partitions += 1
    require(regressions and rtne(F(3), F(3)) == 1 and rtne(F(3), F(2)) == 2,
            "nonnested grid tie")
    ties = 0
    for bits in (3, 4, 8):
        limit = qmax(bits)
        for k in range(-limit, limit):
            require(rtne(F(2*k+1, 2), F(1)) == k + (k % 2), "signed tie parity")
            ties += 1

    uniform = minimax = 0
    for w in product((-3, -1, 0, 1, 3), repeat=3):
        peak = max(map(abs, w))
        for s in product((F(1, 3), F(1), F(5, 2)), repeat=3):
            z = [v*c for v, c in zip(w, s)]
            top = max(map(abs, z))
            # Common factor 1/(2q) removed from the effective envelopes.
            worst = max(top/c for c in s)
            require(worst >= peak and ((worst == peak) == (top == min(s)*peak)),
                    "minimax bound")
            if peak and all(abs(v) == peak for v in w) and max(s) != min(s):
                require(worst > peak, "strict equal-magnitude obstruction")
            if len(set(s)) == 1:
                for u, v, c in zip(z, w, s):
                    require(rtne(u, top/7) * top/c == rtne(F(v), F(peak, 7)) * peak,
                            "uniform-scale symmetry")
                uniform += 1
            minimax += 1
    return dict(proxy_trials=trials, refinement_weights=partitions,
                nested=nested, realized_regressions=regressions, signed_ties=ties,
                uniform=uniform, minimax=minimax)
