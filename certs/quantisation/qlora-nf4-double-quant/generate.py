"""Construct the rational witnesses. Write one canonical JSON document."""

import json
from bisect import bisect_left
from fractions import Fraction as F
from math import comb
from pathlib import Path
from runpy import run_path


def module(name):
    return run_path(str(Path(__file__).with_name(name + ".py")))


formats = module("formats")
binary32, value, nf4 = (formats[k] for k in ("binary32", "value", "LEVELS"))
scales = tuple(formats["fp8"](i) for i in range(127))
uniform = tuple(F(2*i - 15, 15) for i in range(16))


def cuts(table):
    return [(a + b) / 2 for a, b in zip(table, table[1:])]


def encode(x, table=nf4):
    return bisect_left(cuts(table), x)


def geometry():
    return {
        "levels": list(map(str, nf4)),
        "spacings": [str(b - a) for a, b in zip(nf4, nf4[1:])],
        "cuts": list(map(str, cuts(nf4))),
        "at_cut": [encode(m) for m in cuts(nf4)],
        "sign_counts": [sum(q < 0 for q in nf4), nf4.count(0), sum(q > 0 for q in nf4)],
    }


def zero():
    return {
        "int4": list(map(str, uniform)),
        "zero_errors": [str(table[encode(0, table)]) for table in (nf4, uniform)],
        "symmetric_sizes_with_zero": [2*n + 1 for n in range(9)],
    }


def discrete(points):
    total = sum(w for x, w in points)
    result = {}
    for name, table in (("nf4", nf4), ("int4", uniform)):
        cells = [encode(x, table) for x, w in points]
        err = sum(w * (x - table[k])**2 for (x, w), k in zip(points, cells, strict=True))
        result[name] = {"bins": cells, "mse": str(err / total)}
    return result


def heavy_tail(core):
    # Half the mass is on the bounded core. For the other half choose a
    # symmetric sign and magnitude n >= 1. Numerators have ascending powers,
    # with denominator n(n+1)(n+2) for each of the two remainder functions.
    tail = {"survival": [6, 0, 0], "remaining_loss": [6, -9, 18]}
    loss = F(sum(tail["remaining_loss"]), 6)
    for name in ("nf4", "int4"):
        tail[name] = str((F(core[name]["mse"]) + loss) / 2)
    return tail


def interval(table):
    # Integrate squared error over every cell, with uniform density 1/2.
    edges = [F(-1), *cuts(table), F(1)]
    return sum(((b - q)**3 - (a - q)**3) / 6
               for q, a, b in zip(table, edges, edges[1:]))


def costs():
    first, second = 64, 256
    raw = F(32, first)
    codes, group = F(8, first), F(32, first * second)
    saving = raw - codes - group
    return {
        "block": first, "group": second, "plain_bpw": str(4 + raw),
        "fp8_bpw": str(codes), "group_bpw": str(group),
        "metadata_bpw": str(codes + group), "dq_bpw": str(4 + codes + group),
        "saving_bpw": str(saving), "metadata_reduction": str(saving / raw),
    }


def reconstruct(xs, width):
    out = []
    for i in range(0, len(xs), width):
        block = xs[i:i+width]
        s = max(map(abs, block))
        out.extend(s * nf4[encode(x / s)] if s else F(0) for x in block)
    return out


def isolation():
    n, pos, magnitude = 193, 83, 64
    xs = [F(1)] * n
    xs[pos] = F(magnitude)
    result = {"n": n, "position": pos, "magnitude": magnitude}
    for name, width in (("block", 64), ("tensor", n)):
        ys = reconstruct(xs, width)
        result[name] = {
            "changed": [i for i, y in enumerate(ys) if y != 1],
            "inexact": sum(x != y for x, y in zip(xs, ys, strict=True)),
        }
    return result


def shared_scale():
    # The maximum of a whole group sets the scale for its FP8 codes.
    peer, outlier = F(7, 8), F(448 * 1024)
    pairs = []
    for maximum in (peer, outlier):
        second = maximum / scales[-1]
        code = encode(peer / second, scales)
        pairs.append([str(second), code, str(second * scales[code])])
    return {"peer": str(peer), "outlier": str(outlier), "before_after": pairs}


def rounding():
    rows = []
    for q, s, t in ((F(1, 2), F(21, 20), F(1, 64)),
                    (F(-2, 3), F(19, 16), F(1, 128)),
                    (F(7, 10), F(15, 16), F(1, 16)),
                    (F(3, 10), F(1, 2000), F(1)),
                    (F(-1, 4), F(3, 512), F(1))):
        k, c = encode(q), encode(s / t, scales)
        qh, sh = nf4[k], t * scales[c]
        error = abs(sh*qh - s*q)
        bound = abs(s)*abs(qh - q) + abs(qh)*abs(sh - s)
        rows.append({"q": str(q), "s": str(s), "second": str(t),
                     "nf4": k, "fp8": c, "error": str(error), "bound": str(bound)})
    return rows


def flip(k, scale, stored):
    w = cuts(nf4)[k] * scale
    rounded_w = value(binary32(w))
    if stored:
        w = rounded_w
    exact = w / scale
    rounded = value(binary32(rounded_w / scale))
    return {"cut": k, "weight": str(w), "scale": scale, "stored_weight": str(rounded_w),
            "ratio": str(exact), "rounded": str(rounded), "bins": [encode(exact), encode(rounded)]}


def generate():
    adapter = module("adapter")["generate"](nf4)
    theorems = {
        "normal_quantiles": module("quantiles")["generate"](nf4),
        "nf4_geometry": geometry(),
        "zero_obstruction": zero(),
        "discrete_gaussian": discrete([(F(j, 16), F(15, 16)**(j*j)) for j in range(-16, 17)]),
        "binomial": discrete([(F(j - 32, 32), comb(64, j)) for j in range(65)]),
        "double_quantisation": costs(),
        "isolation": isolation(),
        "rounding_bound": rounding(),
        "adapter_equivalence": adapter["adapter_equivalence"],
    }
    core = discrete([(F(j, 16), F(1, j*j)) for j in range(-15, 16, 2)])
    counterexamples = {
        "uniform_grid": discrete([(F(j, 64), 1) for j in range(-64, 65)]),
        "uniform_interval": {"nf4": str(interval(nf4)), "int4": str(interval(uniform))},
        "bimodal": discrete([(F(-4, 5), 1), (F(4, 5), 1)]),
        "power_tail": core,
        "heavy_tail": heavy_tail(core),
        "shared_scale": shared_scale(),
        "midpoint_flip": [flip(0, 3, False), flip(12, 9, False)],
        "division_flip": [flip(k, 9, True) for k in (5, 7, 10)],
        "merge_drift": adapter["merge_drift"],
    }
    return {"theorems": theorems, "counterexamples": counterexamples}


if __name__ == "__main__":
    print(json.dumps(generate(), sort_keys=True, indent=2, allow_nan=False))
