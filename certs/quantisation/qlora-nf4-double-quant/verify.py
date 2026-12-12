"""Check the supplied claims independently of certificate generation."""

import argparse
import ast
import json
from fractions import Fraction as F
from math import factorial
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parent
FORMATS = run_path(str(ROOT / "formats.py"))
QUANTILES = run_path(str(ROOT / "quantiles.py"))
ADAPTER = run_path(str(ROOT / "adapter.py"))
THEOREMS = {
    "normal_quantiles", "nf4_geometry", "zero_obstruction", "discrete_gaussian",
    "binomial", "double_quantisation", "isolation", "rounding_bound", "adapter_equivalence",
}
COUNTEREXAMPLES = {
    "uniform_grid", "uniform_interval", "bimodal", "power_tail", "heavy_tail", "shared_scale",
    "midpoint_flip", "division_flip", "merge_drift",
}
WORDS = (
    0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0,
    0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0,
    0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a,
    0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
)
INT4 = tuple(F(j, 15) for j in range(-15, 16, 2))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names), f"expected fields {names}")


def fraction(text):
    require(type(text) is str, "rational must be a string")
    x = F(text)
    require(str(x) == text, "unreduced or noncanonical rational")
    return x


def rationals(values):
    require(type(values) is list, "expected a list of rationals")
    return tuple(map(fraction, values))


def reject(token):
    raise ValueError(f"non-integer JSON number {token}")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate field")
    return obj


def read(path):
    return json.loads(path.read_bytes(), parse_float=reject, parse_constant=reject,
                      object_pairs_hook=unique)


def check_types(x):
    if type(x) is dict:
        for v in x.values():
            check_types(v)
    elif type(x) is list:
        for v in x:
            check_types(v)
    else:
        require(type(x) in (str, int), "invalid JSON leaf")


def nearest(grid, x):
    # Independent of the generator's midpoint search. min keeps the first tie.
    return min(range(len(grid)), key=lambda j: abs(grid[j] - x))


def positive(word):
    """Decode a finite magnitude by scaling its leading bit and fraction."""
    e, m = word >> 23, word & 0x7fffff
    if e == 0:
        return F(m, 1 << 149)
    return (1 + F(m, 1 << 23)) * F(2)**(e - 127)


def rounded(x):
    """Find the two neighbouring binary32 numbers by integer bisection."""
    lo, hi = 0, 0x7f7fffff
    require(abs(x) <= positive(hi), "overflow in witness")
    while hi - lo > 1:
        k = (hi + lo) // 2
        if positive(k) <= abs(x):
            lo = k
        else:
            hi = k
    k = min((lo, hi), key=lambda i: (abs(positive(i) - abs(x)), i % 2))
    require(FORMATS["binary32"](x) == k + ((x < 0) << 31), "binary32 encoding")
    return positive(k) if x >= 0 else -positive(k)


def check_arithmetic():
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_bytes(), filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                require(type(node.value) not in (float, complex), "inexact numeric literal")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                require(node.func.id not in ("float", "complex"), "host float conversion")
    # Exercise the tie rule on both signs, including subnormals and carries
    # to a new exponent. Each adjacent pair straddles an exact midpoint.
    for e in range(255):
        for low in (e << 23, (e << 23) | 0x7fffff):
            if low == 0x7f7fffff:
                continue
            a, b = positive(low), positive(low+1)
            for sign in (1, -1):
                sign_bit = (1 << 31) if sign < 0 else 0
                require(FORMATS["value"](low | sign_bit) == sign*a, "finite decoding")
                tie = sign*(a + b)/2
                require(FORMATS["binary32"](tie) == (low + (low % 2)) | sign_bit,
                        "round to nearest even")


def geometry(row):
    fields(row, ("levels", "spacings", "cuts", "at_cut", "sign_counts"))
    q = rationals(row["levels"])
    reference = tuple((-1 if w >> 31 else 1) * positive(w & 0x7fffffff) for w in WORDS)
    require(q == reference == FORMATS["LEVELS"] and FORMATS["WORDS"] == WORDS, "NF4 words")
    require((q[0], q[7], q[-1]) == (-1, 0, 1), "anchors")
    counts = [sum(x < 0 for x in q), q.count(0), sum(x > 0 for x in q)]
    require(row["sign_counts"] == counts == [7, 1, 8], "asymmetry")
    for key in ("spacings", "cuts", "at_cut"):
        require(len(row[key]) == 15, "adjacent pair count")
    for i in range(15):
        a, b = q[i:i+2]
        m = fraction(row["cuts"][i])
        require(a < m < b and m - a == b - m, "Voronoi cut")
        require(fraction(row["spacings"][i]) == b - a > 0, "spacing")
        require(row["at_cut"][i] == nearest(q, m) == i, "midpoint tie")
        require(nearest(q, (m + a)/2) == i and nearest(q, (m + b)/2) == i+1, "cut sides")
    return q


def zero(row, levels):
    fields(row, ("int4", "zero_errors", "symmetric_sizes_with_zero"))
    require(rationals(row["int4"]) == INT4 == tuple(-x for x in INT4[::-1]),
            "uniform symmetry")
    errors = [grid[nearest(grid, 0)] for grid in (levels, INT4)]
    require(errors == [0, F(-1, 15)] and rationals(row["zero_errors"]) == tuple(errors),
            "zero representation")
    # Negation fixes only zero. The other orbits each use two distinct levels.
    sizes = row["symmetric_sizes_with_zero"]
    require(sizes == list(range(1, 18, 2)) and 16 not in sizes and (16-1) % 2 == 1,
            "parity obstruction")


def discrete(row, levels, points, win):
    fields(row, ("nf4", "int4"))
    errors = []
    for name, grid in (("nf4", levels), ("int4", INT4)):
        fields(row[name], ("bins", "mse"))
        mass = loss = 0
        for (x, weight), k in zip(points, row[name]["bins"], strict=True):
            require(weight > 0 and -1 <= x <= 1, "distribution")
            require(k == nearest(grid, x), f"{name} nearest")
            mass += weight
            loss += (grid[k] - x)**2 * weight
        mse = fraction(row[name]["mse"])
        require(loss == mass*mse and mass > 0, f"{name} mean squared error")
        errors.append(mse)
    a, b = errors
    require(a < b if win else a > b, "strict MSE ordering")


def heavy_tail(row, core):
    fields(row, ("nf4", "int4", "survival", "remaining_loss"))
    for key in ("survival", "remaining_loss"):
        p = row[key]
        require(type(p) is list and len(p) == 3 and all(type(a) is int for a in p),
                "quadratic numerator")

        def polynomial(n):
            return p[0] + p[1]*n + p[2]*n*n

        # Check R(n)-R(n+1) after multiplying by n(n+1)(n+2)(n+3).
        # Four points determine the polynomial of degree at most three.
        for n in range(1, 5):
            loss = 1 if key == "survival" else (n-1)**2
            require((n+3)*polynomial(n) - n*polynomial(n+1) == 18*loss, "tail identity")
        # Both remainders tend to zero as their denominators are cubic.
        start = F(polynomial(1), 6)
        require(start == (1 if key == "survival" else F(5, 2)), "tail total")
    for name in ("nf4", "int4"):
        require(2*fraction(row[name]) == fraction(core[name]["mse"]) + F(5, 2),
                "mixture loss")
    require(fraction(row["nf4"]) > fraction(row["int4"]), "infinite tail ordering")


def distributions(t, c, levels):
    # Integer masses proportional to the discrete Gaussian and binomial laws.
    gauss = [(F(j, 16), 15**(j*j) * 16**(256-j*j)) for j in range(-16, 17)]
    bell = [(F(k, 32) - 1, factorial(64) // (factorial(k) * factorial(64-k)))
            for k in range(65)]
    require(sum(w for x, w in bell) == 1 << 64, "binomial total")
    discrete(t["discrete_gaussian"], levels, gauss, True)
    discrete(t["binomial"], levels, bell, True)
    discrete(c["uniform_grid"], levels, [(F(k, 64)-1, 1) for k in range(129)], False)
    discrete(c["bimodal"], levels, [(F(i*4, 5), 1) for i in (-1, 1)], False)
    tail = [(F(j, 16), F(225, j*j)) for j in range(-15, 16, 2)]
    discrete(c["power_tail"], levels, tail, False)
    heavy_tail(c["heavy_tail"], c["power_tail"])
    # Each gap of length h contributes twice the integral from 0 to h/2
    # of t^2 times density 1/2, namely h^3/24.
    row = c["uniform_interval"]
    fields(row, ("nf4", "int4"))
    for name, grid in (("nf4", levels), ("int4", INT4)):
        require(24*fraction(row[name]) == sum((b-a)**3 for a, b in zip(grid, grid[1:])),
                "integrated loss")
    require(fraction(row["nf4"]) > fraction(row["int4"]) == F(1, 675), "uniform interval")


def costs(row):
    # Count complete physical fields in one full group.
    n = 16384
    bits = 4*n
    first = 256*32
    second = 256*8 + 32
    require(row == {
        "block": 64, "group": 256, "plain_bpw": str(F(bits+first, n)),
        "fp8_bpw": str(F(256*8, n)), "group_bpw": str(F(32, n)),
        "metadata_bpw": str(F(second, n)), "dq_bpw": str(F(bits+second, n)),
        "saving_bpw": str(F(first-second, n)), "metadata_reduction": str(F(first-second, first)),
    }, "full group bit budget")
    require(F(first-second, n) == F(191, 512) and F(second, n) == F(65, 512),
            "savings and overhead")


def isolation(row, levels):
    fields(row, ("n", "position", "magnitude", "block", "tensor"))
    n, p, m = row["n"], row["position"], row["magnitude"]
    require((n, p, m) == (193, 83, 64), "outlier fixture")
    # All unmodified blocks decode 1 exactly. In the affected region the
    # outlier decodes to itself, while every other weight lands in the zero cell.
    require(levels[nearest(levels, F(1, m))] == 0 and levels[nearest(levels, 1)] == 1,
            "outlier effect")
    for name, size in (("block", 64), ("tensor", n)):
        affected = [i for i in range(n) if i // size == p // size]
        require(row[name] == {"changed": affected, "inexact": size - 1}
                and len(affected) == size, "sharp support bound")
        # Check the partition including every position in the final short block.
        for pos in range(n):
            start = (pos // size) * size
            stop = min(start + size, n)
            require(start <= pos < stop and stop - start <= size
                    and all((i // size == pos // size) == (start <= i < stop)
                            for i in range(n)), "block support")


def scale_grid():
    # In units of 2^-9 the first sixteen values increase by one. The step
    # doubles at each later exponent boundary.
    codes = [F(0)]
    for i in range(126):
        codes.append(codes[-1] + F(1 << max(0, i//8 - 1), 512))
    require(codes[-1] == 448 and codes == [FORMATS["fp8"](c) for c in range(127)], "E4M3")
    return codes


def shared(row, grid):
    fields(row, ("peer", "outlier", "before_after"))
    peer, outlier = fraction(row["peer"]), fraction(row["outlier"])
    require((peer, outlier) == (F(7, 8), 458752), "shared maximum")
    for maximum, rec in zip((peer, outlier), row["before_after"], strict=True):
        factor, index, decoded = rec
        t = fraction(factor)
        require(rounded(t) == t and t * 448 == maximum, "second scale")
        require(index == nearest([t*q for q in grid], peer)
                and t*grid[index] == fraction(decoded), "peer scale")
    require([r[-1] for r in row["before_after"]] == ["7/8", "0"], "shared-scale spill")


def bound(rows, levels, grid):
    # The residual and its decomposition are bilinear in (s, sh) and (q, qh).
    # Checking the four coefficients proves the identity for arbitrary inputs.
    for s, sh in ((1, 0), (0, 1)):
        for q, qh in ((1, 0), (0, 1)):
            require(sh*qh - s*q == s*(qh-q) + qh*(sh-s), "residual coefficient")
    tight = False
    fixtures = [(F(1, 2), F(21, 20), 64), (F(-2, 3), F(19, 16), 128),
                (F(7, 10), F(15, 16), 16), (F(3, 10), F(1, 2000), 1),
                (F(-1, 4), F(3, 512), 1)]
    for row, (q, s, d) in zip(rows, fixtures, strict=True):
        fields(row, ("q", "s", "second", "nf4", "fp8", "error", "bound"))
        require(tuple(fraction(row[k]) for k in ("q", "s", "second")) == (q, s, F(1, d)),
                "rounding fixture")
        i, j = row["nf4"], row["fp8"]
        require(i == nearest(levels, q) and j == nearest(grid, s*d), "rounded indices")
        qh, sh = levels[i], grid[j]/d
        a, b = s*(qh-q), qh*(sh-s)
        require(fraction(row["error"]) == abs(sh*qh - s*q) == abs(a+b)
                <= abs(a)+abs(b) == fraction(row["bound"]), "triangle inequality")
        tight |= a*b > 0
    require(tight, "attained bound with both errors nonzero")


def flips(rows, levels, stored):
    cases = [(5, 9), (7, 9), (10, 9)] if stored else [(0, 3), (12, 9)]
    for row, (k, s) in zip(rows, cases, strict=True):
        fields(row, ("cut", "scale", "weight", "stored_weight", "ratio", "rounded", "bins"))
        require((row["cut"], row["scale"]) == (k, s) and rounded(s) == s, "scale")
        m = (levels[k]+levels[k+1])/2
        w = fraction(row["weight"])
        require(w == (rounded(m*s) if stored else m*s) and abs(w) < s, "block input")
        require(fraction(row["stored_weight"]) == rounded(w), "weight conversion")
        exact, result = w/s, rounded(rounded(w)/s)
        require(exact == fraction(row["ratio"]) and result == fraction(row["rounded"]),
                "normalisation")
        if stored:
            require(rounded(w) == w and exact > m >= result, "division alone")
        else:
            require(exact == m and rounded(exact) == result > m, "exact midpoint")
        bins = [nearest(levels, v) for v in (exact, result)]
        require(row["bins"] == bins and set(bins) == {k, k+1}, "bin flip")


def verify(doc):
    check_types(doc)
    fields(doc, ("theorems", "counterexamples"))
    t, c = doc["theorems"], doc["counterexamples"]
    fields(t, THEOREMS)
    fields(c, COUNTEREXAMPLES)
    levels = geometry(t["nf4_geometry"])
    QUANTILES["verify"](t["normal_quantiles"], levels)
    zero(t["zero_obstruction"], levels)
    distributions(t, c, levels)
    costs(t["double_quantisation"])
    isolation(t["isolation"], levels)
    grid = scale_grid()
    shared(c["shared_scale"], grid)
    bound(t["rounding_bound"], levels, grid)
    flips(c["midpoint_flip"], levels, False)
    flips(c["division_flip"], levels, True)
    ADAPTER["verify"]({"adapter_equivalence": t["adapter_equivalence"],
                       "merge_drift": c["merge_drift"]}, levels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=ROOT / "data/certificates.json")
    check_arithmetic()
    verify(read(parser.parse_args().file))
    print(f"Verified {len(THEOREMS)} theorems and {len(COUNTEREXAMPLES)} counterexamples")
