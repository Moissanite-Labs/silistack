"""Validate canonical certificate records by checking the claimed identities."""

import json
import re
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import exact as ex

MAX_BYTES = 16384


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(row, names):
    require(set(row) == {"kind", *names.split()}, "missing or unexpected field")


def rational(s, limit=40):
    require(type(s) is str and len(s) <= limit and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", s),
            "invalid rational")
    x = F(s)
    require(str(x) == s, "noncanonical rational")
    return x


def vector(xs, length):
    require(type(xs) is list and len(xs) == length, "wrong vector length")
    return tuple(rational(x) for x in xs)


def matrix(rows):
    require(type(rows) is list and 1 <= len(rows) <= 6 and type(rows[0]) is list
            and 1 <= len(rows[0]) <= 6, "invalid matrix size")
    return tuple(vector(row, len(rows[0])) for row in rows)


def check_rotation(a, q):
    identity = ex.eye(len(a))
    require(ex.transpose(a) == ex.scale(a, -1), "parameter is not skew")
    require(ex.mul(q, ex.add(identity, a)) == ex.sub(identity, a), "wrong Cayley image")
    require(ex.gram(q) == identity and ex.det(q) == 1, "rotation outside SO(n)")


def group(row, native):
    fields(row, "a q det x norm2 w qw gram")
    a, q, x, w, qw, g = (matrix(row[k]) for k in ("a", "q", "x", "w", "qw", "gram"))
    check_rotation(a, q)
    norm = rational(row["norm2"])
    require(rational(row["det"]) == 1, "wrong determinant claim")
    require(len(x[0]) == 1 and ex.frob2(ex.mul(q, x)) == norm == ex.frob2(x), "norm mismatch")
    require(ex.mul(q, w) == qw and ex.gram(qw) == g == ex.gram(w), "Gram mismatch")
    if native:
        require(native.group(a, q, x, w, qw, g, norm), "native group rejection")


def check_angles(a, b, combined, qr):
    n = len(a)
    require(n % 2 == 0 and len(combined) == len(combined[0]) == n, "wrong plane count")
    for m in (a, b, combined):
        require(all(not m[i][j] for i in range(n) for j in range(n) if i // 2 != j // 2),
                "expected disjoint planes")
    check_rotation(combined, qr)
    for j in range(0, n, 2):
        t, u, v = (m[j][j + 1] for m in (a, b, combined))
        require(t * u != 1 and v * (1 - t * u) == t + u, "invalid angle addition")


def pair(row, native):
    fields(row, "a b q r avg defect defect2 gap2 combined")
    a, b, q, r, avg, defect = (matrix(row[k]) for k in ("a", "b", "q", "r", "avg", "defect"))
    check_rotation(a, q)
    check_rotation(b, r)
    check_rotation(ex.scale(ex.add(a, b), F(1, 2)), avg)
    qr = ex.mul(q, r)
    h2, gap = rational(row["defect2"]), rational(row["gap2"])
    require(ex.sub(qr, ex.mul(r, q)) == defect and ex.frob2(defect) == h2, "wrong commutator")
    require(ex.frob2(ex.sub(avg, qr)) == gap, "wrong averaging gap")
    if h2:
        require(row["combined"] is None and gap > 0, "invalid obstruction")
    else:
        check_angles(a, b, matrix(row["combined"]), qr)
    if native:
        require(native.pair(a, b, q, r, avg, defect, gap), "native pair rejection")


def polar(row, native):
    extra = {"optimum": "lower d", "indefinite": "direction better improved",
             "asymmetric": "better improved"}
    kind = row["kind"]
    fields(row, "m u s score " + extra[kind])
    m, u, s = (matrix(row[k]) for k in ("m", "u", "s"))
    n = len(u)
    ident = ex.eye(n)
    require(ex.gram(u) == ident and ex.mul(ex.transpose(u), m) == s and len(s[0]) == n,
            "invalid polar factors")
    score = rational(row["score"])
    require(ex.trace(s) == score, "incorrect objective")
    symmetric = s == ex.transpose(s)
    better = None
    if kind == "optimum":
        lower, d = matrix(row["lower"]), vector(row["d"], n)
        require(symmetric and min(d) >= 0, "invalid semidefinite claim")
        require(len(lower) == len(lower[0]) == n and
                all(lower[i][j] == int(i == j) for i in range(n) for j in range(i, n)),
                "expected unit lower factor")
        require(all(d[j] or not lower[i][j] for i in range(n) for j in range(i)),
                "noncanonical zero pivot column")
        ld = tuple(tuple(x * y for x, y in zip(r, d)) for r in lower)
        require(ex.mul(ld, ex.transpose(lower)) == s, "failed LDL reconstruction")
    else:
        if kind == "indefinite":
            v = (vector(row["direction"], n),)
            form = ex.mul(ex.mul(v, s), ex.transpose(v))[0][0]
            require(symmetric and form < 0, "expected a negative quadratic form")
        else:
            require(not symmetric, "missing skew component")
        better = matrix(row["better"])
        require(len(better) == n and ex.gram(better) == ident, "infeasible alternative")
        require(ex.score(m, better) == rational(row["improved"]) > score, "no strict improvement")
    if native:
        require(native.polar(m, u, s, better), "native polar rejection")


def boundary(row):
    fields(row, "matrix null")
    a, x = matrix(row["matrix"]), matrix(row["null"])
    ident = ex.eye(len(a))
    require(len(x[0]) == 1 and ex.frob2(x) and not ex.frob2(ex.mul(ex.add(ident, a), x)),
            "expected a nonzero null vector of I + A")
    if row["kind"] == "singular":
        require(ex.transpose(a) != ex.scale(a, -1), "a real skew matrix cannot have eigenvalue -1")
    else:
        require(ex.gram(a) == ident and len(a) == 2, "expected a planar orthogonal matrix")
        require(ex.det(a) == (-1 if row["kind"] == "reflection" else 1), "wrong orientation")


def drift(row, native):
    fields(row, "a steps exact binary64 det_error norm2_error gram_error2 q30 q30_residual")
    a, k = row["a"], row["steps"]
    require(type(a) is int and 32 <= a <= 128 and type(k) is int and 200 <= k <= 500,
            "out-of-range drift parameters")
    require(type(row["exact"]) is list and len(row["exact"]) == 2, "missing endpoint")
    c, s = (rational(z, 4300) for z in row["exact"])
    q = ((c, -s), (s, c))
    rot = base = ex.cayley(ex.plane(2, 0, 1, a))
    power = ex.eye(2)
    steps = k
    while steps:
        if steps & 1:
            power = ex.mul(power, base)
        steps >>= 1
        if steps:
            base = ex.mul(base, base)
    require(power == q and ex.gram(q) == ex.eye(2) and ex.det(q) == 1 and
            ex.frob2(ex.mul(q, [[3], [-4]])) == 25, "wrong exact power")

    # Recompute in binary64 as repeated matrix-vector products.
    (p, r), (t, w) = (tuple(map(float, xs)) for xs in rot)
    x, y = 1.0, 0.0
    for _ in range(k):
        x, y = p * x + r * y, t * x + w * y
    delta = x * x + y * y - 1
    h, l = 3 * x + 4 * y, 3 * y - 4 * x
    norm = h * h + l * l - 25
    require(delta and norm and row["binary64"] == [x.hex(), y.hex()] and
            row["det_error"] == delta.hex() and row["norm2_error"] == norm.hex() and
            row["gram_error2"] == (delta * delta + delta * delta).hex(), "wrong drift contrast")

    # Verify all intermediate fixed-point products, including SIMD tails.
    unit = 1 << 30
    block, packed = coefficients(a), (unit, 0)
    lanes = 17
    states = {isa: (packed,) * lanes for isa in native.blocks.paths} if native else {}
    for _ in range(k):
        packed = rotate(packed, block, -unit, unit)
        for isa, state in states.items():
            states[isa] = native.blocks.fuse(state, (block,) * lanes, isa)
            require(states[isa] == (packed,) * lanes, "native Q30 product mismatch")
    require(row["q30"] == list(packed) and all(type(z) is int for z in row["q30"]) and
            type(row["q30_residual"]) is int and
            row["q30_residual"] == sum(z*z for z in packed) - unit**2, "wrong Q30 drift")


def rounded(value, low, high):
    magnitude = int(abs(value) + F(1, 2))
    return min(high, max(low, -magnitude if value < 0 else magnitude))


def coefficients(t):
    # Derive both entries from the rational matrix, independently of the encoder.
    q = ex.cayley(ex.plane(2, 0, 1, t))
    unit = 1 << 30
    return tuple(rounded(row[0] * unit, -unit, unit) for row in q)


def rotate(block, pair, low, high):
    c, s = block
    x, y = pair
    return tuple(rounded(F(z, 1 << 30), low, high) for z in (c*x - s*y, s*x + c*y))


def blocks(row, native):
    fields(row, "left right vector fused result")
    x, fused, result = row["vector"], row["fused"], row["result"]
    require(type(x) is list and 2 <= len(x) <= 256, "invalid vector length")
    n = len(x) // 2
    lo, hi = -(1 << 31), (1 << 31) - 1
    require(all(type(t) is int and lo <= t <= hi for t in x), "expected int32 inputs")
    left, right = (tuple(map(coefficients, vector(row[k], n))) for k in ("left", "right"))
    ab = tuple(rotate(a, b, -(1 << 30), 1 << 30) for a, b in zip(left, right))
    y = tuple(t for i, block in enumerate(ab) for t in rotate(block, x[2*i:2*i+2], lo, hi))
    y += tuple(x[2*n:])
    require(type(fused) is list and all(type(b) is list and all(type(t) is int for t in b)
                                       for b in fused) and fused == list(map(list, ab)), "wrong fusion")
    require(type(result) is list and all(type(t) is int for t in result)
            and result == list(y), "wrong block output")
    if native:
        for isa in (0, *native.blocks.paths):
            out = native.blocks.fuse(left, right, isa)
            require(ab == out and native.blocks.apply_vector(out, x, isa) == y, "native mismatch")


def verify(line, native=None):
    """Check one canonical JSON value, optionally with additional native replay."""
    require(type(line) is bytes and len(line) <= MAX_BYTES and line.isascii(), "invalid line")
    try:
        row = json.loads(line)
        require(type(row) is dict and json.dumps(row, sort_keys=True, separators=(",", ":"),
                                                  allow_nan=False).encode() == line,
                "noncanonical JSON")
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc
    kind = row.get("kind")
    if kind in ("group", "pair", "blocks"):
        {"group": group, "pair": pair, "blocks": blocks}[kind](row, native)
    elif kind in ("optimum", "indefinite", "asymmetric"):
        polar(row, native)
    elif kind in ("singular", "reflection", "half_turn"):
        boundary(row)
    elif kind == "drift":
        drift(row, native)
    else:
        raise ValueError("unknown record kind")
    return kind


def verify_stream(stream, native=None):
    counts = Counter()
    seen = set()
    while line := stream.readline(MAX_BYTES + 2):
        number = len(seen) + 1
        try:
            require(line.endswith(b"\n") and line not in seen, "incomplete or duplicate record")
            seen.add(line)
            counts[verify(line[:-1], native)] += 1
        except ValueError as exc:
            raise ValueError(f"record {number}: {exc}") from exc
    require(counts, "empty corpus")
    return counts
