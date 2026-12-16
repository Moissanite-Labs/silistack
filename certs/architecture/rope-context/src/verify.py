"""Standalone certificate checker. No imports from the producer or kernel."""

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import json
from math import gcd, isqrt
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[1] / "data" / "records.jsonl"
LIMIT = 8192
# Bind the published corpus, including choices not constrained by the identities.
CORPUS_SHA256 = "0ab52f48df035bbaa021ce0a56101c27a63ac608ab8a75c5fc94b235a3a2f413"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _convert(x):
    if type(x) is int:
        require(abs(x) < 2**256, "integer too large")
        return x
    if type(x) is str and len(x) <= 512 and re.fullmatch(r"-?[1-9][0-9]*/[1-9][0-9]*", x):
        value = Q(x)
        require(str(value) == x, "fraction must be reduced and nonintegral")
        return value
    if type(x) is list:
        return [_convert(v) for v in x]
    if type(x) is dict:
        return {k: v if k in ("kind", "name") and type(v) is str else _convert(v)
                for k, v in x.items()}
    raise ValueError("invalid numeric value")


def fields(row, keys):
    require(type(row) is dict and row.keys() == set(keys.split()), "wrong fields")


def vector(v, size, bound=None):
    require(type(v) is list and len(v) == size, "vector shape")
    if bound is None:
        require(all(type(a) in (int, Q) for a in v), "nonnumeric entry")
    else:
        require(all(type(a) is int and abs(a) <= bound for a in v), "integer range")
    return v


def integer(n, limit):
    require(type(n) is int and abs(n) <= limit, "index out of range")
    return n


@lru_cache(maxsize=128)
def gaussian(t, m):
    """Power by squaring over Gaussian integers, independent of Chebyshev."""
    a, b = t.as_integer_ratio()
    x, y = b**2 - a**2, 2 * a * b
    g = gcd(x, y)
    x, y = x // g, y // g
    if m < 0:
        y = -y
    d = isqrt(x*x + y*y)
    u, v, n = 1, 0, abs(m)
    while n:
        if n & 1:
            u, v = x*u - y*v, x*v + y*u
        n //= 2
        if n:
            x, y = x*x - y*y, 2*x*y
    return u, v, d**abs(m)


def matrix(t, m):
    x, y, d = gaussian(t, m)
    a, b = Q(x, d), Q(y, d)
    mat = [[a, -b], [b, a]]
    first, second = zip(*mat)
    require(inner(first, second) == 0 and inner(first, first) == inner(second, second) == 1,
            "orthogonality defect")
    require(first[0]*second[1] - first[1]*second[0] == 1, "wrong determinant")
    return mat


def inner(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def apply(bands, x, m):
    return [inner(row, x[i:i+2]) for i in range(0, len(x), 2)
            for row in matrix(bands[(i//2) % len(bands)], m)]


def exact(r):
    fields(r, "kind bands m n shift h codes scales b q k blocks rq joint split "
              "norm_q norm_k direct relative shifted")
    m, n, shift = (integer(r[key], 64) for key in ("m", "n", "shift"))
    bands = vector(r["bands"], 3)
    require(all(0 < t <= 1 and t.denominator <= 32 for t in bands), "unexpected band")
    q, b, scales = (vector(r[key], 12) for key in ("q", "b", "scales"))
    h = vector(r["h"], 3)
    require(len(r["codes"]) == 12 and all(s > 0 for s in scales), "projection shape or scale")
    projected = [s * inner(vector(row, 3, 15), h)
                 for s, row in zip(scales, r["codes"], strict=True)]
    k = [a + bias for a, bias in zip(projected, b)]
    require(k == r["k"], "folded projection")
    require(r["blocks"] == [[row[0] for row in matrix(t, m)] for t in bands], "phase")
    rq, rk = apply(bands, q, m), apply(bands, k, n)
    split = [a + bias for a, bias in zip(apply(bands, projected, n), apply(bands, b, n))]
    require(rq == r["rq"] and rk == r["joint"] == split == r["split"], "affine rotation")
    for x, rx, key in ((q, rq, "norm_q"), (k, rk, "norm_k")):
        require(inner(x, x) == inner(rx, rx) == r[key], "squared norm")
    direct = inner(rq, rk)
    relative_key = apply(bands, k, n-m)
    translated_q, translated_k = apply(bands, q, m+shift), apply(bands, k, n+shift)
    relative = inner(q, relative_key)
    shifted = inner(translated_q, translated_k)
    # Check each head too, so two errors cannot cancel in the sum.
    for head in (slice(0, 6), slice(6, 12)):
        require(inner(rq[head], rk[head]) == inner(q[head], relative_key[head])
                == inner(translated_q[head], translated_k[head]), "per-head score")
    require(direct == relative == shifted == r["direct"] == r["relative"] == r["shifted"],
            "relative score")
    return m


def batch(r):
    fields(r, "kind positions shift bands batches")
    require(r["bands"] == [Q(1, 2), Q(1, 3)] and r["positions"] == [0, 3, 11], "batch layout")
    shift = integer(r["shift"], 65536)
    require(shift + 12 in (8192, 16384, 32768, 65536), "batch context")
    require(type(r["batches"]) is list and len(r["batches"]) == 2, "batch count")

    def transformed(v, position):
        # Both primitive triples have denominator 5. Keep absolute rotated
        # coordinates as integers, clearing denominators in each comparison.
        out = []
        for i in range(0, 8, 2):
            x, y, d = gaussian(r["bands"][(i//2) % 2], position)
            a, b = v[i:i+2]
            out.extend((a*x - b*y, a*y + b*x))
        require(inner(out, out) == inner(v, v) * d**2, "long-context norm")
        return out, d

    for item in r["batches"]:
        fields(item, "q k base translated norm")
        for key, d in (("q", 8), ("k", 8), ("base", 3), ("translated", 3)):
            require(type(item[key]) is list and len(item[key]) == 3, "batch rows")
            for row in item[key]:
                vector(row, d, 7 if d == 8 else None)
        require(item["base"] == item["translated"], "score matrix changed")
        require(item["norm"] == sum(inner(row, row) for row in item["base"]), "matrix norm")
        for delta in (0, shift):
            q, k = ([transformed(x, p+delta) for x, p in zip(item[key], r["positions"])]
                    for key in ("q", "k"))
            for (u, du), row in zip(q, item["base"]):
                for (v, dv), score in zip(k, row):
                    require(inner(u, v)*score.denominator == score.numerator*du*dv,
                            "absolute score")
    return shift


def decreasing(values):
    return all(a > b for a, b in zip(values, values[1:])) and values[-1] > 0


def scaling(r):
    fields(r, "kind bands lo hi ratio scale ramp ntk yarn")
    bands, ramp, ntk, yarn = (vector(r[key], 9) for key in ("bands", "ramp", "ntk", "yarn"))
    lo, hi = integer(r["lo"], 9), integer(r["hi"], 9)
    ratio, scale = r["ratio"], r["scale"]
    require(0 <= lo < hi and scale > 1 and ratio > 1, "invalid scaling parameters")
    require(all(map(decreasing, (bands, ntk, yarn))), "band order")
    require(ramp == sorted(ramp) and ramp[0] == 0 and ramp[-1] == 1, "ramp order")
    for i, (t, w, a, b) in enumerate(zip(bands, ramp, ntk, yarn)):
        if t*lo >= 1:
            require(w == 0, "high band")
        elif t*hi <= 1:
            require(w == 1, "low band")
        else:
            require(w*t*(hi-lo) == 1-lo*t, "ramp interpolation")
        require(a * ratio**i == t, "geometric scaling")
        require((t-b)*scale == w*t*(scale-1), "band interpolation")
    return ratio


def obstruction(r):
    fields(r, "kind name values")
    name, v = r["name"], r["values"]
    if name == "bad_ramp":
        vector(v, 4)
        require(v == [0, Q(3, 4), Q(1, 4), 1] and v != sorted(v), "missing ramp reversal")
        bands = (1, Q(3, 4), Q(2, 3), Q(1, 2))
        out = [t*(1-Q(3, 4)*w) for t, w in zip(bands, v)]
        require(out[1] < out[2], "missing frequency inversion")
    elif name == "nonunit":
        c, s, defect = vector(v, 3)
        require(c*c + s*s - 1 == defect != 0, "missing norm defect")
    elif name == "nonlinear":
        scores = [inner(apply([Q(1, 2)], [1, 2], i**2),
                        apply([Q(1, 2)], [2, -1], (i+1)**2)) for i in (0, 1)]
        require(v == scores and v[0] != v[1], "missing shift defect")
    elif name in ("periodic", "scaled"):
        vector(v, 4 if name == "periodic" else 6, 65536)
        p, q = v[:2]
        require((p, q) == ((7, 32775) if name == "periodic" else (1, 8193)), "alias positions")
        require(matrix(1, p) == matrix(1, q), "no phase collision")
        # With query (1,2) and key (2,-1) the score is 5 sin(theta).
        for pos, expected in zip((p, q), v[2:4]):
            require(expected == 5 * matrix(1, pos)[1][0], "collision score")
        if name == "scaled":
            residues = []
            for pos in (p, q):
                _, y, d = gaussian(2, pos)
                residues.append(5 * y * pow(d, -1, 11) % 11)
            require(residues == v[4:] and residues[0] != residues[1], "unscaled distinction")
    else:
        raise ValueError("unknown obstruction")
    return name


@lru_cache(maxsize=64)
def cycle(m):
    out = []
    for t in (Q(1, 2), Q(1, 3), Q(1, 4), Q(1, 5), 1, 0):
        x, y, d = gaussian(t, m)
        out.extend(round_away(a << 14, d) for a in (x, y))
    return out


def round_away(a, d):
    return (1 if a >= 0 else -1) * ((2*abs(a) + d) // (2*d))


def fixed(r):
    fields(r, "kind m n q k cm cn rq rk score")
    size = len(r["q"])
    require(size in (64, 70, 96, 128, 134), "unexpected fixed width")
    for key, pos in (("q", "m"), ("k", "n")):
        x = vector(r[key], size, 32767)
        coeff = vector(r["c"+pos], size, 16384)
        out = vector(r["r"+key], size, 65534)
        pattern = cycle(integer(r[pos], 65536))
        require(coeff == (pattern * (size//12 + 1))[:size], "table mismatch")
        for i in range(0, size, 2):
            c, s = coeff[i:i+2]
            for j, row in enumerate(((c, -s), (s, c))):
                require(round_away(inner(row, x[i:i+2]), 16384) == out[i+j], "rounded coordinate")
    require(inner(r["rq"], r["rk"]) == r["score"], "integer score")
    return size, r["m"], r["n"]


CHECKS = {"exact": exact, "batch": batch, "scaling": scaling,
          "obstruction": obstruction, "fixed": fixed}
COUNTS = {"exact": 24, "batch": 4, "scaling": 8, "obstruction": 5, "fixed": 50}


def check(line):
    """Check one canonical ASCII line, including its final newline."""
    require(type(line) is bytes and len(line) <= LIMIT, "invalid line size")
    try:
        raw = json.loads(line.decode("ascii"))
        canonical = json.dumps(raw, separators=(",", ":"), sort_keys=True, allow_nan=False)
        require(line == (canonical + "\n").encode("ascii"), "noncanonical JSON")
        record = _convert(raw)
        kind = record["kind"]
        return kind, CHECKS[kind](record)
    except (TypeError, KeyError, IndexError, ArithmeticError, RecursionError) as exc:
        raise ValueError("malformed record") from exc


def verify(path=DATA):
    seen, counts = set(), Counter()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while line := stream.readline(LIMIT+1):
            digest.update(line)
            try:
                key = check(line)
                require(key not in seen, "duplicate case")
                seen.add(key)
                counts[key[0]] += 1
                require(counts[key[0]] <= COUNTS[key[0]], "extra case")
            except ValueError as exc:
                raise ValueError(f"line {len(seen)+1} failed verification") from exc
    require(counts == COUNTS, "incomplete corpus")
    require(digest.hexdigest() == CORPUS_SHA256, "corpus differs from the published fixtures")
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
