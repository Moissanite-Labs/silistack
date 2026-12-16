"""Independent odds, support, moment, interval and binary32 checks."""

import ctypes
import json
import math
from fractions import Fraction as Q
from pathlib import Path


class Invalid(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Invalid(reason)


def schema(row, names):
    need(set(row) == {"kind", *names.split()}, "wrong fields")


def rational(value):
    need(type(value) is str and len(value) <= 640, "rational encoding")
    try:
        number = Q(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise Invalid("bad rational") from exc
    need(str(number) == value, "noncanonical rational")
    return number


def vector(values, length):
    need(type(values) is list and len(values) == length, "vector size")
    return tuple(map(rational, values))


def law(values, length):
    q = vector(values, length)
    need(min(q) >= 0 and sum(q) == 1, "distribution")
    return q


def integers(values, expected):
    need(type(values) is list and all(type(x) is int for x in values)
         and tuple(values) == expected, "integer inputs")


def odds(p, z, temperature=1):
    """Use only pairwise odds and normalization, never a partition sum."""
    need(min(p) > 0 and sum(p) == 1 and len(z) == len(p), "positive law")
    for i in range(1, len(p)):
        exponent = Q(z[i] - z[0]) / temperature
        need(exponent.denominator == 1 and abs(exponent) <= 512, "odds exponent")
        n = int(exponent)
        need(p[i] * (1 << max(-n, 0)) == p[0] * (1 << max(n, 0)), "odds")


def missing(p, q):
    return {i for i, x in enumerate(p) if x > 0 and q[i] == 0}


def support(row, n):
    schema(row, "p q n forward reverse")
    integers([row["n"]], (n,))
    p, q = law(row["p"], 3), law(row["q"], 3)
    need(p == (Q(1, 2), Q(1, 2), 0) and q[2] == 0, "adjacent modes")
    need(not missing(q, p), "reverse finite")
    if n == 0:
        need(missing(p, q) == {1} and row["forward"] == "infinite", "lost mode")
        need(q[0] == 2*p[0] and rational(row["reverse"]) == 1, "endpoint bits")
        return

    e = q[1]
    need(e * (1 << n) == 1 and not missing(p, q), "positive smoothing")
    f, g = vector(row["forward"], 2)
    r, s = vector(row["reverse"], 2)
    need(2*(1+f) == n and (g-f)*q[0] == e, "forward interval")
    need(1-s == n*e and s-r == 2*e, "reverse interval")
    # Bound d = -log2(1-e) by a tighter series enclosure than the one stored.
    lo = 4*e / 3
    hi = 3 * (e + e*e / (2*q[0])) / 2
    need(0 <= f < Q(n-2, 2) + lo/2 <= Q(n-2, 2) + hi/2 < g, "forward bits")
    need(0 <= r < 1-n*e-q[0]*hi <= 1-n*e-q[0]*lo < s < 1, "reverse bits")


def modes(row, i):
    schema(row, "p q index gap reverse recall")
    integers([row["index"]], (i,))
    p, q = law(row["p"], 3), law(row["q"], 3)
    need(p == (Q(1, 2), 0, Q(1, 2)), "separated modes")
    a, b, c = q
    gap = rational(row["gap"])
    if row["kind"] == "curve":
        r = Q(abs(i), 16)
        need((a >= b >= c if i <= 0 else c >= b >= a), "mode ordering")
        need(3*max(a, c) == 1+2*r and 3*b == 1-r*r, "curve")
        need(9*gap == r*r*(3-2*r) and 9*(gap + a*c) == 1, "curve factorization")
        need((gap == 0) == (i == 0), "unique uniform maximum")
    else:
        need(a >= b == c and 24*c == i, "linear branch")
        need(gap == 2*(c-Q(1, 4))**2 and 8*(gap + a*c) == 1, "completed square")
        need((gap == 0) == (i == 6), "unique linear maximum")

    lost = missing(p, q)
    recall = rational(row["recall"])
    need(recall == 1-sum(p[j] for j in lost), "teacher mass recalled")
    if missing(q, p):
        need(row["reverse"] == "infinite" and not lost, "forbidden valley")
    else:
        need(max(q) == 1 and recall == Q(1, 2), "mode drop")
        need(rational(row["reverse"]) == 1, "single-mode cost")


def collapse(row, k):
    schema(row, "k left right q hard_bits hard_gradient gradients energy")
    integers([row["k"]], (k,))
    left, right = row["left"], row["right"]
    integers(left, tuple(reversed(range(k))))
    integers(right, (left[0], *reversed(left[1:])))
    q = law(row["q"], k)
    need(2*q[0] == 1 and q[-2] == q[-1], "student endpoints")
    need(all(2*q[i] == q[i-1] for i in range(1, k-1)), "student odds")
    hard = vector(row["hard_gradient"], k)
    need(rational(row["hard_bits"]) == 1, "hard loss")
    need(all(q[i]-hard[i] == int(i == 0) for i in range(k)), "one-hot target")
    grads = row["gradients"]
    need(type(grads) is list and len(grads) == 2, "two soft gradients")
    g, h = (vector(v, k) for v in grads)
    for z, grad in ((left, g), (right, h)):
        odds([q[i]-grad[i] for i in range(k)], z)
    d = [g[i]-h[i] for i in range(1, k)]
    need(g[0] == h[0] and sum(d) == 0, "conserved runner-up mass")
    pair_sum = sum((x-y)**2 for x in d for y in d)
    need(pair_sum == 2*(k-1)*rational(row["energy"]) > 0, "dark contrast")


def mismatch(row, spec):
    schema(row, "teacher_T student_T t p q gradient optimum")
    a, b, shape = spec
    integers([row["teacher_T"], row["student_T"]], (a, b))
    t = row["t"]
    integers(t, tuple(1+x*a*b for x in shape))
    k = len(t)
    p, q = law(row["p"], k), law(row["q"], k)
    odds(p, t, a)
    odds(q, t, b)
    grad = vector(row["gradient"], k)
    need(sum(grad) == 0 and any(grad), "nonzero gradient at equality")
    need(all(p[i] + b*grad[i] == q[i] for i in range(k)), "gradient")
    opt = vector(row["optimum"], k)
    need(all(a*opt[i] == b*t[i] for i in range(k)), "representative")
    odds(p, opt, b)
    odds(p, [x + Q(11, 13) for x in opt], b)


# Only the following numerical experiment uses floating point.
expf = ctypes.CDLL(None).expf
expf.argtypes = [ctypes.c_float]
expf.restype = ctypes.c_float


def f32(x):
    return ctypes.c_float(x).value


def binary32(row, m):
    overflow = row["kind"] == "overflow"
    schema(row, "z T exact naive shifted" + ("" if overflow else " forward"))
    z, temp = row["z"], rational(row["T"])
    integers(z, (m, m-1) if overflow else (0, -(m//16)))
    need(temp == (1 if overflow else Q(1, 16)), "temperature")
    p = law(row["exact"], 2)
    odds(p, z, temp)
    args = [f32(f32(x * math.log(2)) / float(temp)) for x in z]
    for label in ("naive", "shifted"):
        shift = max(args) if label == "shifted" else 0
        u, v = (f32(x-shift) for x in args)
        a, b = expf(u), expf(v)
        denominator = f32(a+b)
        out = [f32(x/denominator) for x in (a, b)]
        if overflow and not shift:
            need(Q(min(u, v)) > 128*Q(7, 10) and math.isinf(min(a, b)), "overflow")
            need(all(map(math.isnan, out)) and row[label] == ["nan", "nan"], "inf/inf")
        elif overflow:
            need(all(0 < x < 1 for x in out) and row[label] == ["positive"]*2,
                 "finite shifted softmax")
        else:
            need(Q(v) < -150*Q(7, 10) and b == 0 and out == [1, 0], "underflow")
            need(row[label] == ["positive", "zero"], "flushed tail")
            need(missing(p, out) == {1} and row["forward"] == "infinite", "lost support")


def cases():
    for n in (0, 2, 3, *(2**j for j in range(2, 11))):
        yield "support", support, n
    for i in range(-16, 17):
        yield "curve", modes, i
    for i in range(9):
        yield "linear", modes, i
    for k in (*range(3, 9), 12, 16):
        yield "collapse", collapse, k
    for pair in ((1, 2), (2, 3), (1, 4)):
        for a, b in (pair, pair[::-1]):
            for shape in ((0, 1, -2), (2, 3, -1, 3)):
                yield "mismatch", mismatch, (a, b, shape)
    for m in (160, 192, 256):
        for name in ("overflow", "underflow"):
            yield name, binary32, m


def check(row, case):
    kind, fn, spec = case
    need(type(row) is dict and row.get("kind") == kind, "case order")
    fn(row, spec)


def changes(x):
    if type(x) is list:
        yield x[:-1]
        for j, y in enumerate(x):
            for z in changes(y):
                yield x[:j] + [z] + x[j+1:]
    elif type(x) is int:
        yield x+1
    elif x in ("infinite", "nan", "zero", "positive"):
        yield "1"
    else:
        yield str(rational(x)+1)


def corruptions(row):
    yield {**row, "extra": 0}
    for field in row:
        yield {k: v for k, v in row.items() if k != field}
        if field != "kind":
            for value in changes(row[field]):
                yield {**row, field: value}


def simplex():
    """Exhaust the denominator-96 simplex, including both continuous optima."""
    n = 96
    count = 0
    left, middle = [], []
    for a in range(n + 1):
        for c in range(n - a + 1):
            b = n - a - c
            count += 1
            if a >= b >= c:
                left.append((a, b, c))
                # Two nonnegative gaps, the first from the boundary b = c.
                need(n*n - 8*a*c == 8*c*(b-c) + (4*c-n)**2, "linear gap")
            if b >= max(a, c):
                middle.append((a, b, c))
                need(3*b >= n and 4*a*c <= (n-b)**2, "central peak")

    def optima(points):
        best = max(a*c for a, _, c in points)
        forward = [q for q in points if q[0]*q[2] == best]
        finite_reverse = [q for q in points if q[1] == 0]
        return forward, finite_reverse

    need(optima(left) == ([(48, 24, 24)], [(96, 0, 0)]), "left optimum")
    need(optima(middle) == ([(32, 32, 32)], []), "middle optimum")
    return count


def main():
    path = Path(__file__).resolve().parent / "data" / "witnesses.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    tests = list(cases())
    need(len(lines) == len(tests), "wrong witness count")
    selected = {}
    killed = 0
    for line_no, (line, test) in enumerate(zip(lines, tests), 1):
        row = json.loads(line)
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        need(canonical.encode("ascii") == line, "noncanonical JSON")
        try:
            check(row, test)
        except Invalid as exc:
            raise Invalid(f"witness {line_no} failed ({exc})") from exc
        if test[0] in ("curve", "linear"):
            selected[test[0], test[2]] = law(row["q"], 3)
        for damaged in corruptions(row):
            try:
                check(damaged, test)
            except Invalid:
                killed += 1
            else:
                raise Invalid(f"undetected corruption at witness {line_no}")
    left, uniform, right = (selected["curve", j] for j in (-16, 0, 16))
    better = selected["linear", 6]
    need(tuple(a+b for a, b in zip(left, right)) == (1, 0, 1), "teacher midpoint")
    need(all(left[i]+3*uniform[i] == 4*better[i] for i in range(3)), "convex mixture")
    need(better[0]*better[2] > uniform[0]*uniform[2], "linear improvement")
    print(f"witnesses PASS rows={len(lines)} mutations={killed} binary32=6 simplex={simplex()}")


if __name__ == "__main__":
    main()
