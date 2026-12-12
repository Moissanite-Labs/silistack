"""Check rational pruning certificates, then hash the exact bytes accepted."""

import hashlib
import sys
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Q(0))


def mv(a, x):
    return tuple(dot(row, x) for row in a)


def transpose(a):
    return tuple(zip(*a, strict=True))


def product(a, b):
    columns = transpose(b)
    return tuple(tuple(dot(row, col) for col in columns) for row in a)


def difference(a, b):
    return tuple(tuple(x - y for x, y in zip(u, v, strict=True))
                 for u, v in zip(a, b, strict=True))


def submatrix(a, rows, cols):
    return tuple(tuple(a[i][j] for j in cols) for i in rows)


def identity(n):
    return tuple(tuple(Q(i == j) for j in range(n)) for i in range(n))


def ldl(a):
    """Factor a symmetric positive definite matrix with unit diagonal L."""
    require(a == transpose(a), "asymmetric matrix")
    n = len(a)
    l = [list(row) for row in identity(n)]
    d = []
    for j in range(n):
        pivot = a[j][j] - sum(l[j][k] * l[j][k] * d[k] for k in range(j))
        require(pivot > 0, "nonpositive LDL pivot")
        d.append(pivot)
        for i in range(j + 1, n):
            cross = sum(l[i][k] * l[j][k] * d[k] for k in range(j))
            l[i][j] = (a[i][j] - cross) / pivot
    ld = tuple(tuple(row[j] * d[j] for j in range(n)) for row in l)
    require(product(ld, transpose(l)) == a, "LDL reconstruction")
    return l, tuple(d)


@lru_cache(maxsize=128)
def inverse(a):
    """Solve LDL^T x = e_i for each column, including the empty system."""
    n = len(a)
    l, d = ldl(a)
    unit = identity(n)
    columns = []
    for e in unit:
        x = list(e)
        for i in range(n):
            x[i] -= dot(l[i][:i], x[:i])
        for i in reversed(range(n)):
            x[i] = x[i] / d[i] - sum(l[j][i] * x[j] for j in range(i + 1, n))
        columns.append(x)
    result = transpose(columns)
    require(result == transpose(result) and product(a, result) == unit, "inverse residual")
    return result


class Fields:
    """Consume exactly one canonical ASCII record, one field at a time."""

    def __init__(self, raw, tag):
        require(len(raw) <= 8192 and raw.endswith(b"\n"), "line length or missing LF")
        name, *tokens = raw[:-1].decode("ascii").split(" ")
        require(name == tag if tag is not None else name in dict(RECORDS), "unexpected tag")
        self.tag = name
        self.tokens = iter(tokens)

    def number(self):
        word = next(self.tokens, "")
        a, sep, b = word.partition("/")
        require(0 < len(a) <= 20 and len(b) <= 19, "number length")
        p = int(a)
        q = int(b) if sep else 1
        require(abs(p) < 2**63 and 0 < q < 2**63, "number range")
        value = Q(p, q)
        require(str(value) == word, "noncanonical number")
        return value

    def integer(self, lo=-(2**63 - 1), hi=2**63 - 1):
        value = self.number()
        require(value.denominator == 1 and lo <= value <= hi, "integer field")
        return value.numerator

    def vector(self, n):
        return tuple(self.number() for _ in range(n))

    def matrix(self, n, cols=None):
        return tuple(self.vector(n if cols is None else cols) for _ in range(n))

    def finish(self):
        require(next(self.tokens, None) is None, "extra fields")


def mask(indices):
    return sum(1 << i for i in indices)


def hessian_and_weights(f, n):
    h, w = f.matrix(n), f.vector(n)
    _, d = ldl(h)
    require(d == f.vector(n), "Hessian pivots")
    return h, w, d


def joint(h, w, m, claim=None):
    """Check both OBS representations, feasibility and the KKT optimality proof."""
    n = len(w)
    k = tuple(i for i in range(n) if i not in m)
    g = inverse(h)
    wm = tuple(w[i] for i in m)
    hkm = submatrix(h, k, m)
    # LDL positivity on the free coordinates proves strict growth in every
    # nonzero feasible direction once the free gradient vanishes.
    free = inverse(submatrix(h, k, k))
    s = submatrix(h, m, m)
    if k and m:
        s = difference(s, product(transpose(hkm), product(free, hkm)))
    require(s == inverse(submatrix(g, m, m)), "Schur identity")
    dual = mv(s, wm)
    expected = tuple(-z for z in mv(submatrix(g, range(n), m), dual))
    if claim is None:
        delta = expected
    else:
        delta, claimed_s, claimed_loss = claim
        require(s == claimed_s, "Schur certificate")
    require(all(delta[i] == -w[i] for i in m), "pruned weights")
    gradient = mv(h, delta)
    require(all(gradient[i] == 0 for i in k), "KKT gradient")
    require(delta == expected, "inverse-Hessian update")
    require(tuple(delta[i] for i in k) == mv(free, mv(hkm, wm)), "restricted update")
    loss = dot(delta, gradient) / 2
    require(loss == dot(wm, dual) / 2, "quadratic loss")
    if claim is not None:
        require(loss == claimed_loss, "loss certificate")
    return delta, loss


def saliency(w, g, i):
    return w[i] * w[i] / (2 * g[i][i])


def check_obs(f, tag):
    n = f.integer(1, 8)
    bits = f.integer(0, (1 << n) - 1)
    m = tuple(i for i in range(n) if bits & (1 << i))
    h, w, _ = hessian_and_weights(f, n)
    claim = f.vector(n), f.matrix(len(m)), f.number()
    _, loss = joint(h, w, m, claim)
    if tag == "MAG":
        require(n == 4, "magnitude witness dimension")
        g = inverse(h)
        best = min(range(n), key=lambda i: saliency(w, g, i))
        wrong = min(range(n), key=lambda i: abs(w[i]))
        require(m == (best,) and wrong != best, "singleton selection")
        _, compensated = joint(h, w, (wrong,))
        naive = w[wrong] * w[wrong] * h[wrong][wrong] / 2
        require(min(naive, compensated) > 100 * loss > 0, "magnitude separation")


def sequential(h, w, order=None):
    """Delete in the given order, or take two greedy steps using updated weights."""
    active = list(range(len(w)))
    current = list(w)
    g = inverse(h)
    total = Q(0)
    pruned = []
    for step in range(2 if order is None else len(order)):
        if order is None:
            j = min(range(len(active)), key=lambda i: saliency(current, g, i))
        else:
            j = active.index(order[step])
        pruned.append(active.pop(j))
        total += saliency(current, g, j)
        rest = [i for i in range(len(current)) if i != j]
        scale = current[j] / g[j][j]
        current = [current[i] - g[i][j] * scale for i in rest]
        g = tuple(tuple(g[i][k] - g[i][j] * g[j][k] / g[j][j] for k in rest)
                  for i in rest)
        require(g == inverse(submatrix(h, active, active)), "inverse downdate")
    final = dict(zip(active, current, strict=True))
    delta = tuple(final.get(i, Q(0)) - wi for i, wi in enumerate(w))
    require((delta, total) == joint(h, w, tuple(sorted(pruned))), "sequential OBS")
    return tuple(pruned), total


PAIRS = tuple(combinations(range(4), 2))


def pair_losses(h, w):
    return {m: joint(h, w, m)[1] for m in PAIRS}


def check_optimal_support(h, w, best, loss):
    delta, _ = joint(h, w, best)
    require(all(w[i] + delta[i] != 0 for i in range(len(w)) if i not in best),
            "zero retained weight")
    # Once the mask is fixed, opposite elimination orders must recover
    # the same joint update and loss. Greedy selection can change the mask.
    for order in (best, best[::-1]):
        require(sequential(h, w, order) == (order, loss), "fixed-mask elimination")


def check_pair(f, tag):
    h, w, d = hessian_and_weights(f, 4)
    losses = pair_losses(h, w)
    require(tuple(losses.values()) == f.vector(6), "pair losses")
    best = min(losses, key=losses.get)
    require(mask(best) == f.integer(), "optimal pair")
    check_optimal_support(h, w, best, losses[best])
    greedy, total = sequential(h, w)
    require(greedy == (f.integer(), f.integer()), "greedy order")
    require(total == f.number(), "greedy loss")
    if tag == "GAP":
        by_size = sorted(range(4), key=lambda i: abs(w[i]))
        magnitude = tuple(sorted(by_size[:2]))
        require(min(total, losses[magnitude]) > losses[best], "pair separation")
    if tag == "ILL":
        require(min(d) * 2**50 < max(d), "pivot spread")


def check_block(f):
    h, w, _ = hessian_and_weights(f, 8)
    left, right = range(4), range(4, 8)
    require(all(h[i][j] == 0 for i in left for j in right), "coupled blocks")
    a = pair_losses(submatrix(h, left, left), w[:4])
    b = pair_losses(submatrix(h, right, right), w[4:])

    def both(u, v):
        return u + tuple(i + 4 for i in v)

    losses = {}
    for u in PAIRS:
        for v in PAIRS:
            m = both(u, v)
            _, loss = joint(h, w, m)
            require(loss == a[u] + b[v] == f.number(), "block losses")
            losses[m] = loss
    best = min(losses, key=losses.get)
    first, second = min(a, key=a.get), min(b, key=b.get)
    local = both(first, second)
    require(best == local and mask(best) == f.integer(), "optimal block mask")
    check_optimal_support(h, w, best, losses[best])
    total = a[first] + b[second]
    require(total == losses[best] == f.number(), "block optimum")


def check_ridge(f):
    x, h0, v = f.matrix(2, 4), f.matrix(4), f.vector(4)
    require(product(transpose(x), x) == h0, "Gram matrix")
    require(any(v) and not any(mv(h0, v)), "nullvector")
    a, b = f.number(), f.number()
    require(0 < a < b, "ridge order")
    da, db = f.vector(4), f.vector(4)
    ga, gb = f.matrix(4), f.matrix(4)
    for t, d, g in ((a, da, ga), (b, db, gb)):
        ht = tuple(tuple(h0[i][j] + (t if i == j else 0) for j in range(4))
                   for i in range(4))
        require(ldl(ht)[1] == d, "ridge pivots")
        require(inverse(ht) == g, "ridge inverse")
        # Differentiating H_t G_t = I gives G'_t = -G_t^2.
        square = product(g, g)
        require(all(square[i][i] > 0 for i in range(4)), "ridge derivative")
    diff = difference(ga, gb)
    predicted = tuple(tuple((b - a) * z for z in row) for row in product(ga, gb))
    require(diff == predicted, "resolvent identity")
    ldl(diff)


def pack(row):
    metadata = [0] * ((len(row) + 7) // 8)
    values = []
    for start in range(0, len(row), 4):
        group = row[start:start + 4]
        coords = [i for i in range(4) if group[i]]
        require(len(coords) == 2, "dense group sparsity")
        i, j = coords
        metadata[start // 8] |= (i | (j << 2)) << (start % 8)
        values.extend((group[i], group[j]))
    return metadata, values


def unpack(metadata, values, x):
    dense = [0] * len(x)
    total = 0
    groups = len(x) // 4
    if groups % 2:
        require(metadata[-1] < 16, "metadata padding")
    for group in range(groups):
        code = metadata[group // 2] >> (4 * (group % 2))
        i, j = code & 3, (code >> 2) & 3
        require(i < j, "index order")
        u, v = values[2 * group:2 * group + 2]
        require(u and v, "stored zero")
        p, q = 4 * group + i, 4 * group + j
        dense[p], dense[q] = u, v
        total += u * x[p] + v * x[q]
    return dense, total


def check_pack(f):
    m, k = f.integer(1, 4), f.integer(4, 128)
    require(k % 4 == 0, "group width")

    def signed16(count):
        return [f.integer(-32768, 32767) for _ in range(count)]

    w = [signed16(k) for _ in range(m)]
    meta = [[f.integer(0, 255) for _ in range((k + 7) // 8)] for _ in range(m)]
    vals = [signed16(k // 2) for _ in range(m)]
    x = signed16(k)
    for row, codes, values in zip(w, meta, vals, strict=True):
        dense, total = unpack(codes, values, x)
        require(row == dense and pack(row) == (codes, values), "packing round trip")
        require(total == dot(row, x) == f.integer(), "SpMV result")


RECORDS = (
    ("OBS", 12), ("MAG", 1), ("PAIR", 12), ("GAP", 1),
    ("ILL", 1), ("BLOCK", 2), ("RIDGE", 3), ("PACK", 4),
)


def verify(path, *, single=False):
    digest = hashlib.sha256()
    line = 0
    with Path(path).open("rb") as stream:
        layout = ((None, 1),) if single else RECORDS
        for expected, count in layout:
            for _ in range(count):
                line += 1
                tag = expected
                raw = stream.readline(8193)
                try:
                    f = Fields(raw, expected)
                    tag = f.tag
                    if tag in ("OBS", "MAG"):
                        check_obs(f, tag)
                    elif tag in ("PAIR", "GAP", "ILL"):
                        check_pair(f, tag)
                    elif tag == "BLOCK":
                        check_block(f)
                    elif tag == "RIDGE":
                        check_ridge(f)
                    elif tag == "PACK":
                        check_pack(f)
                    else:
                        raise ValueError("unknown tag")
                    f.finish()
                except ValueError as exc:
                    raise ValueError(f"line {line} ({tag}) {exc}") from exc
                digest.update(raw)
        require(not stream.read(1), "trailing bytes")
    return digest.hexdigest()


if __name__ == "__main__":
    one = sys.argv[1:2] == ["--one"]
    if len(sys.argv) != 2 + int(one):
        sys.exit("usage: verify.py [--one] FILE")
    try:
        print(verify(sys.argv[-1], single=one))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
