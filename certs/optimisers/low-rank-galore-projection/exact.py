"""Check exact certificate equations from scratch on row-major rational matrices."""

from fractions import Fraction as F


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), f"expected fields {names}")


def rational(value):
    require(type(value) is str, "expected rational string")
    result = F(value)
    require(str(result) == value, "noncanonical fraction")
    return result


def sequence(items, length):
    require(type(items) is list and len(items) == length, f"expected list of length {length}")
    return items


def matrix(raw, m, n):
    return [[rational(x) for x in sequence(row, n)] for row in sequence(raw, m)]


def zero(m, n):
    return [[F(0)] * n for _ in range(m)]


def eye(m):
    return [[F(i == j) for j in range(m)] for i in range(m)]


def transpose(a):
    return [list(col) for col in zip(*a, strict=True)]


def columns(a, lo, hi):
    return [row[lo:hi] for row in a]


def dot(u, v):
    return sum((x * y for x, y in zip(u, v, strict=True)), F(0))


def mul(a, b):
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def scale(k, a):
    return [[k * x for x in row] for row in a]


def add(a, b, k=1):
    return [[x + k * y for x, y in zip(u, v, strict=True)] for u, v in zip(a, b, strict=True)]


def square(a):
    return [[x * x for x in row] for row in a]


def norm2(a):
    return sum((dot(row, row) for row in a), F(0))


def rank(a):
    """Row elimination, with no tolerance and no modification to the certificate."""
    rows = [row.copy() for row in a]
    pivots = 0
    for j in range(len(rows[0])):
        pivot = next((i for i in range(pivots, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[pivots], rows[pivot] = rows[pivot], rows[pivots]
        u = rows[pivots]
        for i in range(pivots + 1, len(rows)):
            v = rows[i]
            factor = v[j] / u[j]
            rows[i] = [x - factor * y for x, y in zip(v, u, strict=True)]
        pivots += 1
    return pivots


def basis(raw, m, r):
    p = matrix(raw, m, r)
    require(mul(transpose(p), p) == eye(r), "basis Gram matrix")
    return p


def project(p, g):
    return mul(p, mul(transpose(p), g))


def projection(row, m, n, r):
    fields(row, "m n r U G R projected total kept discarded")
    u = basis(row["U"], m, m)
    p, c = columns(u, 0, r), columns(u, r, m)
    g = matrix(row["G"], m, n)
    pt, ct = transpose(p), transpose(c)
    h = mul(p, pt)
    # A rank-m basis has an empty complement and a zero complementary projector.
    hc = mul(c, ct) if r < m else zero(m, m)
    require(mul(pt, c) == zero(r, m-r) and add(h, hc) == eye(m), "orthogonal complement")
    coords = mul(pt, g)
    lifted = mul(p, coords)
    remainder = add(g, lifted, -1)
    require(coords == matrix(row["R"], r, n), "coordinates")
    require(lifted == matrix(row["projected"], m, n) == mul(h, g), "reconstruction")
    require(remainder == mul(hc, g) and mul(pt, remainder) == zero(r, n), "residual direction")
    total, kept, lost = (rational(row[key]) for key in ("total", "kept", "discarded"))
    require(total == norm2(g) == kept + lost, "Pythagoras")
    require(kept == norm2(coords) == norm2(lifted), "retained energy")
    require(lost == norm2(mul(ct, g)) == norm2(remainder), "discarded energy")
    return {"complete" if r == m else "proper"}


def truncation(row, m, n, r):
    fields(row, "m n r U V sigma G Q tail excess")
    u, v = basis(row["U"], m, m), basis(row["V"], n, n)
    s = [rational(x) for x in sequence(row["sigma"], m)]
    require(s == sorted(s, reverse=True) and s[-1] >= 0, "singular value order")
    diagonal = zero(m, n)
    for i, x in enumerate(s):
        diagonal[i][i] = x
    g = matrix(row["G"], m, n)
    require(mul(mul(u, diagonal), transpose(v)) == g, "singular value decomposition")
    p, q = columns(u, 0, r), basis(row["Q"], m, r)
    tail, excess = rational(row["tail"]), rational(row["excess"])
    lambdas = [x*x for x in s]
    require(tail == sum(lambdas[r:]) == norm2(add(g, project(p, g), -1)), "optimal tail")
    require(tail + excess == norm2(add(g, project(q, g), -1)), "competing residual")

    # The diagonal of U^T Q Q^T U consists of leverage scores in [0,1].
    a = [dot(v_i, v_i) for v_i in mul(transpose(u), q)]
    require(sum(a) == r and all(0 <= x <= 1 for x in a), "subspace overlap")
    cutoff = lambdas[r-1]
    gaps = [(1-a[i]) * (lambdas[i]-cutoff) for i in range(r)]
    gaps += [a[i] * (cutoff-lambdas[i]) for i in range(r, m)]
    require(min(gaps) >= 0 and sum(gaps) == excess, "Eckart-Young-Mirsky gap")
    require((excess > 0) == any(gaps), "strictness criterion")
    same = mul(p, transpose(p)) == mul(q, transpose(q))
    if r < m and s[r-1] > s[r]:
        require((excess == 0) == same, "strict cutoff")
    tags = {"strict" if excess else "optimal"}
    if not excess and not same and cutoff:
        tags.add("tied optimum")
    if same and q != p:
        tags.add("same span")
    if s[-1] == 0:
        tags.add("rank deficient")
    return tags


def check_leading(p, g):
    """Bound every eigenvalue on the orthogonal complement by a strict gap."""
    m = len(g)
    gram = mul(g, transpose(g))
    ap = mul(gram, p)
    eigenvalues = [dot(u, au) for u, au in zip(transpose(p), transpose(ap), strict=True)]
    for u, au, value in zip(transpose(p), transpose(ap), eigenvalues, strict=True):
        require([value * x for x in u] == au, "left singular vector")
    # On span(P) the matrix below is lambda_min I. On its complement
    # it is lambda_min I - GG^T. Positive Schur pivots certify both.
    rest = add(gram, mul(ap, transpose(p)), -1)
    a = add(scale(min(eigenvalues), eye(m)), rest, -1)
    require(a == transpose(a), "symmetric spectral bound")
    for j in range(m):
        require(a[j][j] > 0, "nonleading basis or no gap")
        for i in range(j + 1, m):
            factor = a[i][j] / a[j][j]
            for k in range(j + 1, m):
                a[i][k] -= factor * a[j][k]


def trajectory(row, m, n, r):
    fields(row, "m n r windows cumulative")
    windows = row["windows"]
    require(r < m and type(windows) is list and len(windows) * r >= m, "rank budget")
    steps, spans = [], set()
    path = [zero(m, n)]
    for window in windows:
        fields(window, "P G eta delta")
        p, g = basis(window["P"], m, r), matrix(window["G"], m, n)
        eta = rational(window["eta"])
        require(eta > 0, "step size")
        check_leading(p, g)
        h = mul(p, transpose(p))
        spans.add(tuple(map(tuple, h)))
        delta = scale(-eta, mul(h, g))
        require(delta == matrix(window["delta"], m, n) and rank(delta) == r, "step rank")
        path.append(add(path[-1], delta))
        steps.append((eta, p, g))
    require(len(spans) >= 2, "subspace switch")
    require(path[-1] == matrix(row["cumulative"], m, n) and rank(path[-1]) == m, "full rank")
    state = path.pop()
    for eta, p, g in reversed(steps):
        state = add(state, project(p, g), eta)
        require(state == path.pop(), "reverse trajectory")
    return {"two windows" if len(steps) == 2 else "many windows"}


def counts(m, n, r):
    """Return the full slots, compressed slots, and exact break-even rank."""
    short, long = min(m, n), max(m, n)
    return 2*m*n, short*r + 2*long*r, F(2*m*n, short + 2*long)


def memory(row, m, n, r):
    fields(row, "m n r full projected ratio threshold")
    full, small, threshold = counts(m, n, r)
    require((full, small) == (rational(row["full"]), rational(row["projected"])), "state slots")
    ratio = F(small, full)
    require(rational(row["ratio"]) == ratio == F(r, min(m, n)) + F(r, 2*max(m, n)), "ratio")
    require(rational(row["threshold"]) == threshold, "break-even rank")
    require((r < threshold) == (small < full) and (r == threshold) == (small == full), "crossover")
    side = "left" if m <= n else "right"
    return {side + (" saves" if small < full else " costs" if small > full else " equal")}


def first_adam(g):
    """One bias-corrected step from zero state, epsilon=1, before the step size."""
    return [[x / (abs(x) + 1) for x in row] for row in g]


def moments(row, m, n, r):
    fields(row, "m n r P beta gradients full reduced defect")
    p, beta = basis(row["P"], m, r), rational(row["beta"])
    require(0 < beta < 1, "EMA decay")
    gradients = row["gradients"]
    require(type(gradients) is list and len(gradients) >= 2, "EMA window")
    full, small = zero(m, n), zero(r, n)
    for raw, f, b in zip(gradients, sequence(row["full"], len(gradients)),
                         sequence(row["reduced"], len(gradients)), strict=True):
        g = matrix(raw, m, n)
        coords = mul(transpose(p), g)
        full = add(scale(beta, full), g, 1-beta)
        small = add(scale(beta, small), coords, 1-beta)
        require(full == matrix(f, m, n) and small == matrix(b, r, n), "EMA recurrence")
        require(small == mul(transpose(p), full), "first moment coordinates")
        require(mul(p, small) == project(p, full), "first moment commutation")
    require(mul(p, coords) == g, "last gradient in span")
    defect = add(mul(p, square(coords)), square(g), -1)
    require(defect == matrix(row["defect"], m, n) and norm2(defect) > 0, "second moment defect")
    # Treat the final in-span gradient in isolation, with both Adam states reset.
    require(mul(p, first_adam(coords)) != first_adam(g), "Adam step")
    return {"Adam step differs"}


def stagnation(row, m, n, r):
    fields(row, "m n r P complement fresh initial target stalled loss old leakage")
    p, fresh = (basis(row[key], m, r) for key in ("P", "fresh"))
    w, target, stalled = (matrix(row[key], m, n) for key in ("initial", "target", "stalled"))
    c = basis(row["complement"], m, m-r)
    require(mul(transpose(p), c) == zero(r, m-r), "stagnation complement")
    cross = mul(transpose(fresh), p)
    require(cross == zero(r, r), "orthogonal switch")
    g = add(w, target, -1)
    residual = add(stalled, target, -1)
    require(w != stalled and add(w, project(p, g), -1) == stalled, "first unit step")
    require(mul(transpose(p), residual) == zero(r, n), "fixed point")
    orthogonal = mul(add(eye(m), mul(p, transpose(p)), -1), g)
    loss = rational(row["loss"])
    require(2*loss == norm2(mul(transpose(c), g)) == norm2(orthogonal) == norm2(residual) > 0,
            "positive plateau")
    require(add(stalled, project(fresh, residual), -1) == target, "one-step recovery")
    # Separate EMA experiment. From zero, beta=1/2 and a previous gradient
    # of 2g produce the nonzero state stored in the old coordinates.
    old = matrix(row["old"], r, n)
    require(old == scale(F(1, 2), mul(transpose(p), scale(2, g))), "saved coordinates")
    rebased = mul(cross, old)
    error = mul(fresh, add(old, rebased, -1))
    require(rebased == zero(r, n) and error == matrix(row["leakage"], m, n), "stale state")
    require(norm2(error) == norm2(old) > 0, "leakage energy")
    # In a new EMA step the current gradient term cancels, leaving beta times the error.
    current = mul(transpose(fresh), residual)
    stale = scale(F(1, 2), add(old, current))
    correct = scale(F(1, 2), add(rebased, current))
    require(mul(fresh, add(stale, correct, -1)) == scale(F(1, 2), error), "EMA leakage")
    # A partial switch makes resetting lossy even for the stored component alone.
    mixed = add(scale(F(3, 5), p), fresh, F(4, 5))
    transported = mul(transpose(mixed), mul(p, old))
    require(mul(transpose(mixed), mixed) == eye(r), "partial switch basis")
    require(norm2(transported) == F(9, 25) * norm2(old), "reset bias")
    return {"stalled"}


CHECKS = {
    "projection": projection,
    "truncation": truncation,
    "trajectory": trajectory,
    "memory": memory,
    "moments": moments,
    "stagnation": stagnation,
}


def verify(family, row):
    require(type(row) is dict and {"m", "n", "r"} <= row.keys(), "missing shape")
    m, n, r = row["m"], row["n"], row["r"]
    require(all(type(x) is int for x in (m, n, r)) and 1 <= r <= min(m, n), "invalid shape")
    require(family == "memory" or m <= n, "left projection requires m <= n")
    return CHECKS[family](row, m, n, r)
