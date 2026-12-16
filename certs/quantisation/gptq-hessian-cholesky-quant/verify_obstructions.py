"""Check obstruction certificates from their defining equations over Q."""

import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


class Invalid(ValueError):
    """A certificate failed a necessary condition."""


def require(condition, name):
    if not condition:
        raise Invalid(name)


def canonical(value):
    # Preserve distinctions between JSON booleans, integers, floats and strings.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def integers(row, n):
    require(type(row) is list and len(row) == n and all(type(v) is int for v in row),
            "integer vector")


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def product_h(h, v):
    return [dot(row, v) for row in h]


def check_gram(x, h, ridge):
    n = len(h)
    require(type(x) is list and len(x) == n, "features")
    for i in range(n):
        integers(x[i], n - 1)
    for i in range(n):
        for j in range(n):
            require(h[i][j] - (ridge if i == j else 0) == 2 * dot(x[i], x[j]), "Gram")


def eliminate(h, shift=0):
    # Symmetric Schur complements, stopping *before* division by a bad pivot.
    work = [[Q(a) for a in row] for row in h]
    for i in range(len(h)):
        work[i][i] += shift
    pivots = []
    while work:
        head = work.pop(0)
        p = head[0]
        pivots.append(p)
        if p <= 0:
            break
        work = [[a - row[0] * b / p for a, b in zip(row[1:], head[1:])] for row in work]
    return pivots


def breakdown(row, h, ridge, singular):
    v = row["direction"]
    integers(v, len(h))
    require(any(v), "zero direction")
    bad, good = eliminate(h), eliminate(h, ridge)
    require(row["pivots"] == list(map(str, bad)), "first breakdown")
    require(row["repaired"] == list(map(str, good)) and min(good) > 0, "repair")
    if singular:
        check_gram(row["x"], h, 0)
        require(not any(product_h(h, v)) and bad[-1] == 0, "null witness")
    else:
        # With coordinate zero fixed, this feasible direction makes the
        # quadratic unbounded below along every line parallel to it.
        require(h[0][0] > 0 and bad[-1] < 0, "indefiniteness")
        require(v[0] == 0 and product_h(h, v) == [-a for a in v], "free eigenvalue -1")


def project(h, w, pinned):
    """Solve the full constrained minimum afresh, keeping pinned errors fixed."""
    free = [i for i in range(3) if i not in pinned]
    e = [w[i] - pinned.get(i, w[i]) for i in range(3)]
    # Solve H_FF e_F = -H_FP e_P by row operations.
    system = [[Q(h[i][j]) for j in free] + [-dot(h[i], e)] for i in free]
    for k, pivot in enumerate(system):
        pivot = [x / pivot[k] for x in pivot]
        for j, row in enumerate(system):
            system[j] = pivot if j == k else [x - row[k] * y for x, y in zip(row, pivot)]
    for i, solution in zip(free, system):
        e[i] = solution[-1]
    gradient = product_h(h, e)
    require(all(gradient[i] == 0 for i in free), "stationarity")
    return [wi - ei for wi, ei in zip(w, e)], dot(e, gradient)


def orders(row, h, ridge):
    check_gram(row["x"], h, ridge)
    require(ridge == 1 and min(eliminate(h)) > 0, "order SPD")
    w = list(map(Q, row["w"]))
    require(len(w) == 3 and list(map(str, w)) == row["w"] and all(0 < x < 1 for x in w),
            "unit cube")
    paths = []
    costs = {}

    def visit(pinned, errors):
        state, cost = project(h, w, pinned)
        order = list(pinned)
        if len(order) == 3:
            z = [pinned[i] for i in range(3)]
            paths.append(dict(order=order, errors=errors, cost=str(cost), z=z))
            costs[tuple(order)] = cost
            return cost, order

        # Incremental OBQ cost equals the new constrained minimum minus
        # the previous one. The latter is common to all choices.
        choices = []
        for j in range(3):
            if j in pinned:
                continue
            nearest = (state[j] + Q(1, 2)) // 1
            delta = state[j] - nearest
            require(abs(delta) < Q(1, 2), "rounding tie")
            trial = pinned.copy()
            trial[j] = nearest
            value, greedy_order = visit(trial, errors + [str(delta)])
            choices.append((value - cost, greedy_order))
        choices.sort()
        require(len(choices) == 1 or choices[0][0] < choices[1][0], "selection tie")
        return cost, choices[0][1]

    _, greedy = visit({}, [])
    act = sorted(range(3), key=lambda j: h[j][j], reverse=True)
    require(len({h[j][j] for j in act}) == 3, "diagonal tie")
    require(canonical(row["paths"]) == canonical(paths), "order traces")
    require(canonical(row["act"]) == canonical(act), "act-order")
    require(canonical(row["greedy"]) == canonical(greedy), "greedy")
    require(costs[0, 1, 2] > costs[tuple(act)], "fixed vs act-order")

    # Outside this box one coordinate costs at least 'outside' since H >= I.
    outside = min(min((2 + t)**2, (3 - t)**2) for t in w)
    lattice = []
    for z in product(range(-1, 3), repeat=3):
        error = [t - u for t, u in zip(w, z)]
        lattice.append((dot(error, product_h(h, error)), list(z)))
    lattice.sort()
    best, point = lattice[0]
    require(best < min(outside, lattice[1][0]), "unique global minimum")
    require(best < min(costs.values()), "all orders lose")
    require(canonical(row["optimum"]) == canonical(dict(cost=str(best), z=point)),
            "optimum")


def normal(bits):
    # Only nonzero normal magnitudes and their two neighbors arise here.
    exponent, fraction = divmod(bits, 1 << 23)
    require(0 < exponent < 255, "normal exponent")
    return ((1 << 23) + fraction) * Q(2)**(exponent - 150)


def rounded(word, x, root=False):
    """Prove the candidate by rational midpoint tests, squaring for sqrt."""
    require(type(word) is str and len(word) == 8, "binary32 word length")
    bits = int(word, 16)
    require(word == f"{bits:08x}" and (bits >> 31) == int(x < 0), "binary32 sign")
    magnitude = bits & 0x7fffffff
    middle = normal(magnitude)
    lower = (normal(magnitude - 1) + middle) / 2
    upper = (normal(magnitude + 1) + middle) / 2
    if root:
        require(x > 0, "sqrt domain")
        lower, upper = lower**2, upper**2
    require(lower < abs(x) < upper or (bits % 2 == 0 and abs(x) in (lower, upper)),
            "nearest-even rounding")
    return -middle if x < 0 else middle


def binary32(row, h, ridge):
    a, b = h[0]
    c = h[1][1]
    pivots = eliminate(h)
    det = pivots[0] * pivots[-1]
    require(min(pivots) > 0 and row["pivots"] == list(map(str, pivots)), "exact SPD")
    require(type(row["det"]) is int and row["det"] == det, "determinant")
    k = row["kappa_floor"]
    require(type(k) is int and 99_000_000 < k < 101_000_000, "conditioning")
    # kappa + 1/kappa = tr(H)^2/det(H) - 2, strictly increasing above 1.
    ratio = (a + c)**2 / det - 2
    require(k + Q(1, k) < ratio < k + 1 + Q(1, k + 1), "condition bracket")
    for r, key in [(0, "trace"), (ridge, "damped_trace")]:
        require(max(abs(a + r), abs(b), abs(c + r)) < 2**24, "exact input")
        require(type(row[key]) is list and len(row[key]) == 5, "trace length")
        root, off, square, pivot, last = row[key]
        l00 = rounded(root, a + r, root=True)
        l10 = rounded(off, b / l00)
        term = rounded(square, l10**2)
        p = rounded(pivot, c + r - term)
        if r:
            require(min(eliminate(h, r)) > 0 and rounded(last, p, root=True) > 0,
                    "damped Cholesky")
        else:
            require(p < 0 and last == "qNaN", "invalid square root")


def verify(row, kind, n):
    require(type(row) is dict and row["kind"] == kind, "case")
    h, ridge = row["h"], row["ridge"]
    require(type(h) is list and len(h) == n, "matrix")
    for vector in h:
        integers(vector, n)
    require(h == list(map(list, zip(*h))), "symmetry")
    require(type(ridge) is int and ridge > 0, "ridge")
    if kind == "order":
        extras = {"x", "w", "paths", "greedy", "act", "optimum"}
        orders(row, h, ridge)
    elif kind == "binary32":
        extras = {"det", "pivots", "kappa_floor", "trace", "damped_trace"}
        binary32(row, h, ridge)
    else:
        extras = {"direction", "pivots", "repaired"}
        if kind == "singular":
            extras.add("x")
        breakdown(row, h, ridge, kind == "singular")
    require(set(row) == extras | {"kind", "h", "ridge"}, "fields")


def mutations(obj):
    """Corrupt every scalar in turn. Also substitute a boolean for an integer."""
    if isinstance(obj, (dict, list)):
        for key in obj if isinstance(obj, dict) else range(len(obj)):
            for changed in mutations(obj[key]):
                copy = obj.copy()
                copy[key] = changed
                yield copy
    elif type(obj) is int:
        yield obj + 1
        if obj in (0, 1):
            yield bool(obj)
    elif len(obj) == 8 and all(c in "0123456789abcdef" for c in obj):
        yield f"{int(obj, 16) ^ 1:08x}"
    elif obj[0] in "0123456789-":
        yield str(Q(obj) + 1)
    else:
        yield obj + "!"


def main():
    cases = [("singular", 2), ("singular", 3), ("indefinite", 3),
             ("order", 3), ("binary32", 2)]
    payload = Path(__file__).with_name("data").joinpath("obstructions.jsonl").read_bytes()
    records = [json.loads(line) for line in payload.splitlines()]
    require(payload == "".join(canonical(row) + "\n" for row in records).encode(),
            "noncanonical JSONL")
    count = 0
    for record, (kind, n) in zip(records, cases, strict=True):
        verify(record, kind, n)
        for bad in mutations(record):
            try:
                verify(bad, kind, n)
            except Invalid:
                count += 1
            else:
                raise Invalid(f"accepted mutation {bad}")
    print(f"obstructions OK cases={len(cases)} permutations=6 lattice=64 "
          f"mutations_rejected={count}")


if __name__ == "__main__":
    main()
