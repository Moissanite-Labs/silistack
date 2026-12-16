"""Verify rational rectangular polar decompositions and polynomial updates."""

from fractions import Fraction as Q
from itertools import combinations
from operator import mul


def require(ok, label):
    if not ok:
        raise ValueError(label)


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "field set")


def scalar(raw):
    require(type(raw) is str, "expected rational string")
    try:
        q = Q(raw)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc
    require(str(q) == raw, "noncanonical rational")
    return q


def vector(raw, length):
    require(type(raw) is list and len(raw) == length, "vector length")
    return tuple(map(scalar, raw))


def matrix(raw, height, width):
    require(type(raw) is list and len(raw) == height, "matrix height")
    return tuple(vector(row, width) for row in raw)


def transpose(x):
    return tuple(zip(*x, strict=True))


def product(x, y):
    columns = transpose(y)
    return tuple(tuple(sum(map(mul, row, col)) for col in columns) for row in x)


def combine(a, x, b, y):
    return tuple(tuple(a*u + b*v for u, v in zip(rx, ry, strict=True))
                 for rx, ry in zip(x, y, strict=True))


def diagonal(values, width):
    return tuple(tuple(s if i == j else 0 for j in range(width))
                 for i, s in enumerate(values))


def identity(n):
    return diagonal([1] * n, n)


def squared(x):
    return sum(e*e for row in x for e in row)


def inner(x, y):
    return sum(sum(map(mul, rx, ry)) for rx, ry in zip(x, y, strict=True))


def check_maps(cases, index, sigma, g, right, pullback):
    m, n = len(g), len(right)
    coefficients = (
        (Q(3, 2), Q(-1, 2), Q(0)),
        (Q(15, 8), Q(-10, 8), Q(3, 8)),
        (Q(34445, 10000), Q(-47750, 10000), Q(20315, 10000)),
        (Q(index - 23, 7), Q(index % 7 - 3, 11), Q(index % 5 - 2, 3)),
    )
    require(type(cases) is list and len(cases) == len(coefficients), "map count")
    for case, (a, b, c) in zip(cases, coefficients, strict=True):
        fields(case, "coeff y defect leakage")
        require(vector(case["coeff"], 3) == (a, b, c), "polynomial coefficients")
        y = matrix(case["y"], m, n)
        # Right-Gram Horner evaluation, with no singular vectors in this step.
        partial = combine(b, g, c, product(g, right))
        require(y == combine(a, g, 1, product(partial, right)), "matrix polynomial")

        signed = [a*s + b*s**3 + c*s**5 for s in sigma]
        diff = combine(1, pullback(y), -1, diagonal(signed, n))
        require(scalar(case["leakage"]) == squared(diff) == 0, "mode leakage")
        defect = combine(1, product(y, transpose(y)), -1, identity(m))
        require(scalar(case["defect"]) == squared(defect) ==
                sum((1 - s*s)**2 for s in signed), "row orthogonality defect")


def check_calibration(case, sigma, g, right, pullback):
    m, n = len(g), len(right)
    f2, nuclear = squared(g), sum(sigma)
    require(scalar(case["fro2"]) == f2 == sum(s*s for s in sigma), "Frobenius norm")
    require(scalar(case["nuclear"]) == nuclear, "nuclear norm")
    positive = [s for s in sigma if s > 0]
    rank = len(positive)
    if not rank:
        require(all(case[k] is None for k in ("ratio2", "min2", "normalized")),
                "zero gradient normalization")
        return

    # Gap identities use only the positive singular values, even at deficient rank.
    ratio = scalar(case["ratio2"])
    require(1 <= ratio <= rank and ratio*f2 == nuclear**2, "dual norm ratio")
    require(nuclear**2 - f2 == sum(2*x*y for x, y in combinations(positive, 2)),
            "lower gap")
    require(rank*f2 - nuclear**2 == sum((x-y)**2 for x, y in combinations(positive, 2)),
            "upper gap")
    smallest = scalar(case["min2"])
    require(0 < rank*smallest <= 1 and smallest*f2 == min(positive)**2,
            "slow positive mode")

    # Work with sqrt(f2) times the first cubic iterate. Its entries stay rational.
    y = matrix(case["normalized"], m, n)
    require(y == combine(Q(3, 2), g, -Q(1, 2)/f2, product(g, right)),
            "normalized matrix step")
    modes = []
    for s in sigma:
        t = s*s / f2
        z = s * (3 - t) / 2
        require(0 <= t <= 1 and s <= z <= 3*s/2 and z*z <= f2, "cubic gain")
        require((z == s) == (t in (0, 1)), "cubic strict gain")
        require(1 - z*z/f2 == (1 - t)**2 * (1 - t/4), "cubic residual")
        modes.append(z)
    require(pullback(y) == diagonal(modes, n), "normalized pullback")


def check_case(case, index):
    fields(case, "id u v sigma g gram polar support nuclear fro2 ratio2 min2 normalized maps")
    require(type(case["id"]) is int and case["id"] == index, "case order")
    m = 1 + index % 4
    n = m + (index // 4) % 3
    u = matrix(case["u"], m, m)
    v = matrix(case["v"], n, n)
    sigma = vector(case["sigma"], m)
    require(sigma == tuple(sorted(sigma, reverse=True)) and sigma[-1] >= 0, "spectrum")
    ut = transpose(u)
    require(product(ut, u) == identity(m) and product(transpose(v), v) == identity(n),
            "orthogonal bases")

    def pullback(x):
        return product(product(ut, x), v)

    g = matrix(case["g"], m, n)
    gram = matrix(case["gram"], m, m)
    polar = matrix(case["polar"], m, n)
    support = matrix(case["support"], m, n)
    require(pullback(g) == diagonal(sigma, n), "rectangular SVD")
    require(gram == product(g, transpose(g)), "Gram")
    require(pullback(polar) == diagonal([1] * m, n), "polar completion")
    require(product(polar, transpose(polar)) == identity(m), "polar isometry")
    mask = [int(s > 0) for s in sigma]
    require(pullback(support) == diagonal(mask, n), "partial isometry")
    require(product(product(support, transpose(support)), support) == support,
            "partial isometry projection")

    # H is PSD by orthogonal diagonalization. Both factors yield the same H.
    h = product(g, transpose(polar))
    require(product(product(ut, h), u) == diagonal(sigma, m), "positive factor")
    require(h == transpose(h) and product(h, h) == gram, "positive square root")
    for factor in (polar, support):
        require(product(h, factor) == g and product(g, transpose(factor)) == h,
                "polar decomposition")
        require(inner(g, factor) == sum(sigma), "dual attainment")

    right = product(transpose(g), g)
    check_calibration(case, sigma, g, right, pullback)
    check_maps(case["maps"], index, sigma, g, right, pullback)

    # Check the coefficients of a,b,c separately. This covers their whole span.
    term = g
    for degree in (3, 5):
        term = product(term, right)
        require(pullback(term) == diagonal([x**degree for x in sigma], n),
                "monomial pullback")

    # An independent feasible candidate [I 0] and the spectral rescaling.
    # Feasibility follows from row isometry and the verified spectrum.
    candidates = [diagonal([1]*m, n)]
    if sigma[0]:
        candidates.append(tuple(tuple(x/sigma[0] for x in row) for row in g))
    for delta in candidates:
        columns = transpose(pullback(delta))
        slack = 0
        for i, s in enumerate(sigma):
            col = columns[i]
            norm2 = sum(x*x for x in col)
            require(norm2 <= 1, "spectral feasibility")
            gap = sum((x-int(i == j))**2 for j, x in enumerate(col))
            slack += s * (gap + 1 - norm2)
        require(slack == 2*(sum(sigma)-inner(g, delta)) >= 0, "spectral dual slack")

    rank = sum(mask)
    return (rank == 0, rank > len(set(sigma) - {0}), 0 < rank < m,
            rank == m, m < n, m > 1 and all(all(row) for row in g))


def check(records):
    require(type(records) is list and len(records) == 48, "matrix count")
    coverage = [check_case(case, i) for i, case in enumerate(records)]
    require(all(map(any, zip(*coverage, strict=True))), "matrix family coverage")
