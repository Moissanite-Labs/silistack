"""Check frame certificates directly from coordinates or signed matrices."""

from fractions import Fraction as Q
from itertools import product
from math import isqrt, lcm, prod


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _rational(s):
    _need(type(s) is str, "expected a rational string")
    try:
        value = Q(s)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational") from exc
    _need(str(value) == s, "rational must be in lowest terms")
    return value


def _vector(values, length):
    _need(type(values) is list and len(values) == length, "vector length")
    return [_rational(s) for s in values]


def _matrix(rows, height, width):
    _need(type(rows) is list and len(rows) == height, "matrix height")
    return [_vector(row, width) for row in rows]


def _transpose(rows):
    return list(zip(*rows, strict=True))


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _gram(vectors):
    return [[_dot(x, y) for y in vectors] for x in vectors]


def _integral(matrix):
    scale = lcm(*(q.denominator for row in matrix for q in row))
    return [[q.numerator * (scale // q.denominator) for q in row]
            for row in matrix], scale


def _rank(vectors):
    pivots = {}
    for v in vectors:
        for j in sorted(pivots):
            if v[j]:
                v = [x - v[j] * y for x, y in zip(v, pivots[j], strict=True)]
        for j, entry in enumerate(v):
            if entry:
                pivots[j] = [x / entry for x in v]
                break
    return len(pivots)


def _welch(d, m):
    return Q(m - d, d * (m - 1))


def _square(q):
    return (isqrt(q.numerator) ** 2 == q.numerator
            and isqrt(q.denominator) ** 2 == q.denominator)


def _frame(row, d):
    raw = row["w"]
    _need(type(raw) is list and len(raw) >= d and type(raw[0]) is list,
          "dictionary shape")
    n, m = len(raw), len(raw[0])
    _need(m > d, "dictionary must be overcomplete")
    # Clear denominators before the cubic operations. Restore the units
    # explicitly when comparing to the rational certificate.
    w, a = _integral(_matrix(raw, n, m))
    atoms = _transpose(w)
    p, b = _integral(_matrix(row["projector"], n, n))
    # The projector certifies the Euclidean space in which d is measured.
    _need(all(p[i][j] == p[j][i] for i in range(n) for j in range(i)),
          "projector symmetry")
    _need(_gram(p) == [[b * x for x in v] for v in p]
          and sum(p[i][i] for i in range(n)) == b * d,
          "projector idempotence or rank")
    _need([[_dot(v, atom) for atom in atoms] for v in p] == [[b * x for x in v] for v in w],
          "dictionary outside space")

    gram = _gram(atoms)
    c = _rational(row["c"])
    _need(c > 0 and all(gram[i][i] == a**2 * c for i in range(m)), "atom norm")
    trace2 = Q(sum(_dot(g, g) for g in gram), a**4)
    off = [gram[i][j] ** 2 for i in range(m) for j in range(m) if i != j]
    energy = Q(sum(off), a**4)
    _need(trace2 == m * c**2 + energy, "diagonal split")
    alpha = m * c * a**2 / (d * b)
    s = _gram(w)
    defect = sum((s[i][j] - alpha * p[i][j]) ** 2
                 for i in range(n) for j in range(n)) / a**4
    slack = energy - m * (m - d) * c**2 / d
    _need(slack == trace2 - (m * c)**2 / d == defect >= 0, "frame defect")

    bound = _welch(d, m)
    scale = m * (m - 1) * c**2
    average = energy / scale
    largest = max(off)
    peak = Q(largest, a**4) / c**2
    spread = Q(sum(largest - x for x in off), a**4) / scale
    _need(peak >= average >= bound and peak - average == spread
          and peak - bound == spread + defect / scale, "Welch decomposition")
    tight = all(s[i][j] == alpha * p[i][j] for i in range(n) for j in range(n))
    equiangular = len(set(off)) == 1
    etf = tight and equiangular
    _need(tight == (average == bound) and equiangular == (spread == 0)
          and etf == (peak == bound) == all(x == bound * c**2 * a**4 for x in off),
          "attainment equivalence")
    for key, value in (("trace2", trace2), ("average2", average), ("peak2", peak),
                       ("welch2", bound), ("slack", slack), ("spread", spread)):
        _need(_rational(row[key]) == value, key)
    for key, value in (("tight", tight), ("equiangular", equiangular), ("etf", etf)):
        _need(row[key] is value, key)


def _conference(row, d):
    m = 2 * d
    c = row["conference"]
    _need(type(c) is list and len(c) == m
          and all(type(v) is list and len(v) == m for v in c), "conference order")
    _need(all(type(c[i][j]) is int and abs(c[i][j]) == int(i != j)
              and c[i][j] == c[j][i] for i in range(m) for j in range(m)),
          "signed symmetric conference entries")
    # G = I + C/sqrt(m-1). In G^2 - 2G the radical terms cancel.
    # G/2 is a symmetric projector of trace m/2, hence G is a PSD Gram of rank d.
    _need(all(_dot(c[i], c[j]) == (m - 1) * int(i == j)
              for i in range(m) for j in range(m)), "conference square")
    bound = _welch(d, m)
    _need(_rational(row["welch2"]) == bound == Q(1, m - 1), "conference Welch")
    _need(m + m * (m - 1) * bound == Q(m * m, d), "conference trace")


def _gerzon(row, d):
    dim = d * (d + 1) // 2
    m = dim + 1
    atoms = _transpose(_matrix(row["w"], d, m))
    _need(all(_dot(a, a) == 1 for a in atoms), "unit lines")
    # Upper triangles retain every independent coordinate of the projectors.
    projectors = [tuple(a[i] * a[j] for i in range(d) for j in range(i, d))
                  for a in atoms]
    _need(len(set(projectors)) == m and _rank(projectors) == dim,
          "distinct lines spanning symmetric matrices")
    weights = _vector(row["dependency"], m)
    _need(any(weights) and sum(weights) == 0
          and all(_dot(weights, v) == 0 for v in _transpose(projectors)),
          "projector dependency")
    # Equiangular projectors would have Gram (1-q)I + qJ. A nonzero
    # dependency would have strictly positive squared norm under this Gram.
    q = _welch(d, m)
    _need(0 < q < 1 and (1 - q) * _dot(weights, weights) + q * sum(weights)**2 > 0,
          "projector obstruction")


def _two_square_obstruction(scale):
    # Clearing denominators gives a primitive x²+y² = scale*z².
    # Modulo nine every solution would have x,y,z all divisible by three.
    _need(all((x*x + y*y - scale*z*z) % 9
              for x, y, z in product(range(9), repeat=3)
              if x % 3 or y % 3 or z % 3), "primitive modular solution")


def _simplex_six():
    # A rational five-row simplex, after scaling and signing, would extend
    # by a row of ones to six orthogonal rows of squared norm 6. The four
    # rows below allow cancellation of four factors by rational reflections.
    a = [[2, 1, 1, 0], [-1, 2, 0, -1], [-1, 0, 2, 1], [0, 1, -1, 2]]
    _need(_gram(a) == [[6 * int(i == j) for j in range(4)] for i in range(4)],
          "four-dimensional cancellation")
    _two_square_obstruction(6)


def _grid_form():
    # An orthogonal rational basis of the +3 eigenspace of the order-ten
    # conference matrix, in infinity then row-major grid order.
    cells = list(product(range(3), repeat=2))
    basis = [[3] + [1] * 9]
    for a in ((1, -1, 0), (1, 1, -2)):
        for axis in range(2):
            basis.append([0] + [a[cell[axis]] for cell in cells])
    norms = [18, 6, 6, 18, 18]
    _need(_gram(basis) == [[t * int(i == j) for j in range(5)]
                           for i, t in enumerate(norms)], "grid basis")
    for i, j in product(range(10), repeat=2):
        value = sum(Q(6 * v[i] * v[j], t) for v, t in zip(basis, norms, strict=True))
        if i == j:
            expected = 3
        elif not i or not j:
            expected = 1
        else:
            a, b = cells[i - 1], cells[j - 1]
            expected = 1 if a[0] == b[0] or a[1] == b[1] else -1
        _need(value == expected, "grid spectral projection")
    # A common squared norm must have square class 18 by determinants.
    # Cancel three copies of <18>. The pair <6,6> cannot represent 18.
    _need(_square(Q(prod(norms), 18**5)), "grid determinant")
    _two_square_obstruction(3)


def _obstruction(row, d):
    m = row["m"]
    _need(type(m) is int and m > d, "obstruction size")
    q = _welch(d, m)
    _need(_rational(row["welch2"]) == q, "obstruction Welch")
    reason = row["reason"]
    if reason == "nonsquare":
        _need(not _square(q), "rational coherence possible")
    elif reason == "simplex-determinant":
        # Up to a positive factor t, a signed simplex has Gram mI-J.
        # Any d columns have squared volume t^d m^(d-1).
        _need(m == d + 1 and d % 2 == 0 and not _square(Q(m)), "simplex determinant")
    elif reason == "simplex-six":
        _need((d, m) == (5, 6), "order-six simplex")
        _simplex_six()
    elif reason == "grid-form":
        _need((d, m) == (5, 10), "grid dimensions")
        _grid_form()
    else:
        raise ValueError("unknown obstruction")


_SCHEMAS = {
    "frame": (_frame, "w projector c trace2 average2 peak2 welch2 slack spread "
                      "tight equiangular etf"),
    "conference": (_conference, "conference welch2"),
    "gerzon": (_gerzon, "w dependency"),
    "obstruction": (_obstruction, "m welch2 reason"),
}


def verify(row):
    """Raise ValueError unless every field of one frame certificate checks."""
    _need(type(row) is dict and type(row.get("kind")) is str
          and row["kind"] in _SCHEMAS, "frame certificate kind")
    check, fields = _SCHEMAS[row["kind"]]
    _need(set(row) == {"kind", "name", "d", *fields.split()}, "frame fields")
    _need(type(row["name"]) is str and bool(row["name"].strip()), "frame name")
    d = row["d"]
    _need(type(d) is int and d >= 2, "frame dimension")
    check(row, d)
