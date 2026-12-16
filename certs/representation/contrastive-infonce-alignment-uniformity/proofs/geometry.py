"""Exact spherical frames, their extremal energies and paired-view witnesses."""

from copy import deepcopy
from fractions import Fraction as Q
from math import lcm


# The dimensions and ranks are hypotheses checked independently of construction.
# Entries give the kind, point count, dimension, span rank and coordinate scale.
CASES = {
    "centroid-identity": ("theorem", 4, 3, 3, 5),
    "centred-square": ("counterexample", 4, 3, 2, 5),
    "simplex-uniformity": ("theorem", 10, 9, 9, 18),
    "welch-tightness": ("theorem", 8, 4, 4, 5),
    "rank-collapse": ("theorem", 8, 4, 2, 25),
    "alignment-without-uniformity": ("counterexample", 4, 4, 1, 5),
    "uniformity-without-alignment": ("counterexample", 4, 4, 3, 3),
}


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _integer(x):
    _require(x.denominator == 1, "uncleared denominator")
    return x.numerator


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _simplex():
    # B B^T = 10 I. Reflect its first column onto the all-ones vector.
    block = ((3, 1), (1, -3))
    matrix = [[block[i % 2][j % 2] if i // 2 == j // 2 else 0
               for j in range(10)] for i in range(10)]
    v = [row[0] - 1 for row in matrix]
    # 6H = 6I - vv^T since v.v = 12. Drop the reflected column and divide by 18.
    columns = list(zip(*matrix, strict=True))[1:]
    return [[6 * col[i] - v[i] * _dot(v, col) for col in columns]
            for i in range(10)]


def _tetrahedron():
    # Three orthogonal rows of squared norm three, with Hadamard signs.
    axes = [[1, 1, 1, 0], [1, -1, 0, 1], [1, 0, -1, -1]]
    signs = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    return [[_dot(s, col) for col in zip(*axes, strict=True)] for s in signs]


def _antipodes(rows):
    return rows + [[-x for x in row] for row in rows]


def _projector(rows):
    """Produce an integer numerator and common denominator by Gram–Schmidt."""
    basis = []
    for row in rows:
        v = list(map(Q, row))
        for u in basis:
            weight = _dot(v, u) / _dot(u, u)
            v = [x - weight * y for x, y in zip(v, u, strict=True)]
        if any(v):
            basis.append(v)
    indices = range(len(rows[0]))
    terms = [(v, _dot(v, v)) for v in basis]
    p = [[sum(v[i] * v[j] / norm for v, norm in terms)
          for j in indices] for i in indices]
    scale = lcm(*(x.denominator for row in p for x in row))
    return len(basis), scale, [[_integer(x * scale) for x in row] for row in p]


def _record(name, scale, rows, pairing=None):
    k, d = len(rows), len(rows[0])
    rank, divisor, projection = _projector(rows)
    gram = [[_dot(x, y) for y in rows] for x in rows]
    potential = Q(sum(g * g for row in gram for g in row), scale**4)
    pairs = [Q(g, scale**2) for i, row in enumerate(gram)
             for j, g in enumerate(row) if i != j]
    q = Q(-1, k - 1)
    b = lcm(k - 1, *(t.denominator for t in pairs))
    energy = sum(Q(2) ** _integer(b * (t - 1)) for t in pairs)
    target = Q(2) ** _integer(b * (q - 1))
    centre = sum(pairs) + k
    result = {
        "name": name, "kind": CASES[name][0],
        "scale": scale, "points": rows, "scaled_gram": gram,
        "rank": rank, "projector_scale": divisor, "scaled_projector": projection,
        "frame_potential": str(potential),
        "ambient_gap": str(potential - Q(k * k, d)),
        "span_gap": str(potential - Q(k * k, rank)),
        "sum_norm_squared": str(centre), "off_diagonal_sum": str(sum(pairs)),
        "largest_pair": str(max(pairs)), "simplex_value": str(q),
        "exponent_scale": b, "gaussian_sum": str(energy),
        "simplex_sum": str(len(pairs) * target),
        "support_remainder": str(energy / target - len(pairs) - Q(3 * b, 4) * centre),
    }
    if pairing is not None:
        result["pairing"] = pairing
        result["alignment"] = str(sum(Q(2) - Q(2 * gram[i][j], scale**2)
                                      for i, j in enumerate(pairing)) / k)
    return result


def generate():
    square = _antipodes([[3, 4, 0], [-4, 3, 0]])
    frame = _antipodes([[3, 4, 0, 0], [-4, 3, 0, 0], [0, 0, 3, 4], [0, 0, -4, 3]])
    plane = _antipodes([[5, 0], [0, 5], [3, 4], [-4, 3]])
    tilted = [[3 * x, 3 * y, 4 * x, 4 * y] for x, y in plane]
    return [
        _record("centroid-identity", 5, [[5, 0, 0], [0, 5, 0], [0, 0, 5], [3, 4, 0]]),
        _record("centred-square", 5, square),
        _record("simplex-uniformity", 18, _simplex()),
        _record("welch-tightness", 5, frame),
        _record("rank-collapse", 25, tilted),
        _record("alignment-without-uniformity", 5, [[3, 4, 0, 0] for _ in range(4)],
                [1, 0, 3, 2]),
        _record("uniformity-without-alignment", 3, _tetrahedron(), [1, 0, 3, 2]),
    ]


def _matrix(rows, height, width):
    return (type(rows) is list and len(rows) == height
            and all(type(row) is list and len(row) == width
                    and all(type(x) is int for x in row) for row in rows))


def _rank(rows):
    """Count pivots by fraction-free elimination, independently of the projector."""
    pivots = 0
    while rows and rows[0]:
        pivot = next((row for row in rows if row[0]), None)
        if pivot is None:
            rows = [row[1:] for row in rows]
        else:
            pivots += 1
            rows = [[pivot[0] * x - row[0] * y
                     for x, y in zip(row[1:], pivot[1:], strict=True)] for row in rows]
    return pivots


def _verify_welch(record, k, d, rank):
    rows, s = record["points"], record["scale"]
    p, h = record["scaled_projector"], record["projector_scale"]
    _require(_rank(rows) == rank == record["rank"], "span dimension")
    _require(_matrix(p, d, d) and h > 0, "projector scale and dimensions")
    axes = range(d)
    _require(sum(p[i][i] for i in axes) == h * rank, "projector trace")
    _require(all(_dot(row, p[i]) == h * row[i] for row in rows for i in axes),
             "projection must fix every point")
    # Symmetry, idempotence and trace certify orthogonal projection onto the span.
    ambient = span = potential = Q(0)
    for i in axes:
        for j in axes:
            _require(p[i][j] == p[j][i] and _dot(p[i], p[j]) == h * p[i][j],
                     "orthogonal projector")
            entry = Q(sum(row[i] * row[j] for row in rows), s * s)
            potential += entry**2
            ambient += (entry - Q(k * int(i == j), d))**2
            span += (entry - Q(k * p[i][j], rank * h))**2
    gram_squares = sum(g * g for row in record["scaled_gram"] for g in row)
    _require(potential == Q(gram_squares, s**4), "frame potential trace identity")
    _require(ambient == potential - Q(k * k, d) and span == potential - Q(k * k, rank),
             "Welch sums of squares")
    _require(ambient >= span >= 0 and (ambient > span) == (rank < d), "collapse gap")
    _require(record["frame_potential"] == str(potential)
             and record["ambient_gap"] == str(ambient)
             and record["span_gap"] == str(span), "frame potential and gaps")
    return ambient, span


def _verify_energy(record, k):
    s, gram = record["scale"], record["scaled_gram"]
    centre = Q(sum(sum(col)**2 for col in zip(*record["points"], strict=True)), s * s)
    pairs = [Q(gram[i][j], s * s) for i in range(k) for j in range(i)]
    q, largest = Q(-1, k - 1), max(pairs)
    count = k * (k - 1)
    _require(2 * sum(pairs) == centre - k and record["sum_norm_squared"] == str(centre)
             and record["off_diagonal_sum"] == str(centre - k), "centroid identity")
    _require(largest >= q + centre / count >= q
             and (largest == q) == all(t == q for t in pairs)
             and record["largest_pair"] == str(largest)
             and record["simplex_value"] == str(q), "simplex bound")

    # At integer n the line 1 + 3n/4 lies strictly below 2^n except at zero.
    # n <= -2 gives a negative line, n = -1 is direct, n >= 1 uses 2^n >= 1+n.
    b = lcm(k - 1, *(t.denominator for t in pairs))
    _require(record["exponent_scale"] == b, "exponent lattice")
    remainder = Q(0)
    for t in pairs:
        n = b * (t - q)
        _require(n.denominator == 1, "integral exponent")
        gap = Q(2) ** n.numerator - 1 - Q(3, 4) * n
        _require(gap >= 0 and (gap == 0) == (t == q), "strict supporting line")
        remainder += 2 * gap
    unit = Q(1, 1 << (b * k // (k - 1)))
    energy = unit * (count + Q(3 * b, 4) * centre + remainder)
    _require(energy >= count * unit and (energy == count * unit) == (largest == q),
             "strict Gaussian optimum")
    _require(record["gaussian_sum"] == str(energy)
             and record["simplex_sum"] == str(count * unit)
             and record["support_remainder"] == str(remainder), "Gaussian sum identity")
    return centre, largest, q


def _verify_record(record, name):
    kind, k, d, rank, scale = CASES[name]
    paired = name in {"alignment-without-uniformity", "uniformity-without-alignment"}
    fields = {"kind", "name", "scale", "points", "scaled_gram", "rank",
              "projector_scale", "scaled_projector", "frame_potential", "ambient_gap",
              "span_gap", "sum_norm_squared", "off_diagonal_sum", "largest_pair",
              "simplex_value", "exponent_scale", "gaussian_sum", "simplex_sum",
              "support_remainder"}
    if paired:
        fields.update({"pairing", "alignment"})
    _require(type(record) is dict and set(record) == fields
             and record["name"] == name and record["kind"] == kind, "geometry record")
    for key in ("scale", "rank", "projector_scale", "exponent_scale"):
        _require(type(record[key]) is int and record[key] > 0, key)
    rows, gram, s = record["points"], record["scaled_gram"], record["scale"]
    _require(s == scale, "coordinate scale")
    _require(_matrix(rows, k, d) and _matrix(gram, k, k), "point and Gram dimensions")
    for i, x in enumerate(rows):
        _require(gram[i][i] == s * s, "unit sphere")
        for j, y in enumerate(rows):
            distance = sum((a - b)**2 for a, b in zip(x, y, strict=True))
            _require(_dot(x, y) == gram[i][j] == s * s - Q(distance, 2),
                     "polarisation identity")

    ambient, span = _verify_welch(record, k, d, rank)
    centre, largest, q = _verify_energy(record, k)
    if name == "centroid-identity":
        _require(centre > 0 and ambient > 0, "strict centroid and Welch gaps")
    elif name == "centred-square":
        _require(centre == 0 and largest == 0 > q, "centred non-simplex")
    elif name == "simplex-uniformity":
        _require(k == d + 1 and largest == q and ambient == 0, "simplex tight frame")
    elif name == "welch-tightness":
        _require(ambient == 0, "ambient tight frame")
    elif name == "rank-collapse":
        _require(ambient > span == 0, "tight frame in a proper subspace")
    elif paired:
        pairing = record["pairing"]
        _require(type(pairing) is list and all(type(j) is int for j in pairing)
                 and sorted(pairing) == list(range(k)), "second view permutation")
        distance = sum((x - y)**2 for i, j in enumerate(pairing)
                       for x, y in zip(rows[i], rows[j], strict=True))
        loss = Q(distance, k * s * s)
        _require(record["alignment"] == str(loss), "mean squared alignment")
        if name == "alignment-without-uniformity":
            _require(loss == 0 and centre == k * k and largest == 1, "constant map")
        else:
            _require(loss == 2 - 2 * q and largest == q, "misaligned optimal views")


def verify(records):
    _require(type(records) is list and len(records) == len(CASES), "geometry coverage")
    for name, record in zip(CASES, records, strict=True):
        _verify_record(record, name)


def mutations(records):
    """Include coherent changes of all derived quantities as well as local faults."""
    for index, field, wrong in [
        (0, "off_diagonal_sum", "-4"),
        (1, "largest_pair", "-1/3"),
        (2, "simplex_value", "-1/10"),
        (2, "gaussian_sum", "0"),
        (3, "frame_potential", "8"),
        (4, "rank", 4),
        (4, "ambient_gap", "0"),
        (4, "span_gap", "16"),
        (5, "alignment", "4"),
        (6, "alignment", "0"),
    ]:
        changed = deepcopy(records)
        changed[index][field] = wrong
        yield f"{changed[index]['name']} {field}", changed

    for index, field in [(0, "points"), (2, "scaled_gram"), (4, "scaled_projector")]:
        changed = deepcopy(records)
        changed[index][field][0][1] += 1
        yield f"corrupt {field}", changed

    for index, fault in [(1, "break centring"), (2, "reflect one vertex"),
                         (3, "break tightness"), (6, "restore alignment")]:
        changed = deepcopy(records)
        original = changed[index]
        rows = original["points"]
        pairing = None
        if index == 6:
            pairing = list(range(len(rows)))
        elif index == 3:
            rows[0] = rows[1][:]
        else:
            rows[0] = [-x for x in rows[0]]
        changed[index] = _record(original["name"], original["scale"], rows, pairing)
        yield fault, changed
