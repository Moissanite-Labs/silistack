"""Exact additive quantisation and deterministic certificate construction."""

from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from struct import Struct


def bpw(m, b, d, groups, precision):
    """All groups share m dense tables, with precision bits per component."""
    if any(type(v) is not int or v <= 0 for v in (m, b, d, groups, precision)):
        raise ValueError("expected positive integer dimensions and bit counts")
    return Q(m * b, d) + Q(m * (1 << b) * d * precision, groups * d)


def _vector(values):
    values = tuple(values)
    if not values or any(type(v) not in (int, Q) for v in values):
        raise ValueError("vectors must contain exact rationals")
    return values


def reconstruct(books, indices):
    """Decode a tuple of indices. Reject negative indices and ragged groups."""
    if not books or len(books) != len(indices):
        raise ValueError("one index per codebook required")
    rows = []
    for book, index in zip(books, indices):
        if type(index) is not int or not 0 <= index < len(book):
            raise ValueError("codeword outside the book")
        rows.append(_vector(book[index]))
    return tuple(map(sum, zip(*rows, strict=True)))


def dot(x, y):
    return sum(a * b for a, b in zip(_vector(x), _vector(y), strict=True))


def distance(x, y):
    return sum((a - b) ** 2 for a, b in zip(_vector(x), _vector(y), strict=True))


def lookup_tables(x, books):
    x = _vector(x)
    return tuple(tuple(dot(x, row) for row in book) for book in books)


def beam_search(w, books, width):
    """Rank each partial sum by residual energy, breaking ties lexicographically."""
    w = _vector(w)
    if not books or any(not book for book in books) or type(width) is not int or width < 1:
        raise ValueError("non-empty books and positive integer width required")
    beam = [(dot(w, w), ())]
    for step, book in enumerate(books, 1):
        candidates = (prefix + (i,) for _, prefix in beam for i in range(len(book)))
        beam = sorted((distance(w, reconstruct(books[:step], path)), path)
                      for path in candidates)[:width]
    return beam[0]


def _storage():
    # The first layout saves eight index bits per group over the last.
    d, precision = 8, 16
    layouts = ((1, 16), (2, 8), (3, 8))
    extra = ((1 << 16) - 3 * (1 << 8)) * d * precision
    crossing = Q(extra, 3 * 8 - 16)
    if crossing.denominator != 1:
        raise ValueError("the chosen crossover must be integral")
    n = int(crossing)
    sizes = [4096, n - 1, n, n + 1, 2 * n]
    return {
        "storage": {
            "dimension": d, "component_bits": precision, "groups": sizes,
            "layouts": [
                {"books": m, "index_bits": b, "index_bpw": str(Q(m * b, d)),
                 "table_bits": m * (1 << b) * d * precision,
                 "total_bpw": [str(bpw(m, b, d, g, precision)) for g in sizes]}
                for m, b in layouts
            ],
        },
        "crossover": {"extra_table_bits": extra, "saved_bits_per_group": 8,
                      "equal_at_groups": n, "equal_bpw": str(bpw(1, 16, d, n, precision))},
    }


def _row(m, k):
    # Signed bit planes followed by an invertible lower triangular map.
    plane = [(1 << m) * (1 if k & (1 << j) else -1) for j in range(8)]
    return tuple(3 * v + (plane[j - 1] if j else 0) for j, v in enumerate(plane))


def _exhaustive():
    """Denominators 16 for codebooks and 13 for the activation."""
    books = [[_row(m, k) for k in range(256)] for m in range(2)]
    x = (11, -13, 5, 7, 0, -2, 17, -3)
    tables = lookup_tables(x, books)
    groups = 256 ** 2
    words, outputs = sha256(), sha256()
    vector, scalar = Struct(">8b"), Struct(">i")
    distinct = set()
    for a, b in product(range(256), repeat=2):
        row = reconstruct(books, (a, b))
        value = sum((tables[0][a], tables[1][b]))
        if value != dot(x, row):
            raise ValueError("lookup differs from direct multiplication")
        packed = vector.pack(*row)
        distinct.add(packed)
        words.update(packed)
        outputs.update(scalar.pack(value))
    if len(distinct) != groups:
        raise ValueError("the additive book has a collision")
    return {
        "additive": {"dimension": 8, "component_denominator": 16, "groups": groups,
                     "vector_sha256": words.hexdigest()},
        "factorisation": {"activation": [str(Q(v, 13)) for v in x],
                          "output_denominator": 16 * 13, "output_sha256": outputs.hexdigest(),
                          "dense_macs": groups * 8, "setup_macs": 2 * 256 * 8,
                          "lookup_additions": groups * 2},
    }


def _greedy():
    w = (1, Q(1, 2))
    books = (((Q(3, 4), Q(1, 2)), (0, 0), (-2, -5), (5, 5)),
             ((0, 0), w, (-2, 0), (2, 2)))
    results = []
    for width in (1, 2, 4):
        error, path = beam_search(w, books, width)
        results.append({"width": width, "pair": list(path), "error": str(error)})
    return {"target": list(map(str, w)),
            "books": [[list(map(str, row)) for row in book] for book in books],
            "search": results}


def _collapse():
    points = list(product((-3, -1, 1, 3), repeat=2))
    initial = [(16 * i, 0) for i in range(16)]
    centres = initial
    rounds = []
    for _ in range(2):
        clusters = [[] for _ in centres]
        for p in points:
            winner = min(range(len(centres)), key=lambda i: distance(p, centres[i]))
            clusters[winner].append(p)
        error = sum(distance(p, c) for c, part in zip(centres, clusters) for p in part)
        # An empty cluster falls back to the mean of the entire sample.
        centres = [tuple(Q(sum(axis), len(part)) for axis in zip(*part))
                   for part in (cluster or points for cluster in clusters)]
        rounds.append({"occupancies": list(map(len, clusters)), "sse": str(error),
                       "distinct_after_update": len(set(centres))})
    return {"initial": [list(c) for c in initial], "rounds": rounds,
            "fixed_point": list(map(str, centres[0])), "lost_bits_per_index": 4}


def generate():
    return {**_storage(), **_exhaustive(), "greedy": _greedy(), "collapse": _collapse()}
