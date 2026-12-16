"""Finite SimHash laws and support versus term-frequency separation.

For the regular polygon the separation measure is the ordinary angle
divided by pi. In three dimensions it is the mass of separating planes
in a specified finite orbit. It need not equal the Euclidean angle ratio.
"""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, permutations, product


HALF_SIZES = (*range(2, 17), 32, 64)
LENGTHS = (1, 64, 256)
ORBITS = {1: "octahedron", 2: "cuboctahedron", 3: "cube"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pack(bits):
    return sum(1 << j for j, bit in enumerate(bits) if bit)


def _measure(signatures, total):
    counts = Counter((u ^ v).bit_count() for u in signatures for v in signatures)
    return {
        "signatures": [hex(x) for x in signatures],
        "profile": [
            {
                "separated": d,
                "ordered_pairs": counts[d],
                "collision": str(Fraction(total - d, total)),
                "mean_hamming": [str(k * Fraction(d, total)) for k in LENGTHS],
            }
            for d in sorted(counts)
        ],
    }


def _polygon(m):
    # Input i has angle i*pi/m. Normal j has angle pi/2 + (j+1/2)*pi/m.
    # Their dot product is sin((2*(i-j)-1)*pi/(2*m)). The odd
    # numerator prevents ties, including at the antipodal vertices.
    vertices = range(2 * m)
    signatures = [
        _pack((2 * (i - j) - 1) % (4 * m) < 2 * m for j in vertices)
        for i in vertices
    ]
    return _measure(signatures, 2 * m)


def _positive(x, normal):
    dot = sum(a * b for a, b in zip(x, normal))
    _require(dot != 0, "probe lies on a decision boundary")
    return dot > 0


def _spatial(vectors, support):
    probes = [
        list(p) for p in product((-1, 0, 1), repeat=3)
        if sum(abs(x) for x in p) == support
    ]
    signatures = [_pack(_positive(v, p) for p in probes) for v in vectors]
    return {"normals": probes, **_measure(signatures, len(probes))}


def _metrics(u, v):
    intersection = sum(a > 0 and b > 0 for a, b in zip(u, v))
    union = sum(a + b > 0 for a, b in zip(u, v))
    dot = sum(a * b for a, b in zip(u, v))
    norms = sum(a * a for a in u) * sum(b * b for b in v)
    return {
        "u": u,
        "v": v,
        "jaccard": str(Fraction(intersection, union)),
        "cosine_squared": str(Fraction(dot * dot, norms)),
    }


def generate():
    """Enumerate probes and record every signature with its pair histogram."""
    vectors = sorted(
        [a * b for a, b in zip(magnitudes, signs)]
        for magnitudes in permutations((1, 2, 4))
        for signs in product((-1, 1), repeat=3)
    )
    return {
        "lengths": list(LENGTHS),
        "polygons": {str(2 * m): _polygon(m) for m in HALF_SIZES},
        "vectors": vectors,
        "orbits": {name: _spatial(vectors, q) for q, name in ORBITS.items()},
        "equal_support": _metrics([1000, 1], [1, 1000]),
        "rare_tails": _metrics(
            [1000] + [1] * 10 + [0] * 10, [1000] + [0] * 10 + [1] * 10
        ),
    }


def _same(actual, expected, where):
    """Compare every key, index and scalar, distinguishing integers from booleans."""
    _require(type(actual) is type(expected), f"wrong type at {where}")
    if isinstance(expected, dict):
        _require(actual.keys() == expected.keys(), f"wrong fields at {where}")
        for key, value in expected.items():
            _same(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, list):
        _require(len(actual) == len(expected), f"wrong length at {where}")
        for i, value in enumerate(expected):
            _same(actual[i], value, f"{where}[{i}]")
    else:
        _require(actual == expected, f"incorrect value at {where}")


def _means(separated, total):
    # Extend every length-i word by every probe. Old mismatches replicate
    # 'total' times and each prefix gains one mismatch for each separating probe.
    words, mismatches = 1, 0
    means = []
    for k in range(1, max(LENGTHS) + 1):
        mismatches = total * mismatches + separated * words
        words *= total
        if k in LENGTHS:
            mean = Fraction(mismatches, words)
            _require(mean == k * Fraction(separated, total), "Hamming expectation")
            means.append(str(mean))
    return means


def _check_pairs(masks, total, distance):
    """Compare the geometric prediction with each pair's actual bit distance."""
    counts = Counter()
    for i, x in enumerate(masks):
        _require(x.bit_count() * 2 == total, "antipodal balance")
        for j, y in enumerate(masks):
            d = distance(i, j)
            _require((x ^ y).bit_count() == d, "angular separation")
            counts[d] += 1
    return {
        "signatures": [hex(x) for x in masks],
        "profile": [
            {
                "separated": d,
                "ordered_pairs": count,
                "collision": str(1 - Fraction(d, total)),
                "mean_hamming": _means(d, total),
            }
            for d, count in sorted(counts.items())
        ],
    }


def _check_polygon(m):
    # The positive half-circle comprises m consecutive normals ending at
    # i-1. A shift by d vertices along the shorter arc loses d and gains d.
    masks = [
        sum(1 << (j % (2 * m)) for j in range(i - m, i))
        for i in range(2 * m)
    ]

    def distance(i, j):
        return 2 * min(abs(i - j), 2 * m - abs(i - j))

    return _check_pairs(masks, 2 * m, distance)


def _check_orbit(vectors, q):
    # With magnitudes 1, 2 and 4, the largest active coordinate dominates
    # the sum of all others. On a fixed support there are 2**q sign choices.
    # Different dominant coordinates disagree on half of them. A common
    # dominant coordinate gives agreement for all choices or for none.
    supports = list(combinations(range(3), q))
    normals = []
    for axes in supports:
        for signs in product((-1, 1), repeat=q):
            p = [0, 0, 0]
            for i, sign in zip(axes, signs):
                p[i] = sign
            normals.append(p)
    normals.sort()
    dominant = [
        {axes: max(axes, key=lambda i: abs(v[i])) for axes in supports}
        for v in vectors
    ]
    masks = []
    for v, indices in zip(vectors, dominant):
        mask = 0
        for j, p in enumerate(normals):
            axis = indices[tuple(i for i in range(3) if p[i])]
            if v[axis] * p[axis] > 0:
                mask |= 1 << j
        masks.append(mask)

    def distance(i, j):
        separated = 0
        for axes in supports:
            a, b = dominant[i][axes], dominant[j][axes]
            if a != b:
                separated += 1 << (q - 1)
            elif vectors[i][a] * vectors[j][b] < 0:
                separated += 1 << q
        return separated

    _require(len(normals) == (6, 12, 8)[q - 1], "orbit size")
    return {"normals": normals, **_check_pairs(masks, len(normals), distance)}


def _check_metrics(u, v, same_support):
    left = {i for i, x in enumerate(u) if x}
    right = {i for i, x in enumerate(v) if x}
    jaccard = Fraction(len(left & right), len(left | right))
    # Polarisation recovers the dot product without using the generator.
    uu = sum(x**2 for x in u)
    vv = sum(x**2 for x in v)
    twice_dot = uu + vv - sum((x - y)**2 for x, y in zip(u, v))
    _require(twice_dot >= 0 and uu * vv > 0, "cosine domain")
    square = Fraction(twice_dot**2, 4 * uu * vv)
    if same_support:
        _require(jaccard == 1 and square < Fraction(1, 100)**2, "equal support")
    else:
        _require(jaccard < Fraction(1, 10) and square > Fraction(99, 100)**2, "rare tails")
    return {"u": u, "v": v, "jaccard": str(jaccard), "cosine_squared": str(square)}


def verify(data):
    """Reconstruct the probes by symmetry and check the full certificate."""
    vectors = [
        list(v) for v in product((-4, -2, -1, 1, 2, 4), repeat=3)
        if set(map(abs, v)) == {1, 2, 4}
    ]
    _require(len(vectors) == 48, "signed permutations")
    tail = [int(i <= 10) for i in range(1, 21)]
    sizes = (*range(4, 33, 2), 64, 128)
    expected = {
        "lengths": [1, 64, 256],
        "polygons": {str(n): _check_polygon(n // 2) for n in sizes},
        "vectors": vectors,
        "orbits": {
            "octahedron": _check_orbit(vectors, 1),
            "cuboctahedron": _check_orbit(vectors, 2),
            "cube": _check_orbit(vectors, 3),
        },
        "equal_support": _check_metrics([1000, 1], [1, 1000], True),
        "rare_tails": _check_metrics([1000, *tail], [1000, *reversed(tail)], False),
    }
    _same(data, expected, "geometry")


def mutations(data):
    """Inject individual faults while preserving the rest of the evidence."""
    changes = [
        ("flipped polygon sign", ("polygons", "8", "signatures", 0), "0xf1"),
        ("missing antipode", ("polygons", "128", "profile", -1, "ordered_pairs"), 127),
        ("wrong angular law", ("polygons", "6", "profile", 1, "collision"), "1/3"),
        ("zero normal", ("orbits", "cube", "normals", 0), [0, 0, 0]),
        ("wrong plane count", ("orbits", "octahedron", "profile", 1, "separated"), 1),
        ("wrong Hamming mean", ("orbits", "cuboctahedron", "profile", 1, "mean_hamming", 2), "0"),
        ("support as cosine", ("equal_support", "cosine_squared"), "1"),
        ("ignored tail tokens", ("rare_tails", "jaccard"), "1"),
    ]
    for label, path, replacement in changes:
        altered = deepcopy(data)
        node = altered
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = replacement
        yield label, altered
