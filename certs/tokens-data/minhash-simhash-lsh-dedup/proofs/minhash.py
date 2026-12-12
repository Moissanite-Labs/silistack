"""Permutation MinHash on all non-empty subsets of universes of size 1 to 7.

A subset is a bit mask with one bit per token. In a collision matrix both
indices start at mask 1. Each entry counts permutations, including ties
between signatures on the diagonal.
"""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from functools import cache
from itertools import permutations
from json import dumps
from math import comb, factorial


WIDTHS = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256)


def _hits(n):
    # Bit t in columns[A][i] says the t-th permutation gives minimum rank i
    # on A. Intersecting columns compares every permutation simultaneously.
    members = [[i for i in range(n) if mask & (1 << i)]
               for mask in range(1, 1 << n)]
    columns = [[0] * n for _ in members]
    for t, ranks in enumerate(permutations(range(n))):
        marker = 1 << t
        for tokens, bits in zip(members, columns):
            minimum = min(ranks[i] for i in tokens)
            bits[minimum] |= marker
    return [[sum((i & j).bit_count() for i, j in zip(a, b)) for b in columns]
            for a in columns]


def _moments(p, pairs):
    # For the sum S of k independent match indicators the second moment
    # has k diagonal terms and k(k-1) ordered cross terms.
    def variance(k):
        second = k * p + k * (k - 1) * p**2
        return str((second - (k * p)**2) / (k * k))

    return {
        "pairs": pairs,
        "diagonal": str(p),
        "cross": str(p**2),
        "variance_times_k": str(p - p**2),
        "variance": {str(k): variance(k) for k in WIDTHS},
    }


def _affine_case(n, left, right):
    hits = []
    for a in range(1, 5):
        count = 0
        for c in range(5):
            ranks = [(a * x + c) % 5 for x in range(n)]
            count += min(ranks[i] for i in left) == min(ranks[i] for i in right)
        hits.append(count)
    return {
        "n": n, "left": left, "right": right,
        "hits_by_slope": hits,
        "collision": str(Fraction(sum(hits), 20)),
        "jaccard": str(Fraction(len(set(left) & set(right)), len(set(left) | set(right)))),
    }


def generate():
    tables = {}
    classes = Counter()
    for n in range(1, 8):
        table = _hits(n)
        size = factorial(n)
        tables[str(n)] = {"permutations": size, "hits": table}
        classes.update(Fraction(h, size) for row in table for h in row)
    return {
        "universes": tables,
        "moments": {str(p): _moments(p, count) for p, count in sorted(classes.items())},
        "affine_mod_5": [_affine_case(5, [0, 1], [0, 2]), _affine_case(6, [0], [5])],
    }


@cache
def _first_counts(n):
    # Independently sweep token orders. When i is visited, it comes first
    # exactly on subsets formed from i and any subset of the unseen tokens.
    counts = [[0] * n for _ in range(1 << n)]
    for order in permutations(range(n)):
        unseen = (1 << n) - 1
        for i in order:
            bit = 1 << i
            unseen ^= bit
            rest = unseen
            while True:
                counts[bit | rest][i] += 1
                if not rest:
                    break
                rest = (rest - 1) & unseen
    for mask in range(1, 1 << n):
        for i, count in enumerate(counts[mask]):
            expected = factorial(n) if mask & (1 << i) else 0
            if count * mask.bit_count() != expected:
                raise ValueError("first token is not uniform on its subset")
    return tuple(tuple(row) for row in counts)


def _binomial_variance(p, k):
    # Sum the squared error of every possible number of hits, with integer
    # binomial multiplicities. All k inputs have d equiprobable outcomes.
    a, d = p.numerator, p.denominator
    error = sum(comb(k, i) * a**i * (d - a)**(k - i) * (d * i - k * a)**2
                for i in range(k + 1))
    return Fraction(error, k**2 * d**(k + 2))


def _verify_moments(moments, classes):
    expected = {}
    for p, pairs in classes.items():
        # Two independent draws give diagonal E[X^2] and cross E[XY].
        outcomes = [int(i < p.numerator) for i in range(p.denominator)]
        diag = Fraction(sum(x * x for x in outcomes), len(outcomes))
        cross = Fraction(sum(x * y for x in outcomes for y in outcomes), len(outcomes)**2)
        # Var(S) = k^2 (cross - p^2) + k (diag - cross), for every k >= 1.
        scaled = p * (1 - p)
        if cross - p**2 != 0 or diag - cross != scaled:
            raise ValueError("invalid polynomial coefficients for the count variance")
        variances = {}
        for k in WIDTHS:
            variance = _binomial_variance(p, k)
            if k * variance != scaled:
                raise ValueError("binomial variance disagrees with independent moments")
            variances[str(k)] = str(variance)
        expected[str(p)] = {
            "pairs": pairs, "diagonal": str(diag), "cross": str(cross),
            "variance_times_k": str(scaled), "variance": variances,
        }
    _equal(moments, expected, "variance classes")


def _verify_affine(cases):
    expected = []
    for n, left, right in [(5, [0, 1], [0, 2]), (6, [0], [5])]:
        # Walk hash values from 0 upwards via the inverse slope. A collision
        # occurs iff the first occupied residue belongs to both images.
        u, v = {i % 5 for i in left}, {i % 5 for i in right}
        hits = []
        for a in range(1, 5):
            inverse = pow(a, -1, 5)
            count = 0
            for start in range(5):
                for t in range(5):
                    residue = (start + inverse * t) % 5
                    if residue in u | v:
                        count += residue in u & v
                        break
            hits.append(count)
        collision = Fraction(sum(hits), 20)
        successes = sum(min(ranks[i] for i in left) == min(ranks[i] for i in right)
                        for ranks in permutations(range(n)))
        jaccard = Fraction(successes, factorial(n))
        if collision == jaccard:
            raise ValueError("affine family failed to exhibit bias")
        expected.append({
            "n": n, "left": left, "right": right,
            "hits_by_slope": hits, "collision": str(collision), "jaccard": str(jaccard),
        })
    _equal(cases, expected, "affine counterexamples")


def _equal(actual, expected, label):
    # Canonical JSON distinguishes integers from booleans.
    if dumps(actual, sort_keys=True) != dumps(expected, sort_keys=True):
        raise ValueError("incorrect MinHash " + label)


def verify(data):
    if type(data) is not dict or set(data) != {"universes", "moments", "affine_mod_5"}:
        raise ValueError("incorrect MinHash sections")
    tables = data["universes"]
    if type(tables) is not dict or set(tables) != {str(n) for n in range(1, 8)}:
        raise ValueError("incomplete universe coverage")
    classes = Counter()
    for n in range(1, 8):
        first = _first_counts(n)
        # The two minima agree iff the first token in the union lies in
        # the intersection. Compare the exact count with J on every pair.
        hits = []
        for a in range(1, 1 << n):
            row = []
            for b in range(1, 1 << n):
                count = sum(c for i, c in enumerate(first[a | b]) if a & b & (1 << i))
                jaccard = Fraction((a & b).bit_count(), (a | b).bit_count())
                if count != factorial(n) * jaccard:
                    raise ValueError("permutation collision probability differs from Jaccard")
                row.append(count)
                classes[jaccard] += 1
            hits.append(row)
        _equal(tables[str(n)], {"permutations": factorial(n), "hits": hits}, f"table n={n}")
    _verify_moments(data["moments"], classes)
    _verify_affine(data["affine_mod_5"])


def mutations(data):
    edits = [
        ("permutation count", ("universes", "7", "permutations"), 5039),
        ("diagonal", ("universes", "7", "hits", 126, 126), 5039),
        ("disjoint subsets", ("universes", "7", "hits", 0, 125), 1),
        ("overlapping subsets", ("universes", "7", "hits", 2, 4), 1679),
        ("pair multiplicity", ("moments", "1/3", "pairs"), 2759),
        ("dependent draws", ("moments", "1/3", "cross"), "1/3"),
        ("variance normalisation", ("moments", "1/2", "variance", "64"), "1/4"),
        ("affine bias", ("affine_mod_5", 0, "collision"), "1/3"),
        ("residue alias", ("affine_mod_5", 1, "hits_by_slope", 0), 0),
    ]
    for label, path, replacement in edits:
        changed = deepcopy(data)
        node = changed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = replacement
        yield label, changed
    changed = deepcopy(data)
    del changed["universes"]["6"]
    yield "missing universe", changed
