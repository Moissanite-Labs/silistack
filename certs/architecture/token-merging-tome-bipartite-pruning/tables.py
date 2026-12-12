"""Deterministic small bipartite problems and their exact integer witnesses."""

from fractions import Fraction


def _inputs(index):
    # Include the obstruction and duplicate witnesses in the vector lanes.
    if index in (4, 5, 6):
        vectors = [
            [(1, 0), (0, 1), (1, 0)],
            [(10, 0), (1, 0), (1, 1)],
            [(1, 0), (1, 0), (0, 1)],
        ][index - 4]
        return vectors + [(0, 0)], [1, 1, 1, 0], 3, 1, 1, 1
    if index == 7:
        return [(10, 10)]*4, [4]*4, 4, 2, 8, 8
    # Alternate N=3 and N=4. Visit both extremes of the mixed-radix
    # space, then stride through it by a prime coprime to every radix.
    step, parity = divmod(index, 2)
    n = 3 + parity
    rank = -step if step < 2 else (step - 1) * 1_000_000_007
    vectors = [(0, 0)] * 4
    sizes = [0] * 4
    for i in range(n):
        rank, point = divmod(rank, 35)
        vectors[i] = divmod(point + 1, 6)
        rank, size = divmod(rank, 4)
        sizes[i] = size + 1
    rank, r = divmod(rank, 1 + n // 2)
    rank, p = divmod(rank, 8)
    return vectors, sizes, n, r, p + 1, rank % 8 + 1


def _cosine_squared(a, b):
    x, y = a
    u, v = b
    return Fraction((x*u + y*v)**2, (x*x + y*y) * (u*u + v*v))


def _match(vectors, sizes, n, r):
    # max and sorted both preserve the first occurrence of a tied score.
    scores = {i: {j: _cosine_squared(vectors[i], vectors[j]) for j in range(1, n, 2)}
              for i in (0, 2)}
    best = {i: max(edges, key=edges.get) for i, edges in scores.items()}
    order = sorted(best, key=lambda i: scores[i][best[i]], reverse=True)
    chosen = {i: best[i] for i in order[:r]}
    result = [n - r, (n - r)**2, n**2, best[0], best[2], order[0],
              chosen.get(0, 0), chosen.get(2, 0)]
    for j in (1, 3):
        members = [j] + [i for i in chosen if chosen[i] == j]
        result.append(sum(sizes[i] for i in members))
        for axis in (0, 1):
            result.append(sum(sizes[i] * vectors[i][axis] for i in members))
    return result


def _distortion(a, b, s, t):
    # Clear the centroid denominator in the second central moment.
    variance = pruning = 0
    for x, y in zip(a, b):
        variance += (s + t) * (s*x*x + t*y*y) - (s*x + t*y)**2
        pruning += s * (x - y)**2
    return variance, s + t, pruning


def _attention(a, b, copies, background):
    # All duplicate keys have value a. The background key has value b.
    mass = sum(copies)
    x, y = background * b[0], background * b[1]
    for weight in copies:
        x += weight * a[0]
        y += weight * a[1]
    return mass, mass + background, x, y


def rows(count):
    """Yield 15 inputs followed by 29 claims per problem, all unsigned."""
    for index in range(count):
        v, s, n, r, p, q = _inputs(index)
        before = _attention(v[0], v[2], (s[0]*p, s[1]*p), s[2]*q)
        after = _attention(v[0], v[2], ((s[0] + s[1])*p,), s[2]*q)
        unweighted = _attention(v[0], v[2], (p,), q)
        if index == 6 and (Fraction(before[2], before[1]) != Fraction(2, 3)
                           or Fraction(unweighted[2], unweighted[1]) != Fraction(1, 2)):
            raise ValueError("missing unweighted bias")
        if before != after:
            raise ValueError("proportional attention changed")
        yield (*v[0], *v[1], *v[2], *v[3], *s, r, p, q,
               *_match(v, s, n, r), *_distortion(v[0], v[1], s[0], s[1]),
               *before, *after, *unweighted)
