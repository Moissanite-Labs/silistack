"""Exact bipartite matching, reconstruction error and attention identities."""

from fractions import Fraction


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def _sequence(x):
    return type(x) in (tuple, list) and len(x) > 0


def _matrix(rows):
    _require(_sequence(rows) and all(_sequence(x) for x in rows), "empty matrix or row")
    _require(all(len(x) == len(rows[0]) for x in rows), "ragged matrix")
    _require(all(type(c) in (int, Fraction) for x in rows for c in x), "inexact coordinate")
    return tuple(tuple(map(Fraction, x)) for x in rows)


def _weights(sizes, n):
    _require(_sequence(sizes) and len(sizes) == n, "size count")
    _require(all(type(s) is int and s > 0 for s in sizes), "non-positive or non-integral size")
    return tuple(sizes)


def _moment(xs, weights):
    return tuple(sum(s * v for s, v in zip(weights, col)) for col in zip(*xs))


def _centre(xs, sizes):
    total = sum(sizes)
    return tuple(v / total for v in _moment(xs, sizes))


def _distance(x, y):
    return sum((u - v) ** 2 for u, v in zip(x, y))


def _score(x, y):
    """Signed square is strictly increasing in cosine, even for negative dots."""
    dot = sum(u * v for u, v in zip(x, y))
    return dot * abs(dot) / (sum(u*u for u in x) * sum(v*v for v in y))


def _groups(n, edges):
    dest = dict(edges)
    buckets = {j: [] for j in range(n) if j not in dest}
    for i in range(n):
        buckets[dest.get(i, i)].append(i)
    return tuple(buckets.values())


def match(vectors, sizes, r):
    """Return ranked edges, surviving centres in index order and their sizes."""
    xs = _matrix(vectors)
    n = len(xs)
    ss = _weights(sizes, n)
    _require(all(any(x) for x in xs), "undefined cosine")
    _require(type(r) is int and 0 <= r <= n // 2, "invalid merge count")
    a, b = range(0, n, 2), range(1, n, 2)
    _check(len(a) == (n + 1) // 2 and len(b) == n // 2, "split")
    # Ascending indices give first place to the smaller index in both ties.
    best = []
    if r:
        for i in a:
            j = max(b, key=lambda k: _score(xs[i], xs[k]))
            best.append((i, j))
        best.sort(key=lambda ij: _score(xs[ij[0]], xs[ij[1]]), reverse=True)
    edges = tuple(best[:r])
    groups = _groups(n, edges)
    weights = tuple(sum(ss[i] for i in g) for g in groups)
    centres = tuple(_centre([xs[i] for i in g], [ss[i] for i in g]) for g in groups)
    _check(len(edges) == r and len(centres) == n - r, "cardinality")
    _check(sum(weights) == sum(ss), "mass")
    _check(_moment(centres, weights) == _moment(xs, ss), "first moment")
    return edges, centres, weights


def cascade(vectors, schedule):
    """Trace regrouping, comparing accumulated increments with direct original SSE."""
    _require(_sequence(schedule), "empty schedule")
    original = xs = _matrix(vectors)
    n = len(xs)
    sizes = (1,) * n
    members = [[i] for i in range(n)]
    layers = []
    cost = error = 0
    ratio = Fraction(1)
    for r in schedule:
        m = len(xs)
        edges, ys, weights = match(xs, sizes, r)
        groups = _groups(m, edges)
        members = [sorted(k for i in g for k in members[i]) for g in groups]
        _check(sorted(k for g in members for k in g) == list(range(n)), "partition")
        _check(tuple(map(len, members)) == weights and sum(weights) == n, "original mass")
        error += sum(sizes[i] * _distance(xs[i], y) for g, y in zip(groups, ys) for i in g)
        direct = sum(_distance(original[i], y) for g, y in zip(members, ys) for i in g)
        _check(error == direct, "variance decomposition")
        step = Fraction((m - r)**2, m**2)
        ratio *= step
        cost += len(ys)**2
        _check(ratio == Fraction(len(ys)**2, n**2), "quadratic cost")
        layers.append({
            "split": [(m + 1) // 2, m // 2], "r": r, "edges": edges,
            "signed_squared_cosines": [_score(xs[i], xs[j]) for i, j in edges],
            "members": members, "centres": ys, "sizes": weights, "count": len(ys),
            "moment": _moment(ys, weights), "squared_error": error,
            "step_ratio": step, "ratio_to_start": ratio,
        })
        xs, sizes = ys, weights
    return {"input": original, "layers": layers,
            "summed_cost_ratio": Fraction(cost, len(schedule) * n**2)}


def attention(values, sizes, exponentials):
    """One query, with exp(logit) supplied directly in positive rational units."""
    xs = _matrix(values)
    ss = _weights(sizes, len(xs))
    _require(_sequence(exponentials) and len(exponentials) == len(xs), "key count")
    _require(all(type(e) in (int, Fraction) and e > 0 for e in exponentials),
             "invalid exponential")
    w = tuple(s * Fraction(e) for s, e in zip(ss, exponentials))
    z = sum(w)
    return {"mass": w, "normaliser": z, "numerator": _moment(xs, w),
            "probabilities": tuple(v / z for v in w), "output": _centre(xs, w)}


def identical(values, sizes, exponentials, a, b):
    before = attention(values, sizes, exponentials)
    xs = _matrix(values)
    n = len(xs)
    _require(type(a) is int and type(b) is int and 0 <= a < b < n, "pair indices")
    _require(xs[a] == xs[b] and exponentials[a] == exponentials[b], "unequal pair")
    keep = [i for i in range(n) if i != a]

    def combine(entries):
        return tuple(entries[i] + (entries[a] if i == b else 0) for i in keep)

    after = attention([xs[i] for i in keep], combine(sizes), [exponentials[i] for i in keep])
    for field in ("normaliser", "numerator", "output"):
        _check(before[field] == after[field], "proportional attention " + field)
    for field in ("mass", "probabilities"):
        _check(combine(before[field]) == after[field], "grouped " + field)
    return {"exp": tuple(map(Fraction, exponentials)), "before": before, "after": after}


def _attention_examples():
    values = [(1, -1), (0, 2), (1, -1), (4, 1)]
    sizes = [2, 1, 3, 2]
    queries = [identical(values, sizes, row, 0, 2) for row in (
        (Fraction(1, 3), 2, Fraction(1, 3), Fraction(1, 5)),
        (4, Fraction(1, 2), 4, 3),
    )]
    pair = identical([(1,), (1,), (0,)], [1, 1, 1], [1, 1, 1], 0, 1)
    dropped = attention([(1,), (0,)], [1, 1], [1, 1])
    _check(pair["after"]["probabilities"] == (Fraction(2, 3), Fraction(1, 3)),
           "duplicate mass")
    _check(dropped["probabilities"] == (Fraction(1, 2),) * 2, "unweighted mass")
    loss = pair["before"]["output"][0] - dropped["output"][0]
    _check(loss == Fraction(1, 6), "unweighted bias")
    return {"values": values, "sizes": sizes, "pair": [0, 2], "queries": queries,
            "unit_example": {"values": [[1], [1], [0]], "sizes": [1, 1, 1],
                             "weighted": pair, "unweighted": dropped, "loss": loss}}


def variance(vectors, sizes):
    """Compare the optimal centre with discarding a and reconstructing it by b."""
    xs = _matrix(vectors)
    _require(len(xs) == 2, "expected two vectors")
    sa, sb = _weights(sizes, 2)
    centre = _centre(xs, sizes)
    lhs = sum(s * _distance(x, centre) for s, x in zip(sizes, xs))
    dist = _distance(*xs)
    rhs = Fraction(sa * sb, sa + sb) * dist
    prune = sa * dist
    _check(lhs == rhs, "centroid variance")
    _check((lhs == prune == 0) if xs[0] == xs[1] else (0 < lhs < prune), "pruning")
    return {"vectors": xs, "sizes": sizes, "centre": centre, "squared_error": lhs,
            "pair_formula": rhs, "prune_to_second": prune}


def _obstruction(vectors, alternative, expected):
    chosen, _, _ = match(vectors, [1, 1, 1], 1)
    _check(chosen == ((0, 1),), "greedy pair")

    def pair(ij):
        return variance([vectors[i] for i in ij], [1, 1])["squared_error"]

    actual, better = pair(chosen[0]), pair(alternative)
    _check((actual, better) == expected and actual > better, "strict obstruction")
    return {"vectors": vectors, "edge": chosen[0], "error": actual,
            "alternative": alternative, "alternative_error": better}


def _order_examples():
    xs = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 1)]
    early, late = cascade(xs, [2, 1]), cascade(xs, [1, 2])
    first, second = early["layers"][-1], late["layers"][-1]
    _check(first["members"] == [[0, 1, 4], [2, 3]], "early partition")
    _check(second["members"] == [[1, 2, 3], [0, 4]], "late partition")
    _check(first["squared_error"] == Fraction(11, 6) and second["squared_error"] == 3,
           "schedule distortion")
    _check(early["summed_cost_ratio"] == Fraction(13, 50)
           and late["summed_cost_ratio"] == Fraction(2, 5), "summed cost")
    # The weighted mean itself is associative. Full coalescence erases the difference.
    left = cascade(xs, [2, 1, 1])["layers"][-1]
    right = cascade(xs, [1, 2, 1])["layers"][-1]
    _check(left["centres"] == right["centres"] == ((Fraction(6, 5), Fraction(7, 5)),),
           "common centroid")
    return {"early": early, "late": late, "fully_merged": left["centres"][0]}


def _plain(x):
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    return x


def certify():
    # Same scores everywhere check both tie rules and simultaneous shared targets.
    shared = cascade([(1, 1)] * 5, [2, 1, 1])
    _check(shared["layers"][0]["edges"] == ((0, 1), (2, 1)), "stable ties")
    _check(shared["layers"][0]["sizes"] == (3, 1, 1), "shared target")
    _check(shared["layers"][-1]["squared_error"] == 0, "identical tokens")
    signed = cascade([(1, 0), (-1, 0), (1, 1), (-1, -2)], [1])
    _check(signed["layers"][0]["edges"] == ((0, 3),), "negative cosine order")
    for n in range(1, 18):
        xs = [(i + 1, (i * i) % 7 + 1) for i in range(n)]
        for r in range(n // 2 + 1):
            match(xs, [1] * n, r)
    return _plain({
        "shared_target": shared, "negative_cosine": signed,
        "schedules": _order_examples(), "attention": _attention_examples(),
        "variance": variance([(Fraction(1, 3), -1), (2, 4)], [2, 3]),
        "blindness": _obstruction([(1, 0), (0, 1), (1, 0)], (0, 2), (1, 0)),
        "greedy": _obstruction([(10, 0), (1, 0), (1, 1)], (2, 1),
                               (Fraction(81, 2), Fraction(1, 2))),
    })


def invalid_cases():
    xs, ss = [(1,), (1,)], [1, 1]
    bad = [
        (match, [], [], 0), (match, [()], [1], 0), (match, [(0,), (1,)], ss, 1),
        (match, [(1,), (1, 2)], ss, 1), (match, [(True,), (1,)], ss, 1),
        (match, [(1.0,), (1,)], ss, 1), (match, xs, [1], 1),
        (match, xs, [0, 1], 1), (match, xs, [-1, 2], 1),
        (match, xs, [True, 1], 1), (match, xs, [Fraction(3, 2), 1], 1),
        (match, xs, ss, -1), (match, xs, ss, True), (match, xs, ss, 2),
        (match, xs * 2 + [(1,)], [1] * 5, 3), (match, [(1,)], [1], 1),
        (cascade, xs, []), (cascade, xs, [1, 1]),
        (attention, xs, ss, [1]), (attention, xs, ss, [1, 0]),
        (attention, xs, ss, [1, -1]), (attention, xs, ss, [1, 0.5]),
        (identical, xs, ss, [1, 2], 0, 1), (identical, [(1,), (2,)], ss, ss, 0, 1),
        (identical, xs, ss, ss, 0, 0), (identical, xs, ss, ss, -1, 1),
        (variance, xs + [(1,)], ss), (variance, xs, [0, 1]),
    ]
    for i, (fn, *args) in enumerate(bad):
        try:
            fn(*args)
        except ValueError:
            continue
        raise ArithmeticError(f"invalid fixture {i} accepted by {fn.__name__}")
    return len(bad)


def cascade_rows():
    """Encode inputs, schedules and each predicted layer as integer records."""
    sample = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 1)]
    cases = [(sample, [2, 1]), (sample, [1, 2]), ([(1, 1)] * 5, [2, 1, 1]),
             ([(1, 0), (0, 1), (1, 0)], [1])]
    for index in range(252):
        n = index % 12 + 1
        code = (index + 1) * 1000000007
        vectors = []
        for i in range(n):
            code = (code * 1664525 + 1013904223) % (1 << 32)
            vectors.append(divmod((code >> 8) % 35 + 1, 6))
        schedule = []
        for layer in range(1 + (index // 12 + n) % 6):
            r = (index // 12 + 2*layer) % (n // 2 + 1)
            schedule.append(r)
            n -= r
        cases.append((vectors, schedule))

    for xs, schedule in cases:
        words = [len(xs), len(schedule)]
        for x in xs:
            words.extend(x)
        sizes = [1] * len(xs)
        for r in schedule:
            n = len(xs)
            edges, xs, sizes = match(xs, sizes, r)
            words.append(r)
            for edge in edges:
                words.extend(edge)
            words.extend((len(xs)**2, n**2))
            for x, size in zip(xs, sizes):
                moment = [size*t for t in x]
                _check(all(t.denominator == 1 for t in moment), "non-integral moment")
                words.extend((size, *(int(t) for t in moment)))
        yield tuple(words)
