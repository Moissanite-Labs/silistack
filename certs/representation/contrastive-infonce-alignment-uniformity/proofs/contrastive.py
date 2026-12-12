"""Dyadic InfoNCE on the unit circle and an exact finite population.

The positive has index zero. For inverse temperature b, use w_i = 2**(b s_i).
Only integral b s_i are evaluated. For the natural loss ln(Z/w_0), divide
score derivatives by ln 2 and the Hessian by (b ln 2)^2 before storing them.
"""

from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod


# Coordinates in fifths. The anchor points along the first coordinate.
_ANCHOR = [5, 0]
_BATCH = [[3, 4], [4, 3], [0, 5], [-3, -4]]
_TIE = [[3, 4], [4, 3], [4, -3]]
_DOMINANT = [[5, 0], [4, 3], [0, 5], [-3, -4]]
_COINCIDENT = [[3, 4], [5, 0], [0, 5], [-3, -4]]

_CASES = (
    ("margin-partition", "theorem"),
    ("log-sum-exp-convexity", "theorem"),
    ("hard-negative-concentration", "theorem"),
    ("tied-negatives", "counterexample"),
    ("dominant-positive", "counterexample"),
    ("false-negative-score-reversal", "theorem"),
    ("coincident-sphere-gradient", "counterexample"),
    ("finite-batch-cap", "theorem"),
    ("mutual-information-above-cap", "counterexample"),
)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _source(points):
    return {"denominator": 5, "anchor": _ANCHOR, "candidates": points,
            "scores": [str(Q(x, 5)) for x, _ in points]}


def _dyadic(exponent):
    _require(exponent.denominator == 1, "non-integral exponent")
    return Q(2) ** exponent.numerator


def _state(points, beta):
    weights = [_dyadic(Q(beta * x, 5)) for x, _ in points]
    total = sum(weights)
    return ({"inverse_temperature": beta, "weights": list(map(str, weights)),
             "partition": str(total)}, [w / total for w in weights])


def _temperature(points):
    states = []
    for b in (10, 20):
        row, p = _state(points, b)
        states.append(dict(row, negative_share=str(p[1] / (1 - p[0])),
                           batch_share=str(p[1]), gradient=str(b * p[1])))
    return {"source": _source(points), "states": states}


def _reversal(points):
    row, p = _state(points, 5)
    x, y = (Q(a, 5) for a in points[1])
    g = 5 * p[1]
    return {"source": _source(points), "state": row, "same_class": [1, 1, 0, 0],
            "gradient_as_negative": str(g), "gradient_as_positive": str(g - 5),
            "candidate_tangent": [str(g * (1 - x*x)), str(-g * x*y)]}


def _population():
    # For each anchor, k of the two independent marginal draws match.
    counts = [comb(2, k) * 7 ** (2 - k) for k in range(3)]
    ratios = [Q(3 * 1024, (k + 1) * 1024 + 2 - k) for k in range(3)]
    power = prod(ratio ** count for ratio, count in zip(ratios, counts))
    return {"alphabet": 8, "batch_size": 3, "inverse_temperature": 10,
            "matches_per_anchor": counts, "exp_row_estimate": list(map(str, ratios)),
            "exp_64_expected_estimate": str(power), "exp_64_cap": 3**64}


def generate():
    """Build independent JSON records using exact arithmetic only."""
    state, p = _state(_BATCH, 5)
    margins = [str(Q(_BATCH[0][0] - x, 5)) for x, _ in _BATCH[1:]]
    hessian = [[str(pi * (int(i == j) - pj)) for j, pj in enumerate(p)]
               for i, pi in enumerate(p)]
    data = [
        {"source": _source(_BATCH), "state": state, "margins": margins,
         "exp_loss": str(1 / p[0])},
        {"source": _source(_BATCH), "state": state, "hessian": hessian},
        _temperature(_BATCH), _temperature(_TIE), _temperature(_DOMINANT),
        _reversal(_BATCH), _reversal(_COINCIDENT), _population(),
        {"joint_counts": [[int(i == j) for i in range(8)] for j in range(8)],
         "exp_mutual_information": 8, "batch_size": 3},
    ]
    return [dict(name=name, kind=kind, **deepcopy(payload))
            for (name, kind), payload in zip(_CASES, data)]


def _check_types(obj):
    if type(obj) is dict:
        for key, child in obj.items():
            _require(type(key) is str, "non-string field")
            _check_types(child)
    elif type(obj) is list:
        for child in obj:
            _check_types(child)
    else:
        _require(type(obj) in (int, str), "unexpected scalar type")


def _fields(record, *names):
    _require(type(record) is dict and set(record) == set(names), "unexpected fields")


def _scores(source, points):
    _fields(source, "denominator", "anchor", "candidates", "scores")
    a, u, d = source["anchor"], source["candidates"], source["denominator"]
    _require((a, u, d) == (_ANCHOR, points, 5), "wrong batch")
    for v in [a] + u:
        _require(sum(x*x for x in v) == d*d, "non-unit vector")
    scores = [Q(sum(x*y for x, y in zip(a, v)), d*d) for v in u]
    _require(source["scores"] == list(map(str, scores)), "incorrect scores")
    return scores


def _partition(state, scores, beta, *extra):
    _fields(state, "inverse_temperature", "weights", "partition", *extra)
    _require(state["inverse_temperature"] == beta, "inverse temperature")
    values = state["weights"]
    _require(type(values) is list and len(values) == len(scores), "weight count")
    weights = []
    for text, s in zip(values, scores):
        k = s * beta
        _require(k.denominator == 1, "score off the dyadic grid")
        n = k.numerator
        # Clear powers of two even for negative logits.
        w = Q(1 << max(n, 0), 1 << max(-n, 0))
        _require(str(w) == text, "incorrect Boltzmann weight")
        weights.append(w)
    _require(str(sum(weights)) == state["partition"], "partition mismatch")
    return weights


def _verify_margins(row):
    _fields(row, "source", "state", "margins", "exp_loss")
    scores = _scores(row["source"], _BATCH)
    w = _partition(row["state"], scores, 5)
    m = [scores[0] - s for s in scores[1:]]
    _require(row["margins"] == list(map(str, m)), "margin mismatch")
    for i, j in combinations(range(len(w)), 2):
        _require(w[i] / w[j] == _dyadic(5 * (scores[i] - scores[j])), "pairwise odds")
    ratio = 1 + sum(_dyadic(-5 * gap) for gap in m)
    hardest = _dyadic(-5 * min(m))
    _require(1 + hardest <= ratio <= 1 + len(m) * hardest, "hardest margin bounds")
    _require(ratio * w[0] == sum(w) and str(ratio) == row["exp_loss"], "loss identity")


def _verify_convexity(row):
    _fields(row, "source", "state", "hessian")
    scores = _scores(row["source"], _BATCH)
    w = _partition(row["state"], scores, 5)
    # Positive edge weights certify the whole quadratic form. Its kernel
    # consists of constant directions, since every pair occurs.
    laplacian = [[Q(0) for _ in w] for _ in w]
    for i, j in combinations(range(len(w)), 2):
        edge = w[i] * w[j] / sum(w)**2
        _require(edge > 0, "missing edge")
        laplacian[i][i] += edge
        laplacian[j][j] += edge
        laplacian[i][j] -= edge
        laplacian[j][i] -= edge
    _require(row["hessian"] == [list(map(str, v)) for v in laplacian], "Hessian mismatch")


def _verify_temperature(row, points):
    _fields(row, "source", "states")
    scores = _scores(row["source"], points)
    _require(scores[1] == max(scores[1:]), "wrong hardest negative")
    states = row["states"]
    _require(type(states) is list and len(states) == 2, "temperature count")
    evidence = []
    for state, b in zip(states, (10, 20)):
        w = _partition(state, scores, b, "negative_share", "batch_share", "gradient")
        q = w[1] / sum(w[1:])
        p = w[1] / sum(w)
        _require(state["negative_share"] == str(q), "conditional share")
        _require(state["batch_share"] == str(p), "batch share")
        _require(state["gradient"] == str(b*p), "score derivative")
        evidence.append((w, q, p, b*p))
    (warm, q, p, g), (cold, qc, pc, gc) = evidence
    for j in range(len(scores)):
        factor = cold[j] * warm[1] / (warm[j] * cold[1])
        _require(factor == _dyadic(10 * (scores[j] - scores[1])), "relative odds")
    if points == _TIE:
        _require(scores[1] == scores[2] and q == qc == Q(1, 2), "tie changes share")
    else:
        _require(scores[1] > max(scores[2:]) and qc > q, "no strict concentration")
        if points == _DOMINANT:
            _require(scores[0] > scores[1] and pc < p and gc < g, "dominant positive")
        else:
            _require(scores[0] < scores[1] and pc > p and gc > g, "batch concentration")


def _verify_reversal(row, points):
    _fields(row, "source", "state", "same_class", "gradient_as_negative",
            "gradient_as_positive", "candidate_tangent")
    scores = _scores(row["source"], points)
    w = _partition(row["state"], scores, 5)
    _require(row["same_class"] == [1, 1, 0, 0], "false-negative labels")
    negative = 5 * w[1] / sum(w)
    positive = -5 * (sum(w) - w[1]) / sum(w)
    _require(negative > 0 > positive and negative - positive == 5, "gradient signs")
    _require(row["gradient_as_negative"] == str(negative), "repulsion")
    _require(row["gradient_as_positive"] == str(positive), "attraction")
    # Project the anchor into the tangent space at the false negative.
    v = [Q(x, 5) for x in points[1]]
    tangent = [negative * (Q(a, 5) - scores[1]*x) for a, x in zip(_ANCHOR, v)]
    _require(row["candidate_tangent"] == list(map(str, tangent)), "candidate gradient")
    _require(sum(x*t for x, t in zip(v, tangent)) == 0, "non-tangent gradient")
    norm = sum(t*t for t in tangent)
    _require(norm == negative**2 * (1 - scores[1]**2), "projected norm")
    _require((norm == 0) == (points == _COINCIDENT), "coincidence")


def _verify_population(row):
    _fields(row, "alphabet", "batch_size", "inverse_temperature", "matches_per_anchor",
            "exp_row_estimate", "exp_64_expected_estimate", "exp_64_cap")
    _require((row["alphabet"], row["batch_size"], row["inverse_temperature"])
             == (8, 3, 10), "population parameters")
    # X=Y is uniform. All 512 triples (X, negative, negative) are equiprobable.
    # Scores of the standard basis vectors are Kronecker deltas.
    ratios = {}
    for x in range(8):
        power = Q(1)
        counts = [0, 0, 0]
        for j, k in product(range(8), repeat=2):
            w = [1 << (10 * int(x == y)) for y in (x, j, k)]
            extra = int(x == j) + int(x == k)
            counts[extra] += 1
            ratio = Q(3 * w[0], sum(w))
            _require(0 < ratio < 3, "row cap")
            _require(ratios.setdefault(extra, ratio) == ratio, "collision class")
            power *= ratio
        _require(row["matches_per_anchor"] == counts, "collision frequencies")
        _require(row["exp_64_expected_estimate"] == str(power), "population product")
        _require(row["exp_64_cap"] == 3**64 and 1 < power < 3**64, "expected cap")
    _require(row["exp_row_estimate"] == [str(ratios[i]) for i in range(3)], "row estimates")
    return power


def _verify_information(row, power):
    _fields(row, "joint_counts", "exp_mutual_information", "batch_size")
    counts = row["joint_counts"]
    _require(type(counts) is list and len(counts) == 8, "alphabet")
    likelihood = Q(1)
    for i, line in enumerate(counts):
        _require(line == [0]*i + [1] + [0]*(7-i), "joint distribution")
    total = sum(map(sum, counts))
    for i, line in enumerate(counts):
        for j, n in enumerate(line):
            if n:
                # Multiply likelihood ratios to exponentiate total times MI.
                likelihood *= Q(n * total, sum(line) * sum(r[j] for r in counts)) ** n
    _require(row["exp_mutual_information"] == 8 and likelihood == 8**total, "true MI")
    _require(row["batch_size"] == 3 and power < 3**64 < likelihood**8, "MI above cap")


def verify(records):
    """Check each witness by its identities, independently of generation."""
    _check_types(records)
    _require(type(records) is list and len(records) == len(_CASES), "record count")
    rows = []
    for record, (name, kind) in zip(records, _CASES):
        _require(type(record) is dict and record.get("name") == name
                 and record.get("kind") == kind, "unexpected contrastive claim")
        rows.append({k: v for k, v in record.items() if k not in ("name", "kind")})
    _verify_margins(rows[0])
    _verify_convexity(rows[1])
    _verify_temperature(rows[2], _BATCH)
    _verify_temperature(rows[3], _TIE)
    _verify_temperature(rows[4], _DOMINANT)
    _verify_reversal(rows[5], _BATCH)
    _verify_reversal(rows[6], _COINCIDENT)
    _verify_information(rows[8], _verify_population(rows[7]))


def mutations(records):
    """Inject one faulty claim at a time without changing record names."""
    changes = [
        ("margin sign", (0, "margins", 0), "1/5"),
        ("omit positive", (0, "exp_loss"), "137/64"),
        ("reciprocal exponent", (0, "state", "weights", 3), "8"),
        ("missing curvature", (1, "hessian", 0, 1), "0"),
        ("cooling direction", (2, "states", 1, "inverse_temperature"), 5),
        ("batch as conditional", (2, "states", 1, "negative_share"),
         records[2]["states"][1]["batch_share"]),
        ("winner takes ties", (3, "states", 1, "negative_share"), "1"),
        ("ignore dominant positive", (4, "states", 1, "gradient"), "20"),
        ("incorrect semantic class", (5, "same_class", 1), 0),
        ("score attraction", (5, "gradient_as_negative"), records[5]["gradient_as_positive"]),
        ("nonzero coincident force", (6, "candidate_tangent", 0), "1"),
        ("drop collisions", (7, "matches_per_anchor"), [64, 0, 0]),
        ("attain cap", (7, "exp_64_expected_estimate"), str(3**64)),
        ("cap true information", (8, "exp_mutual_information"), 3),
        ("corrupt joint", (8, "joint_counts", 1, 0), 1),
    ]
    for label, path, replacement in changes:
        mutant = deepcopy(records)
        target = mutant
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = replacement
        yield label, mutant
