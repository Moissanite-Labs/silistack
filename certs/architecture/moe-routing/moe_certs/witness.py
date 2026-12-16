"""Generate and verify the common 16-token certificate.

The verifier accepts alternative tight cuts and strictly supporting prices.
It never obtains an expected vector by running the generator.
"""

from fractions import Fraction as Q
from math import factorial

from .equilibrium import coordinate
from .routing import (auxiliary, capacity, entropy, expert_choice, frequencies,
                      greedy, hall, solve, top_k, verify)

T, E, K = 16, 8, 1
C = capacity(T, E, K)
SCHEMA = (
    ("choice", T), ("loads", E), ("subset", T), ("degrees", E),
    ("accepted", T), ("drops", 1), ("mass", E), ("aux_num", 1),
    ("aux_den", 1), ("bias", E), ("assignment", T), ("balanced", E),
    ("alpha", T), ("primal", 1), ("dual", 1), ("expert_choice", E*C),
    ("coverage", T), ("starved", 1),
)
WIDTH = sum(size for _, size in SCHEMA)


def instance():
    """Rows are probabilities in hundredths plus a token-specific score offset."""
    base = (21, 1, 1, 1, 19, 19, 19, 19)
    rows = [base, base]
    for j in range(4):
        row = list(base)
        row[4+j] += 1
        row[4+(j+1) % 4] -= 1
        rows.extend([tuple(row)] * 2)
    for e in (1, 2, 3):
        row = [1]*4 + [18]*4
        row[e] = 25
        rows.extend([tuple(row)] * 2)
    scores = tuple(tuple(T-t + Q(p, 100) for p in row)
                   for t, row in enumerate(rows))
    return tuple(rows), scores


def units(x):
    scaled = Q(x) * 200
    if scaled.denominator != 1:
        raise ArithmeticError("off the certificate lattice")
    return scaled.numerator


def generate():
    probs, scores = instance()
    choices = top_k(scores, K)
    d = greedy(choices, E, C)
    cut = hall(choices, E, K, C)
    mass = tuple(map(sum, zip(*probs)))
    loss = auxiliary(frequencies(d.loads), frequencies(mass))
    b = coordinate(scores, K, C, [0]*E, 0)
    eq = verify(scores, K, C, top_k(scores, K, b), b)
    picks = tuple(t for row in expert_choice(scores, C) for t in row)
    coverage = tuple(picks.count(t) for t in range(T))
    return (
        *(row[0] for row in choices), *d.loads,
        *(int(t in cut.subset) for t in range(T)), *cut.degrees,
        *(row[0] if row else -1 for row in d.accepted), d.drops,
        *mass, loss.numerator, loss.denominator, *map(units, b),
        *(row[0] for row in eq.assignment), *eq.loads,
        *(units(max(s + price for s, price in zip(row, b))) for row in scores),
        units(eq.primal), units(eq.dual), *picks, *coverage, coverage.count(0),
    )


def unpack(fields):
    if (type(fields) not in (tuple, list) or len(fields) != WIDTH or
            any(type(x) is not int or abs(x) > 10**6 for x in fields)):
        raise ValueError("invalid field sequence")
    obj = {}
    start = 0
    for name, length in SCHEMA:
        obj[name] = tuple(fields[start:start+length]) if length > 1 else fields[start]
        start += length
    return obj


def _check(fields):
    w = unpack(fields)
    probs, scores = instance()
    choices = top_k(scores, K)
    d = greedy(choices, E, C)
    if (w["choice"] != tuple(row[0] for row in choices) or d.loads != w["loads"]
            or w["accepted"] != tuple(row[0] if row else -1 for row in d.accepted)
            or w["drops"] != d.drops or 2 * len(d.starved) < T):
        return False
    if any(x not in (0, 1) for x in w["subset"]):
        return False
    members = [row for row, flag in zip(choices, w["subset"]) if flag]
    degrees = tuple(sum(e in row for row in members) for e in range(E))
    if (degrees != w["degrees"] or
            K * len(members) - sum(min(C, n) for n in degrees) != d.drops):
        return False
    mass = tuple(sum(row[e] for row in probs)
                 for e in range(E))
    if mass != w["mass"] or any(sum(row) != 100 or min(row) <= 0 for row in probs):
        return False
    loss = auxiliary(frequencies(d.loads), frequencies(mass))
    if loss >= 1 or (loss.numerator, loss.denominator) != (w["aux_num"], w["aux_den"]):
        return False

    b = tuple(Q(x, 200) for x in w["bias"])
    assigned = tuple((e,) for e in w["assignment"])
    eq = verify(scores, K, C, assigned, b)
    if eq.loads != w["balanced"] or min(eq.loads) != C:
        return False
    for row, a, e in zip(scores, w["alpha"], w["assignment"]):
        adjusted = tuple(x + y for x, y in zip(row, b))
        if units(adjusted[e]) != a or any(x >= adjusted[e] for i, x in enumerate(adjusted) if i != e):
            return False
    primal = sum(units(scores[t][e]) for t, e in enumerate(w["assignment"]))
    dual = sum(a for a in w["alpha"]) - C*sum(w["bias"])
    if not (primal == dual == w["primal"] == w["dual"]):
        return False
    picks = tuple(t for column in expert_choice(scores, C) for t in column)
    visits = [0]*T
    for t in picks:
        visits[t] += 1
    return (picks == w["expert_choice"] and tuple(visits) == w["coverage"]
            and max(visits) > K and visits.count(0) == w["starved"] > 0)


def accepts(fields):
    """Validate a complete witness, including its cut and both objectives."""
    try:
        return _check(fields)
    except ValueError:
        return False


def softmax_bound():
    """A second, literal exponential gate. Return a strict upper bound.

    In each row one of experts 0..3 scores 0, the other three score -5
    and experts 4..7 score -1/10. Put x=exp(-5), y=exp(-1/10).
    The denominator 1+3x+4y is shared by all rows.
    """
    logits = tuple(tuple(0 if i == e else -5 for i in range(4)) + (Q(-1, 10),)*4
                   for e in (0,)*10 + (1, 1, 2, 2, 3, 3))
    d = greedy(top_k(logits, K), E, C)
    # Positive Taylor terms through degree six and the strict tangent at 0.
    if sum(Q(5**j, factorial(j)) for j in range(7)) <= 100:
        raise ArithmeticError("invalid exponential bound")
    x_upper, y_lower = Q(1, 100), Q(9, 10)
    numerator = sum(n * (n + (T-n)*x_upper) for n in d.loads[:4])
    bound = E * numerator / (T*T*(1 + 4*y_lower))
    if any(d.loads[4:]) or len(d.starved) != T//2 or bound >= 1:
        raise ArithmeticError("invalid softmax witness")
    return bound


def findings():
    fields = generate()
    w = unpack(fields)
    _, scores = instance()
    full = hall([range(E)]*T, E, K, C)
    optimum = solve(scores, K, C)
    if not accepts(fields) or units(optimum.primal) != w["primal"] or full.deficit:
        raise ArithmeticError("certificate cross-check failed")
    m, r = entropy(w["loads"])
    f = frequencies(w["loads"])
    same, uniform = auxiliary(f, f), frequencies([1]*E)
    if same != 1 + E*sum((v-Q(1,E))**2 for v in f) or auxiliary(uniform, uniform) != 1:
        raise ArithmeticError("invalid sharpness control")
    ec = expert_choice(scores, C)
    ec_value = sum(scores[t][e] for e, column in enumerate(ec) for t in column)
    return {
        "expert_choice_score": str(ec_value),
        "f": list(map(str, f)), "P": list(map(str, frequencies(w["mass"]))),
        "aux_equal_marginals": str(same), "aux_uniform": "1",
        "aux_observed": str(Q(w["aux_num"], w["aux_den"])),
        "aux_softmax_strict_upper": str(softmax_bound()),
        "entropy": {"M": m, "R": str(r), "deficit_ratio": str(E**m / r)},
        "fixed_flow": T-w["drops"], "complete_flow": full.flow,
        "bias": [str(Q(x, 200)) for x in w["bias"]],
        "optimal_score": str(optimum.primal), "duality_gap": w["dual"]-w["primal"],
        "equilibrium_drops": greedy(optimum.assignment, E, C).drops,
        "witness": w,
    }


def dimension_grid():
    """Closed-form, strictly ranked optima for all sixteen kernel shapes."""
    records = []
    for width in (8, 16, 64, 128):
        # A column bonus attracts every token to expert 0. Each column
        # must receive k requests at full utilization, fixing that bonus.
        scores = tuple(tuple((t + e) % width + 2*width*(e == 0)
                             for e in range(width)) for t in range(width))
        bias = (-2*width,) + (0,)*(width-1)
        for k in (1, 2, 4, 8):
            cap = capacity(width, width, k)
            choices = top_k(scores, k)
            before = greedy(choices, width, cap)
            cut = hall(choices, width, k, cap)
            adjusted = top_k(scores, k, bias)
            eq = verify(scores, k, cap, adjusted, bias)
            target = width * sum(range(width-k, width)) + 2*width*k
            if (before.drops != cut.deficit or cut.deficit != width-k or
                    eq.primal != target or eq.loads != (k,)*width):
                raise ArithmeticError("cyclic family failed")
            records.append({
                "T": width, "E": width, "k": k, "C": cap,
                "fixed_deficit": cut.deficit, "uncovered": len(before.starved),
                "b0": bias[0], "primal": eq.primal.numerator,
                "dual": eq.dual.numerator, "drops": greedy(adjusted, width, cap).drops,
            })
    return records
