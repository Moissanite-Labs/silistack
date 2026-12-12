"""Rational log bounds and exact rounding witnesses for policy ratios."""

from fractions import Fraction as Q
from math import factorial


def _require(ok, claim):
    if not ok:
        raise ValueError(claim)


def _ratio(value):
    _require(type(value) in (int, Q) and value > 0, "expected a positive rational")
    return Q(value)


def _log_bounds(r):
    # Both formulae meet log at unity. Their order reverses there.
    r = _ratio(r)
    pade = 2 * (r - 1) / (r + 1)
    trapezoid = (r * r - 1) / (2 * r)
    return min(pade, trapezoid), max(pade, trapezoid)


def _sample(r):
    lo, hi = _log_bounds(r)
    return {"ratio": r, "log_lower": lo, "log_upper": hi,
            "k3_lower": r - 1 - hi, "k3_upper": r - 1 - lo}


def _policy():
    old = [Q(1, 2), Q(1, 3), Q(1, 6)]
    new = [Q(1, 4), Q(1, 3), Q(5, 12)]
    ratios = [q / p for p, q in zip(old, new)]
    beta = Q(3, 2)
    correction = sum(p * (r - 1) for p, r in zip(old, ratios))

    def penalty(bound):
        return beta * sum(p * _sample(r)[bound] for p, r in zip(old, ratios))

    return {"old": old, "new": new, "ratios": ratios, "beta": beta,
            "expected_correction": correction,
            "penalty_lower": penalty("k3_lower"), "penalty_upper": penalty("k3_upper")}


def _normal_bits(x):
    """Round a positive rational in the normal binary32 range to nearest, ties even."""
    x = _ratio(x)
    _require(Q(1, 1 << 126) <= x < 1 << 128, "input outside normal range")
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Q(2) ** exponent:
        exponent -= 1
    scaled = x * Q(2) ** (23 - exponent)
    mantissa, rem = divmod(scaled.numerator, scaled.denominator)
    if 2 * rem > scaled.denominator or (2 * rem == scaled.denominator and mantissa % 2):
        mantissa += 1
    # A carry out of the significand increments the exponent.
    return ((exponent + 126) << 23) + mantissa


def _boundary(side):
    n = (1 << 24) - 5
    old = Q(n, 1 << 25)
    new = Q((4 + side) * n + side, 1 << 27)
    epsilon = Q(1, 4)
    edge = 1 + side * epsilon
    r = new / old
    margin = (new.numerator * old.denominator * edge.denominator
              - old.numerator * new.denominator * edge.numerator)
    return {"old": old, "new": new, "epsilon": epsilon, "boundary": edge,
            "ratio": r, "cleared_margin": margin,
            "old_bits": _normal_bits(old), "new_bits": _normal_bits(new),
            "epsilon_bits": _normal_bits(epsilon), "boundary_bits": _normal_bits(edge),
            "ratio_bits": _normal_bits(r)}


def _exp_witness(x):
    # The omitted terms of the exponential series at one are strictly positive.
    lower = sum(Q(1, factorial(k)) for k in range(7))
    witness = {"log_ratio": x, "e_lower": lower}
    if x > 0:
        witness.update(exp_lower=lower ** x, rounding_midpoint=(1 << 128) - (1 << 103),
                       result_bits=0x7F800000)
    else:
        witness.update(exp_upper=lower ** x, rounding_midpoint=Q(1, 1 << 150),
                       result_bits=0)
    return witness


_CLAIMS = (
    ("theorem", "Rational bounds for the logarithm"),
    ("theorem", "Non-negative sample penalty"),
    ("theorem", "Expected KL penalty bounds"),
    ("counterexample", "Negative single-sample log loss"),
    ("counterexample", "Missed upper clip"),
    ("counterexample", "Missed lower clip"),
    ("counterexample", "Overflow of an exponentiated log ratio"),
    ("counterexample", "Underflow to zero of an exponentiated log ratio"),
)
_RATIOS = [Q(1, 10), Q(1, 2), Q(99, 100), Q(1), Q(101, 100), Q(2), Q(10)]


def generate():
    lo, hi = _log_bounds(Q(2))
    witnesses = [
        {"pade": {"numerator": [-2, 2, 0], "denominator": [1, 1]},
         "trapezoid": {"numerator": [-1, 0, 1], "denominator": [0, 2]}},
        {"samples": [_sample(r) for r in _RATIOS]},
        _policy(),
        {"ratio": Q(2), "k1_lower": -hi, "k1_upper": -lo},
        _boundary(1), _boundary(-1), _exp_witness(89), _exp_witness(-104),
    ]
    return [{"kind": kind, "name": name, "witness": w}
            for (kind, name), w in zip(_CLAIMS, witnesses)]


def _check_polynomial(bound, denominator, derivative):
    """Coefficients run from constant term upwards. D is positive on x > 0."""
    n, d = bound["numerator"], bound["denominator"]
    _require(len(n) == 3 and d == denominator and sum(n) == 0, "contact at one")

    # x D² (log(x) - N/D)' = D² + x (N D' - N' D).
    # The expected factors are (x-1)² and -2x(x-1)². Integrating from
    # one to x therefore sandwiches log, reversing direction below one.
    gap = [0] * 4
    for i, a in enumerate(d):
        for j, b in enumerate(d):
            gap[i + j] += a * b
        for j, b in enumerate(n):
            gap[i + j] += (i - j) * a * b
    _require(gap == derivative, "log derivative comparison")

    # (x-1) D - N = (x-1)² for both bounds. Thus k3 lies between
    # (x-1)²/(x+1) and (x-1)²/(2x), strictly positive away from one.
    slack = [-d[0] - n[0], d[0] - d[1] - n[1], d[1] - n[2]]
    _require(slack == [1, -2, 1], "penalty slack polynomial")


def _check_samples(samples):
    _require([row["ratio"] for row in samples] == _RATIOS, "sample coverage")
    for row in samples:
        x = _ratio(row["ratio"])
        square = (x - 1) ** 2
        low = square / max(2 * x, x + 1)
        high = square / min(2 * x, x + 1)
        _require(0 <= low <= high and (low == 0) == (x == 1), "k3 equality case")
        _require(row["k3_lower"] == low and row["k3_upper"] == high, "k3 enclosure")
        _require(row["log_lower"] + high == x - 1 == row["log_upper"] + low,
                 "log enclosure")


def _check_policy(w):
    p, q = w["old"], w["new"]
    ratios = [_ratio(r) for r in w["ratios"]]
    _require(len(p) == len(q) == len(ratios) == 3 and min(p + q) > 0
             and sum(p) == sum(q) == 1 and w["beta"] > 0, "normalised policies")
    _require([a * x for a, x in zip(p, ratios)] == q, "policy ratios")
    # E_old[k3-k1] = sum(new-old) = 0. Recompute the penalty from k1 alone.
    _require(w["expected_correction"] == sum(q) - sum(p) == 0, "KL correction")
    low = high = Q(0)
    for a, x in zip(p, ratios):
        pade = (2 - 2 * x) / (1 + x)
        trapezoid = (Q(1) / x - x) / 2
        low += a * min(pade, trapezoid)
        high += a * max(pade, trapezoid)
    _require(0 < w["penalty_lower"] == w["beta"] * low
             and w["penalty_upper"] == w["beta"] * high, "expected KL penalty")


def _decode(bits):
    """Decode a positive normal binary32 bit pattern without machine arithmetic."""
    _require(type(bits) is int, "expected integer bits")
    biased, fraction = divmod(bits, 1 << 23)
    _require(1 <= biased <= 254, "positive normal binary32 required")
    return ((1 << 23) + fraction) * Q(2) ** (biased - 150)


def _check_boundary(w, side):
    for name in ("old", "new", "epsilon", "boundary"):
        _require(_decode(w[name + "_bits"]) == w[name], "inexact " + name)
    p, q, edge, r = w["old"], w["new"], w["boundary"], w["ratio"]
    _require(0 < p < 1 and 0 < q < 1 and 0 < w["epsilon"] < 1, "clip inputs")
    _require(p * r == q and edge == 1 + side * w["epsilon"], "exact ratio and boundary")
    scale = p.denominator * q.denominator * edge.denominator
    _require(w["cleared_margin"] == scale * (q - edge * p)
             and side * w["cleared_margin"] > 0, "strict rational clip")

    # Strictly inside the half-ULP interval, so the rounded division
    # equals the boundary. Both strict binary32 clipping tests miss.
    bits = w["boundary_bits"]
    adjacent = _decode(bits + side)
    _require(0 < 2 * side * (r - edge) < side * (adjacent - edge), "rounding interval")
    _require(w["ratio_bits"] == bits, "missed clip")


def _check_exp(w, x):
    # Independent nested evaluation of the degree-six Taylor polynomial.
    lower = Q(1)
    for k in range(6, 0, -1):
        lower = 1 + lower / k
    _require(w["log_ratio"] == x and w["e_lower"] == lower, "exponential series")
    if x > 0:
        midpoint = (_decode(0x7F7FFFFF) + (1 << 128)) / 2
        _require(w["exp_lower"] == lower ** x > midpoint == w["rounding_midpoint"]
                 and w["result_bits"] == 0x7F800000, "overflow to infinity")
    else:
        midpoint = Q(2) ** -126 / (1 << 23) / 2
        _require(w["exp_upper"] * lower ** (-x) == 1
                 and 0 < w["exp_upper"] < midpoint == w["rounding_midpoint"]
                 and w["result_bits"] == 0, "underflow to zero")


def verify(records):
    _require([(r["kind"], r["name"]) for r in records] == list(_CLAIMS), "ratio claims")
    bounds, samples, policy, naive, upper, lower, overflow, underflow = (
        r["witness"] for r in records)
    _check_polynomial(bounds["pade"], [1, 1], [1, -2, 1, 0])
    _check_polynomial(bounds["trapezoid"], [0, 2], [0, -2, 4, -2])
    _check_samples(samples["samples"])
    _check_policy(policy)
    _require(naive["ratio"] == 2 and naive["k1_lower"] == Q(-3, 4)
             and naive["k1_upper"] == Q(-2, 3) < 0, "negative naive estimator")
    _check_boundary(upper, 1)
    _check_boundary(lower, -1)
    _check_exp(overflow, 89)
    _check_exp(underflow, -104)
