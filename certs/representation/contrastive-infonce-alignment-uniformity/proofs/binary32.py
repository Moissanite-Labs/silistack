"""Round positive real intervals to binary32 without floating-point arithmetic.

The producer rounds by searching the encoding space. The verifier checks
neighbouring midpoints directly and uses a separate exponential enclosure.
"""

from copy import deepcopy
from fractions import Fraction as Q
from functools import lru_cache

INFINITY = 0x7F800000
ONE = 0x3F800000
INVERSE_TEMPERATURES = (100, 128, 256)
SCORES = (Q(1), Q(31, 32), Q(7, 8), Q(0), Q(-1))
# Each row has norm 32. The anchor is the first standard basis vector.
POINTS = [[32, 0, 0, 0, 0], [31, 7, 3, 2, 1], [28, 12, 8, 4, 4],
          [0, 32, 0, 0, 0], [-32, 0, 0, 0, 0]]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def value(bits):
    """Include the virtual successor of the largest finite word at 2^128."""
    require(type(bits) is int and 0 <= bits <= INFINITY, "invalid encoding")
    exponent, fraction = divmod(bits, 1 << 23)
    if exponent == 0:
        return Q(fraction, 1 << 149)
    return ((1 << 23) + fraction) * Q(2) ** (exponent - 150)


def round_word(x):
    lo, hi = 0, INFINITY
    while lo < hi:
        word = (lo + hi) // 2
        twice_midpoint = value(word) + value(word + 1)
        if 2 * x < twice_midpoint or (2 * x == twice_midpoint and word % 2 == 0):
            hi = word
        else:
            lo = word + 1
    return lo


def unique_word(bounds):
    lo, hi = bounds
    word = round_word(lo)
    require(word == round_word(hi), "insufficient precision")
    return word


def check_rounding(word, lower, upper):
    """Both endpoints must lie inside one nearest-even rounding cell."""
    centre = value(word)
    require(0 <= lower <= upper, "invalid interval")
    if word:
        gap = 2 * lower - (centre + value(word - 1))
        require(gap > 0 or (gap == 0 and word % 2 == 0), "below rounding cell")
    if word < INFINITY:
        gap = value(word + 1) + centre - 2 * upper
        require(gap > 0 or (gap == 0 and word % 2 == 0), "above rounding cell")


@lru_cache(maxsize=None)
def exp_bounds(x):
    """Taylor series at |x|/m ≤ 1, followed by repeated squaring."""
    m = 1
    while abs(x) > m:
        m *= 2
    y = abs(Q(x)) / m
    total = term = Q(1)
    for j in range(1, 17):
        term *= y / j
        total += term
    # The first omitted term is term*y/17. All later ratios are ≤ 1/18.
    lo = total ** m
    hi = (total + term * y / 17 * Q(18, 17)) ** m
    return (lo, hi) if x >= 0 else (1 / hi, 1 / lo)


@lru_cache(maxsize=None)
def direct_exp_bounds(x):
    """Independent check by a single polynomial at |x|, without squaring."""
    y = abs(Q(x))
    degree = 2 * int(y) + 48
    # Horner's rule for sum(y^k/k!) and its first omitted term.
    lower = omitted = Q(1)
    for j in range(degree, 0, -1):
        lower = 1 + lower * y / j
        omitted *= y / j
    omitted *= y / (degree + 1)
    upper = lower + omitted / (1 - y / (degree + 2))
    return (lower, upper) if x >= 0 else (1 / upper, 1 / lower)


def log_bounds(x, terms):
    """Use ln x = 2 atanh((x-1)/(x+1)) for a shifted sum x ≥ 1."""
    x = Q(x)
    require(x >= 1, "shifted sum must include a unit term")
    z = (x - 1) / (x + 1)
    lower = 2 * sum(z ** k / k for k in range(1, 2 * terms, 2))
    tail = 2 * z ** (2 * terms + 1) / ((2 * terms + 1) * (1 - z * z))
    return lower, lower + tail


def evaluate(beta, shifted):
    logits = [beta * s for s in SCORES]
    shift = max(logits) if shifted else Q(0)
    weights = [unique_word(exp_bounds(x - shift)) for x in logits]
    partials = []
    acc = 0
    for word in weights:
        if INFINITY in (acc, word):
            acc = INFINITY
        else:
            acc = round_word(value(acc) + value(word))
        partials.append(acc)
    row = {
        "inverse_temperature": beta,
        "scores": list(map(str, SCORES)),
        "exp_bits": weights,
        "partial_sum_bits": partials,
        "positive_probability_bits": "NaN",
        "log_sum_exp_bits": INFINITY,
    }
    if acc != INFINITY:
        log_word = unique_word(log_bounds(value(acc), 8))
        row.update(
            log_shifted_sum_bits=log_word,
            positive_probability_bits=round_word(value(weights[0]) / value(acc)),
            log_sum_exp_bits=round_word(shift + value(log_word)),
            margins=[str(logits[0] - x) for x in logits[1:]],
        )
    return row


def generate():
    return [
        {"name": "binary32-unshifted-overflow", "kind": "counterexample",
         "scale": 32, "points": deepcopy(POINTS),
         "cases": [evaluate(b, False) for b in INVERSE_TEMPERATURES]},
        {"name": "binary32-max-shift", "kind": "theorem",
         "scale": 32, "points": deepcopy(POINTS),
         "cases": [evaluate(b, True) for b in INVERSE_TEMPERATURES]},
    ]


def verify_case(row, beta, shifted):
    fields = {"inverse_temperature", "scores", "exp_bits", "partial_sum_bits",
              "positive_probability_bits", "log_sum_exp_bits"}
    if shifted:
        fields.update(("log_shifted_sum_bits", "margins"))
    require(type(row) is dict and set(row) == fields and
            row["inverse_temperature"] == beta, "case header")
    require(row["scores"] == list(map(str, SCORES)), "unexpected scores")
    weights, partials = row["exp_bits"], row["partial_sum_bits"]
    require(type(weights) is type(partials) is list and
            len(weights) == len(partials) == len(SCORES), "wrong row length")
    acc = 0
    for s, word, result in zip(SCORES, weights, partials):
        x = beta * (s - 1 if shifted else s)
        require(value(round_word(abs(x))) == abs(x), "inexact logit")
        check_rounding(word, *direct_exp_bounds(x))
        if INFINITY in (acc, word):
            require(result == INFINITY, "infinite sum")
        else:
            exact = value(acc) + value(word)
            check_rounding(result, exact, exact)
        acc = result

    p = row["positive_probability_bits"]
    if not shifted:
        require(weights[0] == acc == row["log_sum_exp_bits"] == INFINITY,
                "overflow witness")
        require(p == "NaN", "infinity divided by infinity is invalid")
        return
    require(weights[0] == ONE and all(0 <= w <= ONE for w in weights), "max shift")
    require(1 <= value(acc) <= len(weights), "non-finite normaliser")
    probability = 1 / value(acc)
    check_rounding(p, probability, probability)
    require(0 < p <= ONE, "invalid probability")
    log_word = row["log_shifted_sum_bits"]
    check_rounding(log_word, *log_bounds(value(acc), 12))
    exact = beta + value(log_word)
    check_rounding(row["log_sum_exp_bits"], exact, exact)
    require(row["log_sum_exp_bits"] < INFINITY, "unstable log partition")
    margins = [beta * (1 - s) for s in SCORES[1:]]
    require(row["margins"] == list(map(str, margins)) and
            all(a < b for a, b in zip([0] + margins, margins)), "margin order")
    require(weights[-1] == 0, "expected an underflowed tail")


def verify(records):
    require(type(records) is list and len(records) == 2, "binary32 record count")
    # exp(100) > (1 + 1/8)^800 by strict convexity of exp.
    require(Q(9, 8)**800 > 2**128 > 2**128 - 2**103, "overflow threshold")
    for record, name, kind, shifted in (
        (records[0], "binary32-unshifted-overflow", "counterexample", False),
        (records[1], "binary32-max-shift", "theorem", True),
    ):
        require(type(record) is dict and set(record) ==
                {"name", "kind", "cases", "points", "scale"} and
                (record["name"], record["kind"]) == (name, kind), "binary32 header")
        points, q = record["points"], record["scale"]
        require(points == POINTS and q == 32 and
                all(sum(x*x for x in v) == q*q for v in points) and
                tuple(Q(v[0], q) for v in points) == SCORES, "sphere construction")
        require(type(record["cases"]) is list and len(record["cases"]) == 3,
                "missing temperature")
        for row, beta in zip(record["cases"], (100, 128, 256)):
            verify_case(row, beta, shifted)
    for x, word in ((Q(1, 1 << 150), 0), (Q(3, 1 << 150), 2),
                    (Q(1) + Q(1, 1 << 24), ONE), (2**128 - 2**103, INFINITY)):
        require(round_word(x) == word, "tie handling")
        check_rounding(word, x, x)


def mutations(records):
    for index, field, position in (
        (0, "exp_bits", 0), (0, "positive_probability_bits", None),
        (1, "exp_bits", 1), (1, "exp_bits", 4), (1, "partial_sum_bits", 2),
        (1, "positive_probability_bits", None), (1, "log_shifted_sum_bits", None),
        (1, "log_sum_exp_bits", None), (1, "margins", 1),
    ):
        changed = deepcopy(records)
        row = changed[index]["cases"][0]
        if position is None:
            row[field] = 0 if row[field] == "NaN" else row[field] ^ 1
        elif field == "margins":
            row[field][position] = row[field][0]
        else:
            row[field][position] ^= 1
        yield f"case {index} {field} {position}", changed
