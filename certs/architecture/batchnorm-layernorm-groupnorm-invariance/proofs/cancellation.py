"""Round each primitive operation separately, summing from left to right.

Only finite normal numbers occur in the naive traces. The verifier decodes
adjacent bit patterns to check rounding without calling the encoder.
"""

from fractions import Fraction as F
from itertools import combinations


# Inputs share the same deviations. A smaller shift keeps the sum of four
# squares finite even in the narrower format.
FORMATS = {
    "binary16_cancellation": (11, 15, 100),
    "binary32_cancellation": (24, 127, 10000),
}
OFFSETS = [1, 3, 2, 3]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _round_normal(value, precision, bias):
    """Encode zero or a normal result by integer division, ties to even."""
    x = abs(F(value))
    if not x:
        return {"bits": 0, "value": F(0)}
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2) ** exponent:
        exponent -= 1
    hidden = 1 << (precision - 1)
    step = F(2) ** exponent / hidden
    significand, remainder = divmod(x, step)
    if 2 * remainder > step or (2 * remainder == step and significand % 2):
        significand += 1
    if significand == 2 * hidden:
        significand = hidden
        exponent += 1
        step *= 2
    _require(1 - bias <= exponent <= bias, "outside normal range")
    bits = (exponent + bias) * hidden + (significand - hidden)
    if value < 0:
        bits += (2 * bias + 2) * hidden
        step = -step
    return {"bits": bits, "value": significand * step}


def _naive(xs, precision, bias):
    def rnd(value):
        return _round_normal(value, precision, bias)

    total = squares = 0
    trace = []
    for x in xs:
        square = rnd(x * x)
        partial = rnd(total + x)
        energy = rnd(squares + square["value"])
        trace.append({"square": square, "sum": partial, "sum_squares": energy})
        total, squares = partial["value"], energy["value"]
    mean = rnd(total / len(xs))
    second = rnd(squares / len(xs))
    squared = rnd(mean["value"] ** 2)
    result = rnd(second["value"] - squared["value"])
    return {"trace": trace, "mean": mean, "mean_of_squares": second,
            "square_of_mean": squared, "variance": result}


def _stable(xs):
    n = len(xs)
    total = sum(xs)
    residuals = [n * x - total for x in xs]
    mean = m2 = F(0)
    states = []
    for k, x in enumerate(xs, 1):
        delta = x - mean
        mean += delta / k
        m2 += delta * (x - mean)
        states.append([mean, m2])
    return {"scaled_residuals": residuals, "mean_m2": states,
            "centred_variance": F(sum(r * r for r in residuals), n ** 3),
            "welford_variance": m2 / n}


def generate():
    theorem = {"offsets": OFFSETS.copy(), **_stable(OFFSETS)}
    cases = {}
    for name, (precision, bias, shift) in FORMATS.items():
        xs = [shift + d for d in OFFSETS]
        cases[name] = {"inputs": xs, "naive": _naive(xs, precision, bias),
                       "stable": _stable(xs)}
    return {"theorems": {"welford_centred_identity": theorem},
            "counterexamples": cases}


def _check_naive(xs, data, precision, bias):
    hidden = 1 << (precision - 1)
    sign = (2 * bias + 2) * hidden

    def decode(magnitude):
        exponent, fraction = divmod(magnitude, hidden)
        _require(0 < exponent <= 2 * bias, "non-normal bit pattern")
        return (1 + F(fraction, hidden)) * F(2) ** (exponent - bias)

    def check(record, exact):
        bits = record.get("bits")
        _require(type(bits) is int and 0 <= bits < 2 * sign, "bad word")
        magnitude = bits % sign
        y = decode(magnitude)
        signed = -y if bits >= sign else y
        _require((signed < 0) == (exact < 0), "wrong sign")
        _require(record == {"bits": bits, "value": signed}, "wrong decoding")
        # The two gaps can differ at a power of two.
        lo, hi = y + decode(magnitude - 1), y + decode(magnitude + 1)
        twice = 2 * abs(exact)
        _require(lo < twice < hi or (bits % 2 == 0 and twice in (lo, hi)),
                 "not nearest, ties to even")
        return signed

    _require(set(data) == {"trace", "mean", "mean_of_squares",
                           "square_of_mean", "variance"}, "naive fields")
    total = energy = 0
    for x, row in zip(xs, data["trace"], strict=True):
        _require(set(row) == {"sum", "square", "sum_squares"}, "trace fields")
        total = check(row["sum"], total + x)
        energy = check(row["sum_squares"], energy + check(row["square"], x * x))
    mean = check(data["mean"], F(total, len(xs)))
    second = check(data["mean_of_squares"], F(energy, len(xs)))
    squared = check(data["square_of_mean"], mean * mean)
    _require(check(data["variance"], second - squared) == -8, "loss of witness")


def _check_stable(xs, data, precision, bias):
    def exact(*values):
        for value in values:
            if not value:
                continue
            x = abs(F(value))
            _require(F(2) ** (1 - bias) <= x < F(2) ** (1 + bias), "range")
            # A dyadic rational fits if the odd part of its numerator fits.
            a, b = x.numerator, x.denominator
            _require(b & (b - 1) == 0 and (a // (a & -a)).bit_length() <= precision,
                     "rounding needed in a stable calculation")

    # Independently reconstruct each prefix from the pairwise differences.
    # Appending x moves the old mean m by (x-m)/k. The old residuals sum to
    # zero, so the increase in M2 is (k-1)(x-m)^2/k = (x-m)(x-new_mean).
    states = []
    previous = old_m2 = F(0)
    for k, x in enumerate(xs, 1):
        prefix = xs[:k]
        mean = F(sum(prefix), k)
        m2 = F(sum((a - b) ** 2 for a, b in combinations(prefix, 2)), k)
        delta = x - previous
        term = delta * (x - mean)
        _require(previous + delta / k == mean and old_m2 + term == m2,
                 "Welford recurrence")
        exact(x, sum(prefix), delta, delta / k, mean, x - mean, term, m2)
        states.append([mean, m2])
        previous, old_m2 = mean, m2

    n = len(xs)
    centred = F(0)
    residuals = []
    for x in xs:
        r = x - mean
        residuals.append(n * r)
        centred += r * r
        exact(r, r * r, centred)
    exact(centred / n)
    _require(centred == m2 and centred / n == F(11, 16), "exact variance")
    _require(data == {"scaled_residuals": residuals, "mean_m2": states,
                      "centred_variance": centred / n, "welford_variance": m2 / n},
             "stable trace")


def verify(data):
    _require(set(data) == {"theorems", "counterexamples"}, "sections")
    _require(set(data["theorems"]) == {"welford_centred_identity"}, "theorem")
    theorem = data["theorems"]["welford_centred_identity"].copy()
    _require(theorem.pop("offsets", None) == OFFSETS, "offsets")
    _check_stable(OFFSETS, theorem, 11, 15)
    cases = data["counterexamples"]
    _require(cases.keys() == FORMATS.keys(), "formats")
    for name, (precision, bias, shift) in FORMATS.items():
        case = cases[name]
        _require(set(case) == {"inputs", "naive", "stable"}, "witness fields")
        xs = [shift + d for d in OFFSETS]
        _require(case["inputs"] == xs, "shifted inputs")
        _check_naive(xs, case["naive"], precision, bias)
        _check_stable(xs, case["stable"], precision, bias)
