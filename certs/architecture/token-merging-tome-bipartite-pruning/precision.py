"""A single top-one reversal in two binary formats, computed in rationals."""

from fractions import Fraction


# Every component is exactly representable in both formats.
_COORDINATES = ((54, 59), (33, 47), (32, 61))


def _round(value, precision):
    """Return the nearest normal dyadic and its unsigned interchange bits."""
    bias = {11: 15, 24: 127}[precision]
    if value <= 0:
        raise ValueError("expected positive intermediate")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    unit = Fraction(2) ** (exponent + 1 - precision)
    # Fraction.__round__ resolves a midpoint towards the even integer.
    significand = round(value / unit)
    encoded = ((exponent + bias - 1) << (precision - 1)) + significand
    if not 1 <= encoded >> (precision - 1) <= 2 * bias:
        raise ValueError("outside the normal range")
    return unit * significand, encoded


def _rounded_edge(x, y, precision):
    def rnd(q):
        return _round(q, precision)[0]

    def dot(a, b):
        return rnd(sum(rnd(u * v) for u, v in zip(a, b)))

    inner = dot(x, y)
    numerator = rnd(inner * inner)
    denominator = rnd(dot(x, x) * dot(y, y))
    score, bits = _round(numerator / denominator, precision)
    return {
        "dot": str(inner), "numerator": str(numerator),
        "denominator": str(denominator), "score": str(score), "bits": bits,
    }


def _witness():
    vectors = [[Fraction(c, 8) for c in pair] for pair in _COORDINATES]
    a, target, b = vectors

    def exact(x, y):
        dot = sum(u * v for u, v in zip(x, y))
        return dot**2 / (sum(u**2 for u in x) * sum(v**2 for v in y))

    scores = [exact(x, target) for x in (a, b)]
    if scores[0] <= scores[1]:
        raise ValueError("missing exact preference")
    record = [c for pair in _COORDINATES for c in pair]
    for q in scores:
        record.extend((q.numerator, q.denominator))
    result = {
        "vectors": [[str(c) for c in x] for x in vectors],
        "r": 1,
        "edges": [[0, 1], [2, 1]],
        "rounding": "nearest, ties to even after each product, sum and division",
        "exact": {"scores": list(map(str, scores)), "selected": [0, 1]},
    }
    for name, precision in (("binary16", 11), ("binary32", 24)):
        trace = [_rounded_edge(x, target, precision) for x in (a, b)]
        if Fraction(trace[0]["score"]) >= Fraction(trace[1]["score"]):
            raise ValueError("missing strict reversal in " + name)
        final_only = [_round(q, precision)[1] for q in scores]
        if final_only[0] != final_only[1]:
            raise ValueError("expected tie if rounding only at the end")
        result[name] = {"trace": trace, "selected": [2, 1], "final_only_bits": final_only}
        record.extend(edge["bits"] for edge in trace)
    record.extend(result[key]["selected"][0] for key in ("exact", "binary16", "binary32"))
    return result, tuple(record)


def certify():
    return _witness()[0]


def precision_rows():
    return [_witness()[1]]


def score_rows(count):
    """Raw integer score terms and interchange bits, starting with the reversal."""
    a, target, b = _COORDINATES
    for index in range(count):
        if index < 2:
            x, y = (a, b)[index], target
        else:
            code = (index - 2) * 65537
            i, j, k, l = (8 + (code // 57**m) % 57 for m in range(4))
            x, y = (i, j), (k, l)
        u, v = ([Fraction(t, 8) for t in row] for row in (x, y))
        dot = sum(i*j for i, j in zip(x, y))
        den = sum(i*i for i in x) * sum(j*j for j in y)
        yield (*x, *y, dot**2, den, _rounded_edge(u, v, 11)["bits"],
               _rounded_edge(u, v, 24)["bits"])
