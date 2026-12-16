"""Reproducible low-precision counterexamples. No floating exponential is needed."""

import json
import math
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction as Q

TWO = Q(2)
FORMATS = {"bf16": 8, "binary32": 24}


def round_binary(value, precision):
    """Round a rational to p significant bits, ties to even, with gradual underflow.

    Both formats have unbiased normal exponents from -126 through 127.
    Finite results stay rational. The only floating result is signed infinity.
    """
    if (type(value) not in (int, Q) or type(precision) is not int
            or precision not in FORMATS.values()):
        raise ValueError("expected an exact input and precision 8 or 24")
    if value == 0:
        return Q(0)
    sign = -1 if value < 0 else 1
    x = abs(value)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < TWO ** exponent:
        exponent -= 1
    step = TWO ** (max(-126, exponent) + 1 - precision)
    magnitude = round(x / step) * step
    return sign * (math.inf if magnitude >= 2**128 else magnitude)


def _bf(value):
    result = round_binary(value, 8)
    if not isinstance(result, Q):
        raise OverflowError("bf16 drift example requires finite intermediates")
    return result


def _bf_scale(delta):
    # At -134 even a half-step rounds to zero. Avoid enormous powers.
    return Q(0) if delta <= -134 else _bf(TWO ** int(_bf(delta)))


def tiled_bf16(scores, values, width):
    """Scalar base-2 attention, rounding every operation, with a left fold of tiles."""
    if not scores or len(values) != len(scores) or type(width) is not int or width < 1:
        raise ValueError("expected aligned nonempty sequences and positive tile width")
    if any(type(s) is not int or _bf(s) != s for s in scores):
        raise ValueError("scores must be bf16-representable integers")
    maximum = None
    total = numerator = Q(0)
    for start in range(0, len(scores), width):
        tile = scores[start:start + width]
        peak = max(tile)
        mass = moment = Q(0)
        for index, score in enumerate(tile, start):
            weight = _bf_scale(score - peak)
            mass = _bf(mass + weight)
            moment = _bf(moment + _bf(weight * _bf(values[index])))
        if maximum is None:
            maximum, total, numerator = peak, mass, moment
            continue
        new_max = max(maximum, peak)
        a = _bf_scale(maximum - new_max)
        b = _bf_scale(peak - new_max)
        total = _bf(_bf(total * a) + _bf(mass * b))
        numerator = _bf(_bf(numerator * a) + _bf(moment * b))
        maximum = new_max
    return _bf(numerator / total)


def _invalid_division(numerator, denominator):
    # Decimal exposes the IEEE invalid flag and supports disabling its trap.
    # Only the special cases 0/0 and infinity/infinity use this context.
    with localcontext() as context:
        context.traps[InvalidOperation] = False
        context.clear_flags()
        quotient = numerator / denominator
        if not context.flags[InvalidOperation] or not quotient.is_qnan():
            raise ArithmeticError("expected invalid operation and quiet NaN")
    return str(quotient)


def _overflow():
    # The first three terms of the series for e give a strict lower bound.
    scores = (100, 100)
    lower_bound = Q(5, 2) ** min(scores)
    values = (1, 3)
    result = {"logits": list(scores), "values": list(values)}
    for name, precision in FORMATS.items():
        weight = round_binary(lower_bound, precision)
        if weight != math.inf:
            raise ArithmeticError("bound did not prove overflow")
        inf = Decimal.from_float(weight)
        result[name] = _invalid_division(inf, inf + inf)
    # Both shifted logits are zero, hence exp(s - m) = 1 exactly.
    if any(s - max(scores) for s in scores):
        raise ArithmeticError("expected equal scores")
    result["shifted_output"] = str(Q(sum(values), len(values)))
    return result


def _underflow():
    tiny = TWO ** -151
    result = {"base2_logits": [0, -151], "values": [0, 1],
              "exact_output": str(tiny / (1 + tiny))}
    for name, precision in FORMATS.items():
        weight = round_binary(tiny, precision)
        if weight != 0:
            raise ArithmeticError("expected a lost positive weight")
        result[name] = str(weight / (1 + weight))
    return result


def causal_mean(query, keys, values):
    """Equal-logit causal attention with an explicit empty-row guard."""
    visible = [v for k, v in zip(keys, values, strict=True) if k <= query]
    if not visible:
        raise ValueError("no visible key")
    return Q(sum(visible), len(visible))


def _empty_row():
    keys, values, query = (1, 2), (3, 7), 0
    weights = [int(k <= query) for k in keys]
    numerator = sum(v * w for v, w in zip(values, weights, strict=True))
    quotient = _invalid_division(Decimal(numerator), Decimal(sum(weights)))
    try:
        causal_mean(query, keys, values)
    except ValueError as exc:
        return {"query": query, "keys": list(keys), "values": list(values),
                "unguarded": quotient, "guarded": str(exc)}
    raise ArithmeticError("empty row accepted")


def _drift():
    scores = [0] * 16 + [1] * 16
    values = [Q(1)] + [Q(1, 512)] * 31
    weights = [TWO ** s for s in scores]
    exact = sum(w * v for w, v in zip(weights, values, strict=True)) / sum(weights)
    outputs = {str(b): tiled_bf16(scores, values, b) for b in (4, 16)}
    errors = {b: abs(y / exact - 1) for b, y in outputs.items()}
    threshold = Q(1, 100)
    if not errors["4"] < threshold < errors["16"]:
        raise ArithmeticError("tile errors failed to straddle one percent")
    return {"base2_logits": scores, "values": list(map(str, values)),
            "exact_output": str(exact), "relative_threshold": str(threshold),
            "bf16_outputs": {k: str(v) for k, v in outputs.items()},
            "relative_errors": {k: str(v) for k, v in errors.items()}}


def _forgery():
    # Scores (0, 1, 2) in base 2 give probabilities (1, 2, 4)/7.
    probabilities = (Q(1, 7), Q(2, 7), Q(4, 7))
    values = [[1, -2], [0, 3], [4, 1]]
    upstream = [2, -1]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    output = [dot(probabilities, column) for column in zip(*values, strict=True)]
    correction = dot(upstream, output)
    dp = [dot(upstream, v) for v in values]
    ds = [p * (g - correction) for p, g in zip(probabilities, dp, strict=True)]
    forged = ds.copy()
    forged[0] += Q(1, 49)
    if dot(probabilities, dp) != correction or sum(ds) != 0 or sum(forged) == 0:
        raise ArithmeticError("gradient witness failed")
    return {"base2_logits": [0, 1, 2], "values": values, "dO": upstream,
            "D": str(correction), "dS": list(map(str, ds)), "sum": str(sum(ds)),
            "forged_dS": list(map(str, forged)), "forged_sum": str(sum(forged))}


def witnesses():
    """Return verified witnesses with rationals and exceptional values as strings."""
    return {"overflow": _overflow(), "underflow": _underflow(),
            "empty_causal": _empty_row(), "tile_drift": _drift(),
            "backward": _forgery()}


if __name__ == "__main__":
    print(json.dumps(witnesses(), sort_keys=True, indent=2))
