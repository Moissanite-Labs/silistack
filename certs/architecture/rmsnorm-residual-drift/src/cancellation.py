"""Exact replay of two low-precision textbook variance failures."""

from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction as Q


def _rounded(x, precision):
    """Round a rational to a normal binary number, ties to even.

    Both formats here have eight exponent bits. This small simulator only
    accepts zero and values in the normal range used by these witnesses.
    """
    if not x:
        return Q(0)
    exponent = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Q(2) ** exponent:
        exponent -= 1
    if not -126 <= exponent <= 127:
        raise ValueError("operand outside the normal range")
    unit = Q(2) ** (exponent + 1 - precision)
    result = round(x / unit) * unit
    if abs(result) >= 2**128:
        raise ValueError("rounded value outside the normal range")
    return result


def _moments(xs, rnd):
    """Sequential sum and sum of squares. No fused operations."""
    total = squares = Q(0)
    for x in xs:
        total = rnd(total + x)
        squares = rnd(squares + rnd(x * x))
    mean = rnd(total / len(xs))
    second = rnd(squares / len(xs))
    mean_square = rnd(mean * mean)
    return mean, second, mean_square, rnd(second - mean_square)


def _welford(xs):
    mean = m2 = Q(0)
    for n, x in enumerate(xs, 1):
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return m2 / len(xs)


def _witness(name, precision):
    def rnd(x):
        return _rounded(x, precision)

    center, delta = Q(10000), Q(1, 100)
    xs = [center + delta] * 7 + [center - delta] * 7
    exact = sum((x - center) ** 2 for x in xs) / len(xs)
    online = _welford(xs)
    if sum(xs) != len(xs) * center or online != exact or exact != delta**2:
        raise ValueError("unexpected reference variance")

    stored = [rnd(x) for x in xs]
    mean, second, mean_square, naive = _moments(stored, rnd)
    shifted = [rnd(x - stored[0]) for x in stored]
    stable = _moments(shifted, rnd)[-1]
    if stable != _welford(stored) or naive >= 0:
        raise ValueError("cancellation or shifted variance check failed")

    # The sign is enough to trigger invalid square root in either format.
    # Use nontrapping arithmetic so the result can be inspected directly.
    with localcontext() as context:
        context.traps[InvalidOperation] = False
        context.clear_flags()
        root = (Decimal(naive.numerator) / Decimal(naive.denominator)).sqrt()
        if not context.flags[InvalidOperation] or not root.is_qnan():
            raise ValueError("expected invalid square root and a quiet NaN")

    return {
        "id": "cancellation-" + name,
        "kind": "cancellation",
        "format": name,
        "count_per_value": 7,
        "first": str(xs[0]),
        "second": str(xs[-1]),
        "exact_mean": str(center),
        "exact_variance": str(exact),
        "welford_variance": str(online),
        "stored_first": str(stored[0]),
        "stored_second": str(stored[-1]),
        "rounded_mean": str(mean),
        "second_moment": str(second),
        "square_of_mean": str(mean_square),
        "naive_variance": str(naive),
        "naive_sqrt": str(root),
        "shifted_variance": str(stable),
    }


def records():
    """Build both records from the same ordered rational inputs."""
    return [_witness("binary32", 24), _witness("bfloat16", 8)]


def verify(record):
    """Replay each operation and compare all fields and JSON types."""
    if type(record) is not dict:
        raise ValueError("expected an object")
    for expected in records():
        if record.keys() == expected.keys() and all(
            type(record[k]) is type(v) and record[k] == v for k, v in expected.items()
        ):
            return
    raise ValueError("invalid cancellation witness")
