"""Round each elementary operation to nearest, with even ties, on the test domain."""

from fractions import Fraction as Q
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ad


POINT = Q(1, 16)
POLYNOMIAL = ad.Graph(1, (
    ("mul", 0, 0), ("add", 0, 1), ("const", 16), ("add", 3, 2),
), (4,))


def rounded(value, bits):
    """Exact binary rounding on zero and finite normal numbers in our experiment."""
    value = Q(value)
    if bits not in (32, 64):
        raise ValueError("unknown format")
    if not value:
        return Q(0)
    precision, limit = (24, 127) if bits == 32 else (53, 1023)
    # Difference of bit lengths locates the exponent to within one.
    a, b = abs(value.numerator), value.denominator
    exponent = a.bit_length() - b.bit_length()
    if abs(value) < Q(2) ** exponent:
        exponent -= 1
    if not 1 - limit <= exponent <= limit:
        raise ValueError("outside normal range")
    ulp = Q(2) ** (exponent + 1 - precision)
    result = round(value / ulp) * ulp
    if abs(result) >= 1 << (limit + 1):
        raise ValueError("rounded overflow")
    return result


def experiment(bits, power):
    """Compare forward and symmetric slopes of 16 + (x + x²) at x = 1/16."""
    if type(power) is not int or not 1 <= power <= 16:
        raise ValueError("power outside experiment")

    def r(x):
        return rounded(x, bits)

    def f(x):
        return r(16 + r(x + r(x * x)))

    x, h = POINT, r(Q(1, 10 ** power))
    left, right = r(x - h), r(x + h)
    low, center, high = f(left), f(x), f(right)
    forward = r(r(high - center) / h)
    central = r(r(high - low) / r(2 * h))
    ((value,), (exact,)) = ad.jvp(POLYNOMIAL, (x,), (1,))
    if (center, exact) != (value, 1 + 2 * x):
        raise ArithmeticError("inconsistent derivative reference")
    if power == {32: 8, 64: 15}[bits]:
        if not (left < x < right and low == center == high and forward == central == 0):
            raise ArithmeticError("expected cancellation at distinct arguments")
    return {
        "kind": "difference", "id": f"binary{bits}/1e-{power}",
        "bits": bits, "power": power, "h": str(h), "x_minus": str(left),
        "x_plus": str(right), "f_minus": str(low), "f": str(center), "f_plus": str(high),
        "exact": str(exact), "forward": str(forward), "central": str(central),
        "forward_error": str(abs(forward - exact)), "central_error": str(abs(central - exact)),
    }


def records():
    for bits in (32, 64):
        for power in range(1, 17):
            yield experiment(bits, power)
