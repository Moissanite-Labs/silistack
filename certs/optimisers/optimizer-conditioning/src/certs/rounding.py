"""Reproducible round-to-nearest, ties-to-even contrasts in the normal range."""

from fractions import Fraction as Q
from pathlib import Path
import sys
from typing import NamedTuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certs.kronecker import certify, identity, inverse, kron, matmul, matrix
from certs.polar import CUBIC

EDGE = Q(4330127, 2500000)
SMALL = Q(1, 65536)


def rounded(x: Q, precision: int) -> Q:
    """Round an exact number to 8 or 24 significant bits, including the hidden bit."""
    if type(x) not in (int, Q) or precision not in (8, 24) or type(precision) is not int:
        raise TypeError("expected a rational and precision 8 or 24")
    if not x:
        return Q(0)
    exponent = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Q(2)**exponent:
        exponent -= 1
    unit = Q(2)**(exponent + 1 - precision)
    result = round(x / unit) * unit
    if not Q(2)**-126 <= abs(result) < Q(2)**128:
        raise ValueError("only normal finite nonzero results supported")
    return result


class Drift(NamedTuple):
    initial: Q
    first: Q
    final: Q
    small_final: Q
    gram_error: Q
    orientation_error: Q
    rotation_error: Q


def polar_drift(precision: int) -> Drift:
    """Diagonal input near the positive branch boundary and a rounded rotation."""
    def fl(x):
        return rounded(x, precision)

    def step(s):
        return fl(s * fl(3 - fl(s*s)) / 2)

    if not (0 < SMALL < EDGE and EDGE**2 < 3 and 0 < CUBIC(EDGE) < 1):
        raise ArithmeticError("exact inputs must converge to the positive branch")
    x, y = fl(EDGE), fl(SMALL)
    initial, first = x, step(x)
    for _ in range(60):
        x, y = step(x), step(y)
    if (step(x), step(y)) != (x, y):
        raise ArithmeticError("rounded diagonal has not stabilized")
    # Also test a matrix whose computed Gram matrix is exactly I.
    a, b = fl(Q(3, 5)), fl(Q(4, 5))
    gram = fl(fl(a*a) + fl(b*b))
    residual = abs(a*a + b*b - 1)
    if gram != 1 or not residual:
        raise ArithmeticError("rotation must conceal a nonzero Gram defect")
    return Drift(initial, first, x, y, max(abs(x*x-1), abs(y*y-1)),
                 max(abs(x-1), abs(y-1)), residual)


def inverse_drift(precision: int, multiplier: int) -> tuple[Q, Q, Q | None]:
    """Change only the input precision. Subsequent inverse and residual are exact."""
    if type(multiplier) is not int or multiplier not in (1, 3):
        raise ValueError("expected either quarter-ulp or three-quarter-ulp input")
    delta = Q(multiplier, 2**(precision + 1))
    left = matrix(((1, 1), (1, 1 + delta)))
    right = matrix(((2, 1), (1, 2)))
    proof = certify(left, right, identity(2))
    if proof.condition != 1:
        raise ArithmeticError("exact inverse did not whiten")
    stored = matrix(tuple(rounded(x, precision) for x in row) for row in left)
    det = stored[1][1] - 1
    if not det:
        if stored[0] != stored[1]:
            raise ArithmeticError("expected a singular factor")
        return delta, det, None
    product = matmul(kron(inverse(stored), inverse(right)), kron(left, right))
    ratio = delta / det
    target = kron(((1, 1-ratio), (0, ratio)), identity(2))
    if product != target or ratio == 1:
        raise ArithmeticError("incorrect rounded inverse action")
    return delta, det, ratio


def records() -> list[tuple[int, ...]]:
    rows = []
    for precision in (8, 24):
        drift = polar_drift(precision)
        rows.append((14, precision, *(x for q in drift for x in q.as_integer_ratio())))
        for multiplier in (1, 3):
            delta, det, ratio = inverse_drift(precision, multiplier)
            rows.append((15, precision, multiplier, *delta.as_integer_ratio(),
                         *det.as_integer_ratio(), *(ratio.as_integer_ratio()
                                                  if ratio is not None else (0, 0))))
    return rows
