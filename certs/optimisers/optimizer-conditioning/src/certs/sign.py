"""Exact one-step descent certificates for SignSGD and Lion without decay."""

from fractions import Fraction as Q
from typing import NamedTuple


Scalar = int | Q
Vector = tuple[Q, ...]


def _exact(value: Scalar) -> Q:
    if type(value) not in (int, Q):
        raise TypeError("expected an integer or a rational")
    return Q(value)


class Step(NamedTuple):
    direction: tuple[int, ...]
    momentum: Vector
    error: Q
    gain: Q
    lower_bound: Q


def descent(
    diagonal: tuple[Scalar, ...],
    point: tuple[Scalar, ...],
    momentum: tuple[Scalar, ...],
    eta: Scalar,
    beta1: Scalar = Q(0),
    beta2: Scalar = Q(0),
    estimate: tuple[Scalar, ...] | None = None,
) -> Step:
    """Certify a sign step on f(x) = sum(h_i*x_i^2)/2.

    The estimate defaults to the true gradient g. The search direction is
    d = sign(beta1*m + (1-beta1)*estimate), with sign(0) = 0. Momentum
    uses beta2. For any L-smooth objective the guaranteed decrease is

        eta*(||g||_1 - error) - L*eta^2*||d||_2^2/2,

    where error = ||g||_1 - g.d charges twice the absolute gradient on
    flipped signs and once on abstentions. Only a positive lower bound
    guarantees strict descent. Here the true decrease is also evaluated.
    """
    h = tuple(map(_exact, diagonal))
    x = tuple(map(_exact, point))
    m = tuple(map(_exact, momentum))
    eta, beta1, beta2 = map(_exact, (eta, beta1, beta2))
    if not h or min(h) <= 0 or len(h) != len(x) or len(m) != len(x):
        raise ValueError("require matching nonempty vectors and positive curvature")
    if eta <= 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError("require eta > 0 and betas in [0,1)")
    gradient = tuple(a*b for a, b in zip(h, x))
    sample = gradient if estimate is None else tuple(map(_exact, estimate))
    if len(sample) != len(x):
        raise ValueError("gradient estimate has the wrong dimension")

    def mix(beta: Q) -> Vector:
        return tuple(beta*a + (1-beta)*b for a, b in zip(m, sample))

    blend = mix(beta1)
    direction = tuple((b > 0) - (b < 0) for b in blend)
    updated = tuple(a - eta*d for a, d in zip(x, direction))
    norm = sum(map(abs, gradient))
    error = sum(abs(g) - g*d for g, d in zip(gradient, direction))
    # For each coordinate, g*sign(b) >= |g| - 2*|g-b| by triangle
    # inequality and b*sign(b) = |b|, even if b vanishes.
    if not 0 <= error <= 2*sum(abs(g-b) for g, b in zip(gradient, blend)):
        raise ArithmeticError("misalignment bound failed")
    upper = max(h)
    bound = eta*(norm-error) - upper*eta**2*sum(d*d for d in direction) / 2

    def value(vector: Vector) -> Q:
        return sum(a*b*b for a, b in zip(h, vector)) / 2

    gain = value(x) - value(updated)
    slack = eta**2*sum((upper-a)*d*d for a, d in zip(h, direction)) / 2
    if gain < bound or gain - bound != slack:
        raise ArithmeticError("smooth descent identity failed")
    return Step(direction, mix(beta2), error, gain, bound)


def _integer(value: Q) -> int:
    if value.denominator != 1:
        raise ArithmeticError("inexact record scaling")
    return value.numerator


def records() -> list[tuple[int, ...]]:
    rows = []
    for b in (0, 3):
        for x in ((1, -2, 0), (0, 0, 0), (3, 3, -1), (-1, 1, 1), (8, -4, 2)):
            for m in ((0, 0, 0), (3, -2, 1), (-1, 2, -4), (-8, 8, -8), (8, -8, 8)):
                step = descent((1, 2, 4), x, m, Q(1, 8), Q(b, 4), Q(7, 8))
                scaled = (*[8*r for r in step.momentum], step.error,
                          128*step.gain, 128*step.lower_bound)
                rows.append((40, b, *x, *m, *step.direction, *map(_integer, scaled)))
    return rows
