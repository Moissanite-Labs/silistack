"""Reproduce rounded Cholesky and inverse-column failures over exact rationals."""

import sys
from fractions import Fraction
from math import isqrt
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from exact import gram, loss, matvec, obs


def rounded(value, precision, *, sqrt=False):
    """Nearest finite binary32 or bfloat16 value, ties to even.

    Both formats have minimum normal exponent -126 and maximum exponent
    127. Subnormals share the minimum normal spacing. Signed zero collapses
    to zero. An operation that would produce infinity raises OverflowError.
    For square roots the input is the radicand, with no host float step.
    """
    if type(precision) is not int or precision not in (8, 24):
        raise ValueError("expected 8 or 24 significand bits")
    if type(value) not in (int, Fraction):
        raise ValueError("expected an exact rational")
    if not value:
        return Fraction(0)
    if value < 0:
        if sqrt:
            raise ValueError("negative square root")
        return -rounded(-value, precision)

    value = Fraction(value)
    e = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** e:
        e -= 1
    if sqrt:
        e //= 2
    step = Fraction(2) ** (max(e, -126) - precision + 1)
    scaled = value / (step * step if sqrt else step)
    low = scaled.numerator // scaled.denominator
    if sqrt:
        low = isqrt(low)
    midpoint = Fraction(2 * low + 1, 2)
    if sqrt:
        midpoint *= midpoint
    if scaled > midpoint or (scaled == midpoint and low % 2):
        low += 1
    result = low * step
    if result >= 2**128:
        raise OverflowError("rounded result exceeds finite range")
    return result


def _cholesky_column(h, q, precision):
    """Round H once, then round each elementary operation without fusion."""
    def rn(x):
        return rounded(x, precision)

    a = tuple(tuple(map(rn, row)) for row in h)
    n = len(a)
    lower = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            r = a[i][j]
            for k in range(j):
                r = rn(r - rn(lower[i][k] * lower[j][k]))
            if i == j:
                if r <= 0:
                    raise ValueError("nonpositive rounded pivot")
                lower[i][j] = rounded(r, precision, sqrt=True)
            else:
                lower[i][j] = rn(r / lower[j][j])

    # Solve L y = e_q and L^T z = y, one column of the rounded inverse.
    y = []
    for i in range(n):
        r = int(i == q)
        for j in range(i):
            r = rn(r - rn(lower[i][j] * y[j]))
        y.append(rn(r / lower[i][i]))
    z = [Fraction(0)] * n
    for i in reversed(range(n)):
        r = y[i]
        for j in range(i + 1, n):
            r = rn(r - rn(lower[j][i] * z[j]))
        z[i] = rn(r / lower[i][i])
    return a, tuple(map(tuple, lower)), tuple(z)


def witness(precision):
    """Return a finite, feasible OBS update with worse loss than zeroing.

    In X, the first two columns are nearly parallel. In exact arithmetic
    the second Cholesky pivot squared is t^2 = (9/2) u. A tie in the
    off-diagonal Gram entry helps shrink it to 2 u after rounding.
    """
    if type(precision) is not int or precision not in (8, 24):
        raise ValueError("expected 8 or 24 significand bits")
    u = Fraction(2) ** (1 - precision)
    t = Fraction(3, 2 ** (precision // 2))
    x = ((3, Fraction(7, 4) + 2 * u, 0), (0, t, 1), (0, 0, 2))
    w = (2, 2, 1)
    q = 2
    h = gram(x)
    optimum = obs(h, w, (q,))
    a, lower, column = _cholesky_column(h, q, precision)
    delta = tuple(rounded(-w[q] * v / column[q], precision) for v in column)
    kkt = matvec(h, delta)[:q]
    actual = loss(h, delta)
    if delta[q] != -w[q] or not any(kkt) or not actual > optimum.naive > optimum.loss:
        raise ArithmeticError("expected a feasible, strictly worse update")
    return {
        "precision": precision,
        "x": x,
        "w": w,
        "pruned": (q,),
        "h": h,
        "rounded_h": a,
        "cholesky": lower,
        "inverse_column": column,
        "rounded_delta": delta,
        "kkt": kkt,
        "loss": actual,
        "naive_loss": optimum.naive,
        "optimal_loss": optimum.loss,
    }


if __name__ == "__main__":
    for bits in (8, 24):
        case = witness(bits)
        print(f"p={bits} rounded={case['loss']} naive={case['naive_loss']} optimal={case['optimal_loss']}")
