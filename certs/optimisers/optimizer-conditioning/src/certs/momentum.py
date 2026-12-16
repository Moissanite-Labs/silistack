"""Quadratic spectral radii, a Nesterov energy identity and a nonlinear cycle."""

from fractions import Fraction as Q
from math import isqrt
from typing import NamedTuple

Scalar = int | Q


def _exact(value: Scalar) -> Q:
    if type(value) not in (int, Q):
        raise TypeError("expected an integer or a rational")
    return Q(value)


def _parameters(m: Scalar, upper: Scalar) -> tuple[Q, Q, Q]:
    m, upper = _exact(m), _exact(upper)
    if not 0 < m <= upper:
        raise ValueError("require 0 < m <= L")
    ratio = m / upper
    t = Q(isqrt(ratio.numerator), isqrt(ratio.denominator))
    if t * t != ratio:
        raise ValueError("sqrt(m/L) must be rational")
    return m, upper, t


class Rates(NamedTuple):
    gd_alpha: Q
    gd_radius: Q
    hb_alpha: Q
    hb_beta: Q
    hb_radius: Q


def quadratic_rates(m: Scalar, upper: Scalar) -> Rates:
    """Certify the two endpoint polynomials and the minimax lower bounds.

    For any candidate radius r<1, evaluating a monic degree-d mode polynomial
    at 1 gives alpha*lambda between (1-r)^d and (1+r)^d by factoring into
    roots. Thus L/m <= ((1+r)/(1-r))^d. Both tunings attain equality.
    """
    m, upper, t = _parameters(m, upper)
    gd = (upper - m) / (upper + m)
    hb = (1 - t) / (1 + t)
    result = Rates(2 / (upper + m), gd, 4 / (upper * (1 + t)**2), hb**2, hb)
    for curvature, sign in ((m, 1), (upper, -1)):
        # Both traces are affine. The heavy-ball determinant is constant,
        # so the discriminant is nonpositive on the entire interval.
        if 1 - result.gd_alpha * curvature != sign * gd:
            raise ArithmeticError("gradient descent endpoint mismatch")
        trace = 1 + result.hb_beta - result.hb_alpha * curvature
        if trace != 2 * sign * hb or trace**2 != 4 * result.hb_beta:
            raise ArithmeticError("heavy-ball endpoint mismatch")
    for degree, radius in enumerate((gd, hb), start=1):
        if not 0 <= radius < 1 or upper * (1-radius)**degree != m * (1+radius)**degree:
            raise ArithmeticError("minimax condition failed")
    return result


def gd_divergence(upper: Scalar, alpha: Scalar) -> Q:
    """Return the unstable multiplier on f(x) = L*x^2/2."""
    upper, alpha = _exact(upper), _exact(alpha)
    if upper <= 0 or alpha <= 2 / upper:
        raise ValueError("need L > 0 and alpha > 2/L")
    factor = 1 - alpha * upper
    if factor >= -1:
        raise ArithmeticError("no strict divergence")
    return factor


class Nesterov(NamedTuple):
    t: Q
    rho: Q
    beta: Q
    slack: Q


def _check_energy(m: Q, upper: Q, params: Nesterov) -> None:
    """Check all coefficients of rho*V - V' as a sum of nonnegative terms.

    Translate the optimum and its value to zero. V = f(x) + m*z^2/2.
    Write g = grad f(y). Convexity with curvature m gives D(a) >= 0.
    Smoothness at y gives H >= 0. Each quadratic term extends to vectors
    by summing over coordinates, with a single copy of each function value.
    """
    t, rho, beta, slack = params
    if not (0 <= rho < 1 and rho + t == 1 and slack >= 0):
        raise ArithmeticError("invalid energy multipliers")

    def residual(x: Q, z: Q, g: Q, fx: Q, fy: Q, fn: Q) -> Q:
        y = (x + t*z) / (1 + t)
        xn = y - g / upper
        zn = rho*z + t*(y - g / m)
        if (xn + t*zn) / (1 + t) != xn + beta*(xn-x):
            raise ArithmeticError("extrapolation mismatch")
        dx = fx - fy - g*(x-y) - m*(x-y)**2 / 2
        dstar = -fy + g*y - m*y**2 / 2
        smooth = fy - fn - g**2 / (2*upper)
        drop = rho*(fx + m*z**2 / 2) - (fn + m*zn**2 / 2)
        return drop - rho*dx - t*dstar - smooth - slack*(x-z)**2

    # The residual is homogeneous quadratic in (x,z,g) plus a linear
    # function of (fx,fy,fn). Unit vectors and pair sums recover every
    # coefficient by polarization. No finite-grid approximation is used.
    basis = [tuple(Q(i == j) for j in range(6)) for i in range(6)]
    pair_sums = [tuple(a+b for a, b in zip(basis[i], basis[j]))
                 for i in range(3) for j in range(i)]
    if any(residual(*vector) for vector in basis + pair_sums):
        raise ArithmeticError("Nesterov energy identity failed")


def nesterov(m: Scalar, upper: Scalar) -> Nesterov:
    """Return the classical strongly convex tuning with step size 1/L."""
    m, upper, t = _parameters(m, upper)
    rho = 1 - t
    params = Nesterov(t, rho, rho / (1+t), m*rho*t / (2*(1+t)))
    _check_energy(m, upper, params)
    return params


# Each triple gives (curvature, linear term, constant). See Lessard,
# Recht and Packard, arXiv:1408.3595, Eq. (4.11) and Appendix B.
_PIECES = ((25, 0, 0), (1, 24, -12), (25, -24, 36))


def _evaluate(piece: tuple[int, int, int], x: Q) -> tuple[Q, Q]:
    h, b, c = piece
    return h*x*x / 2 + b*x + c, h*x + b


def lrp(x: Scalar) -> tuple[Q, Q]:
    """Return the value and derivative of the piecewise quadratic."""
    x = _exact(x)
    return _evaluate(_PIECES[0 if x <= 1 else 1 if x < 2 else 2], x)


def _check_attraction(cycle: tuple[Q, ...], rates: Rates) -> None:
    """Certify a zero-velocity start that approaches the exact 3-cycle."""
    previous = current = Q(33, 10)
    for _ in range(9):
        gradient = lrp(current)[1]
        previous, current = current, (
            current - rates.hb_alpha*gradient + rates.hb_beta*(current-previous)
        )
    # At k=9 let e=x_k-p, d=e+(2/3)*(x_{k-1}-r). Staying in the
    # outer pieces gives e'=-2/3*(e+d), d'=-2/3*d. The weighted norm
    # |e|+3|d| contracts by at most 8/9, so no branch can change.
    p, q, r = cycle
    a = rates.hb_radius
    if 1 + rates.hb_beta - rates.hb_alpha*25 != -2*a or rates.hb_beta != a*a:
        raise ArithmeticError("unexpected error recurrence")
    e = current - p
    d = e + a*(previous-r)
    distance = min(1-p, 1-q, r-2)
    if not (abs(e) + 3*abs(d) < distance and 4*a/3 < 1):
        raise ArithmeticError("cycle attraction region missed")


def heavy_ball_cycle() -> tuple[Q, ...]:
    """Prove a period-three orbit from (previous, current) = (r, p)."""
    for i, knot in enumerate((Q(1), Q(2))):
        if _evaluate(_PIECES[i], knot) != _evaluate(_PIECES[i+1], knot):
            raise ArithmeticError("objective or derivative is discontinuous")
    # Every secant slope of the continuous gradient is a convex
    # combination of the slopes on its pieces.
    if tuple(piece[0] for piece in _PIECES) != (25, 1, 25) or lrp(0) != (0, 0):
        raise ArithmeticError("incorrect curvature bounds or optimizer")
    rates = quadratic_rates(1, 25)
    cycle = tuple(Q(n, 1225) for n in (792, -2208, 2592))
    p, q, r = cycle
    if not q < 0 < p < 1 < 2 < r:
        raise ArithmeticError("wrong cycle branches")
    for i, x in enumerate(cycle):
        _, gradient = lrp(x)
        next_x = x - rates.hb_alpha*gradient + rates.hb_beta*(x-cycle[i-1])
        if gradient == 0 or next_x != cycle[(i+1) % 3]:
            raise ArithmeticError("cycle does not close")
    _check_attraction(cycle, rates)
    return cycle


def _pairs(*values: Q) -> tuple[int, ...]:
    return tuple(n for value in values for n in value.as_integer_ratio())


def records() -> list[tuple[int, ...]]:
    rows = []
    for u in range(1, 17):
        for v in range(u, 17):
            m, upper = u*u, v*v
            rows.append((30, m, upper, *_pairs(*quadratic_rates(m, upper))))
            rows.append((31, m, upper, *_pairs(*nesterov(m, upper))))
    cycle = heavy_ball_cycle()
    rows.append((32, *_pairs(*cycle, *(lrp(x)[1] for x in cycle))))
    for upper in (1, 4, 9, 16, 25, 64, 256):
        alpha = Q(3, upper)
        rows.append((33, upper, *_pairs(alpha, gd_divergence(upper, alpha))))
    return rows
