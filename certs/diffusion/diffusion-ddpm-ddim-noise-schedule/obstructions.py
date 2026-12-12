"""Constructive counterexamples at the two endpoints and outside the DDIM domain."""

from fractions import Fraction as Q
import math
import struct


def check(condition, where):
    if not condition:
        raise ArithmeticError(where)


def leakage(b, mean):
    """One coordinate. The data law is N(mean,1), so the noisy variance is one."""
    check(0 < b < 1 and mean != 0, "leakage domain")
    # For x0 = x, 2 KL = b*(x²-1) - log(1-b).
    # Bound the positive series after the linear term by its first term
    # from below and a geometric tail with denominators replaced by 2 above.
    log_low, log_high = b + b**2/2, b + b**2/(2*(1-b))
    for x in (0, mean):
        linear = b*(x*x-1)
        lower, upper = (linear + log_low)/2, (linear + log_high)/2
        check(0 < lower < upper, "conditional terminal KL bounds")
        check(2*lower == b*x*x + b**2/2 and 2*upper == b*x*x + b**2/(2*(1-b)),
              "linear cancellation")
    # The shift c*mean may be irrational. Its square and the marginal KL are exact.
    shift2 = b*mean*mean
    check(shift2/2 > 0, "terminal marginal KL")
    # Exact reverse mean at y is mean + c*(y-c*mean). Average over N(0,1).
    inferred = mean*(1-b)
    check(inferred - mean == -b*mean != 0, "inference bias")


def terminal():
    # Short linear example with rational terminal gain, irrational noise amplitude.
    b = (1-Q(1, 2)) * (1-Q(49, 50))
    c, mu = Q(1, 10), Q(2)
    check(b == c*c == Q(1, 100) and c*mu == Q(1, 5), "nonzero terminal shift")
    leakage(b, mu)
    check((1-b)*mu == Q(99, 50), "biased mean")

    # Linear beta from 0.0001 to 0.02 inclusive, 1000 exact factors.
    product = Q(1)
    for i in range(1000):
        beta = Q(999 + 199*i, 999 * 10000)
        product *= 1-beta
    check(Q(40, 10**6) < product < Q(41, 10**6), "linear schedule")
    leakage(product, mu)

    # Only a boundary step (beta = 1) can erase the finite product here.
    c, s = Q(0), Q(1)
    check(product*(1-1) == c*c and c*mu == 0 and s*s == 1, "zero SNR")
    x, e = Q(-4, 7), Q(3, 5)
    y, v = c*x + s*e, c*e - s*x
    try:
        (y - s*e)/c
    except ZeroDivisionError:
        pass
    else:
        raise ArithmeticError("singular inversion accepted")
    check(y == e and c*y-s*v == -v == x, "velocity endpoint")
    delta = Q(5, 9)
    check(abs(c*y - s*(v+delta) - x) == abs(delta), "unit Lipschitz bound")
    check(c*(x+delta) + s*e == y, "nonidentifiability from terminal noise")


def circle(u):
    return (1-u*u)/(1+u*u), 2*u/(1+u*u)


def conditioning(n):
    # Clean limit. Evaluate the conditional score one noise SD above the mean.
    c, s = circle(Q(1, n))
    y = c + s
    score = -(y-c)/s**2
    wv = 1 + (c/s)**2
    check(score == -1/s and -score > Q(n, 2), "conditional score growth")
    check(wv == score**2 > Q(n*n, 4), "unbounded clean loss weight")
    check((s/c)**2 < 1, "clean noise inversion")
    # Terminal limit. Independent unit prediction errors at fixed observation.
    c, s = circle(1-Q(1, n))
    check(0 < c < Q(2, n) and Q(1, 2) < s < 1, "terminal approach")
    x, e = Q(7, 5), Q(-3)
    y, v = c*x + s*e, c*e - s*x
    noise_error = (y - s*(e+1))/c - x
    data_error = (y + 1 - s*e)/c - x
    vel_error = c*y-s*(v+1)-x
    check(noise_error**2 == (s/c)**2 > Q(n*n, 16), "noise error blowup")
    check(data_error**2 == 1/c**2 > Q(n*n, 4), "observation error blowup")
    check(vel_error == -s and 1 + (c/s)**2 == 1/s**2 < 4, "bounded velocity inverse")


def overshoot():
    cp, sp = circle(Q(1, 3))
    c, s = circle(Q(1, 2))
    beta = 1 - (c/cp)**2
    pv = beta*(sp/s)**2
    check(pv == Q(63, 256) < sp*sp and sp*sp - 4*pv < 0, "eta=2 overshoot")
    # In y=x/c and lambda=s/c coordinates, the deterministic step is linear
    # for fixed exact noise. Extrapolating past lambda=0 changes its sign.
    lam, previous = s/c, sp/cp
    x, e = Q(1), Q(2)
    y = x + lam*e
    check(y + (previous-lam)*e == (cp*x+sp*e)/cp, "deterministic step")
    extrapolated = lam + 3*(previous-lam)
    check(extrapolated < 0 and y + 3*(previous-lam)*e < x, "clean boundary crossed")


def binary32(q):
    """Read the represented rational exactly after a float32 store."""
    return Q.from_float(struct.unpack(">f", struct.pack(">f", float(q)))[0])


def cancellation():
    ulp = Q(1, 2**24)  # spacing immediately below 1
    for beta, steps in ((Q(1, 10**7), 2), (Q(1, 10**8), 0)):
        stored = binary32(beta)
        # Exact strict midpoint tests also exclude an intermediate rounding tie.
        check(abs(stored - beta) < beta / 2**24, "input rounding")
        check(abs(stored - steps*ulp) < ulp/2, "nearest predecessor")
        complement = binary32(1-stored)
        recovered = binary32(1-complement)
        check(recovered == steps*ulp != beta and 1 - (1-beta) == beta, "cancellation")
        if steps:
            check(recovered/beta - 1 == Q(12589, 65536), "relative error")
            check(0 < stored/recovered < 1, "biased data coefficient")
        else:
            check(recovered == 0 < stored, "zero posterior denominator")
            try:
                stored / recovered
            except ZeroDivisionError:
                pass
            else:
                raise ArithmeticError("undefined first data coefficient accepted")
        # This separate numerical diagnostic makes no exactness claim about libm.
        stable = -math.expm1(math.log1p(-float(stored)))
        check(binary32(stable) == stored, "stable complement")


if __name__ == "__main__":
    terminal()
    for power in range(2, 66):
        conditioning(2**power)
    overshoot()
    cancellation()
    print("PASS terminal leakage, singular inverses, score growth (64 scales), "
          "DDIM overshoot, binary32 complements 1e-7 -> 2^-23 and 1e-8 -> 0")
