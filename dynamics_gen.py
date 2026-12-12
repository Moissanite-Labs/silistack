"""Construct residual factors, rational trajectories and enclosures."""

from fractions import Fraction as Q


def residual(coeff, order):
    # Divide 1 - z h(z)^2 repeatedly by (1-z), in ascending powers.
    a = [Q(1)] + [Q(0)] * (2 * len(coeff) - 1)
    for i, x in enumerate(coeff):
        for j, y in enumerate(coeff):
            a[i+j+1] -= x*y
    for _ in range(order):
        for k in range(1, len(a)):
            a[k] += a[k-1]
        if a.pop() != 0:
            raise ValueError("nonzero remainder")
    return dict(test="residual", order=order, coeff=coeff, factor=a)


def orbit(name, coeff, x, steps):
    a, b, c = coeff
    trace = []
    for k in range(steps + 1):
        trace.append([x, (1-x*x)**2])
        if k < steps:
            x *= a + x*x*(b + c*x*x)
    return dict(test=name, coeff=coeff, trace=trace)


def rows():
    cubic = [Q(3, 2), Q(-1, 2)]
    quintic = [Q(15, 8), Q(-5, 4), Q(3, 8)]
    steep = [Q("3.4445"), Q("-4.775"), Q("2.0315")]
    yield residual(cubic, 2)
    yield residual(quintic, 3)
    for x in [Q(0), Q(1, 3), Q(5, 3), Q(2), Q(5, 2)]:
        yield orbit("cubic", cubic + [Q(0)], x, 5)
    yield orbit("quintic", quintic, Q(2, 3), 4)
    yield orbit("steep", steep, Q(1), 4)
    yield orbit("period2", [Q(13, 4), Q(-575, 144), Q(625, 432)], Q(3, 5), 2)

    # Outward rounding after every step limits the growth of denominators.
    a, b, c = steep
    scale = 10**12
    lo = hi = Q(1)
    trace = [[lo, hi]]
    for _ in range(17):
        ends = [a*x + b*x**3 + c*x**5 for x in (lo, hi)]
        lo = Q(int(scale * min(ends)), scale)
        hi = Q(-(-scale * max(ends) // 1), scale)
        trace.append([lo, hi])
    boxes = [(6818, 6821), (11340, 11345), (7524, 7534), (10460, 10480)]
    yield dict(test="period4", trace=trace,
               boxes=[[Q(x, 10000), Q(y, 10000)] for x, y in boxes])

    for exponent in (1, 2, 4, 6, 8, 12, 16):
        r = 4**exponent
        t = Q(1, r)
        for _ in range(5):
            t = t * (3 - t)**2 / 4
        lower = 0
        while 4 * 9**lower < r * 4**lower:
            lower += 1
        yield dict(test="flat", rank=r, after5=t, steps_to_half_lower_bound=lower)
