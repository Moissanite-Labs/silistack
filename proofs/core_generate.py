"""Construct exact rational witnesses by forward iteration."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt, prod


def root(x):
    r = Q(isqrt(x.numerator), isqrt(x.denominator))
    if r * r != x:
        raise ArithmeticError("non-square moment")
    return r


def ema(stream, beta, power):
    x = Q(0)
    for g in stream:
        x = beta*x + (1-beta)*g**power
    return x, x / (1-beta**len(stream))


def constant_streams():
    for c, (b1, b2), n in product(
        (Q(0), Q(-5, 7), Q(19, 2)),
        ((Q(0), Q(0)), (Q(1, 16), Q(1, 3)), (Q(9, 10), Q(999, 1000))),
        (1, 2, 3, 17, 128, 512),
    ):
        m, mc = ema([c]*n, b1, 1)
        v, vc = ema([c]*n, b2, 2)
        yield dict(kind="bias", c=c, beta1=b1, beta2=b2, t=n, m=m, v=v,
                   mhat=mc, vhat=vc, residual=[mc-c, vc-c*c])


def first_steps():
    for a, q, e in product((2, 11, 10**6), (Q(1, 7), Q(3)), (Q(0), Q(1, 8))):
        eta, lam = Q(1, 4), Q(1, 2)
        w, eps = q, e*q
        g = [a*q, q]
        reg = [x+lam*w for x in g]
        scale = [root(x*x) + eps for x in reg]
        direct = [w - eta*(x/(root(x*x)+eps) + lam*w) for x in g]
        coupled = [w - eta*x/s for x, s in zip(reg, scale)]
        frac = [eta*lam/s for s in scale]
        yield dict(kind="first", alpha=a, gradient=g, weight=w, eps=eps,
                   eta=eta, lam=lam, decay=1-eta*lam, adamw=direct, l2=coupled,
                   rates=frac, ratio=frac[1]/frac[0])


def scaled_histories():
    # Both gradients stay constant. Choose magnitudes on a rational conic
    # so that even the coupled second-step square roots are exact.
    for r in (150, 300, 750, 7500, 75000, 75000000):
        gradients = [(Q(u)-50-Q(3, u))/16 for u in (r, 75)]
        params = dict(kind="scale", r=r, g=gradients, alpha=gradients[0]/gradients[1])
        for name in ("plain", "adamw", "l2"):
            params[name] = []
            for g in gradients:
                stream = []
                w = Q(7)
                for _ in range(2):
                    stream.append(g+w/2 if name == "l2" else g)
                    m, mc = ema(stream, Q(2, 3), 1)
                    v, vc = ema(stream, Q(1, 3), 2)
                    w -= mc/root(vc) + (w/2 if name == "adamw" else 0)
                params[name].append([m, v, mc, root(vc), w])
        loss = [x[-1]-y[-1] for x, y in zip(params["plain"], params["l2"])]
        yield dict(params, shrink=loss, ratio=loss[1]/loss[0])


def paired_steps():
    lam = Q(2, 13)
    for digits in (2, 3, 4, 6, 9, 12, 18, 24):
        k = 10**digits
        r = Q(isqrt(39*k*k), k)
        large = (2*r-12)/(39-r*r)
        gradients = [large, Q(5, 7)]
        paths = {}
        for rule in ("plain", "l2", "adamw"):
            paths[rule] = []
            for g in gradients:
                w, stream, trace = Q(1), [], []
                for x in (-6*g-1, g):
                    stream.append(x+lam*w if rule == "l2" else x)
                    m, mc = ema(stream, Q(1, 16), 1)
                    v, vc = ema(stream, Q(1, 3), 2)
                    s = root(vc)
                    w = w - mc/s - (lam*w if rule == "adamw" else 0)
                    trace.append([m, v, mc, vc, s, w])
                paths[rule].append(trace)
        loss = [x[-1][-1]-y[-1][-1] for x, y in zip(paths["plain"], paths["l2"])]
        yield dict(kind="paired", digits=digits, r=r, g=gradients,
                   alpha=gradients[0]/gradients[1], paths=paths,
                   shrink=loss, ratio=loss[1]/loss[0])


def equilibria():
    for a, b, lam, eta in product(
        (Q(0), Q(1, 4)), (Q(-7), Q(-2), Q(2), Q(7)),
        (Q(1, 2), Q(3, 2)), (Q(1, 16), Q(1)),
    ):
        x = -b/(abs(b)*lam)
        y = -b/(a+lam)
        g = a*x+b
        reg = (a*y+b)+lam*y
        t = 13
        m, mc = ema([g]*t, Q(9, 10), 1)
        v, vc = ema([g]*t, Q(999, 1000), 2)
        yield dict(kind="fixed", a=a, b=b, lam=lam, eta=eta, x=x, y=y,
                   g=g, reg=reg, t=t, m=m, v=v, s=root(vc),
                   next_w=x-eta*(lam*x+mc/root(vc)),
                   next_l2=y-eta*reg/(abs(reg)+Q(1, 1024)))


def schedules():
    shapes = [
        (2, 1, [(2, Q(0))]),
        (1, 2, [(1, Q(0))]),
        (0, 3, [(3, Q(1, 5))]),
        (4, 0, [(5, Q(1, 3)), (3, Q(0))]),
        (7, 12, [(2, Q(3, 4)), (4, Q(1, 2)), (6, Q(1, 16))]),
        (3, 5, []),
    ]
    for (warm, stable, tail), peak, scale in product(
        shapes, (Q(1, 4), Q(2, 17)), (Q(3), Q(2, 5)),
    ):
        lam = Q(1, 3)
        curve = [peak*t/warm for t in range(1, warm+1)] + [peak]*stable
        level = peak
        for length, end in tail:
            delta = (end*peak-level)/length
            for _ in range(length):
                level += delta
                curve.append(level)
        decay = prod(1-lam*t for t in curve)
        scaled = [t*scale for t in curve]
        yield dict(kind="wsd", warm=warm, stable=stable, tail=tail, peak=peak,
                   lam=lam, scale=scale, eta=curve, area=sum(curve), decay=decay,
                   scaled_area=sum(scaled), scaled_decay=prod(1-lam*t for t in scaled),
                   preserved=prod(1-lam*t/scale for t in scaled))


def clipping():
    for raw, tau in product(
        ((0, 0), (3, -4), (-3, 4, 12), (1, 1), (Q(1, 3), 0, Q(-5, 7)), (-7,)),
        (Q(1, 5), Q(1), Q(5), Q(13)),
    ):
        g = list(map(Q, raw))
        norm = sum(x*x for x in g)
        num, den = g, Q(1)
        if norm > tau*tau:
            num = [tau*x for x in g]
            den = norm
            candidate = Q(isqrt(norm.numerator), isqrt(norm.denominator))
            if candidate**2 == norm:
                num = [x/candidate for x in num]
                den = Q(1)
        yield dict(kind="clip", g=g, tau=tau, norm2=norm, numerator=num,
                   radicand=den, result2=sum(x*x for x in num)/den,
                   active=int(norm > tau*tau))


if __name__ == "__main__":
    for family in (constant_streams, first_steps, scaled_histories, paired_steps, equilibria, schedules, clipping):
        for row in family():
            print(json.dumps(row, default=str, sort_keys=True, separators=(",", ":")))
