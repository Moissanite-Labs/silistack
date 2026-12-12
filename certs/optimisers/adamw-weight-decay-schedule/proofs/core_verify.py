"""Check the optimization certificates without importing any producer code."""

import json
import sys
from fractions import Fraction as F
from itertools import product
from math import isqrt
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def encode(obj):
    return (json.dumps(obj, default=str, separators=(",", ":"), sort_keys=True) + "\n").encode()


def geometric(beta, t):
    """Clear the common denominator in sum_{j=0}^{t-1} beta^j."""
    p, q = beta.numerator, beta.denominator
    numerator = sum(p**j * q**(t-1-j) for j in range(t))
    require((q-p)*numerator == q**t-p**t > 0, "telescoping identity")
    return F((q-p)*numerator, q**t)


def bias_cases():
    for c in (F(), F(-5, 7), F(19, 2)):
        for b1, b2 in [(F(), F()), (F(1, 16), F(1, 3)), (F(9, 10), F(999, 1000))]:
            for t in [1, 2, 3, 17, 128, 512]:
                m = c*geometric(b1, t)
                v = c**2*geometric(b2, t)
                require(m/(1-b1**t) == c and v/(1-b2**t) == c*c, "nonzero bias")
                yield dict(kind="bias", c=c, beta1=b1, beta2=b2, t=t, m=m, v=v,
                           mhat=c, vhat=c*c, residual=[F(), F()])


def rate_cases():
    for alpha in (2, 11, 1000000):
        for base in [F(1, 7), F(3)]:
            for offset in [F(), F(1, 8)]:
                # Divide first-step mhat and sqrt(vhat) by the base gradient.
                factors = (alpha, 1)
                scales = [a+F(1, 2)+offset for a in factors]
                rates = [1/(8*base*z) for z in scales]
                ratio = scales[0]/scales[1]
                require(F(8, 13)*alpha < ratio < alpha and ratio > 1, "anisotropy")
                w = [base*F(7, 8)-a/(4*(a+offset)) for a in factors]
                l2 = [base*(1-r)-a/(4*z) for r, a, z in zip(rates, factors, scales)]
                if not offset:
                    require(l2 == [base-F(1, 4)]*2, "sign normalization")
                require(w != l2 and rates[0] < rates[1], "decay mismatch missing")
                yield dict(kind="first", gradient=[alpha*base, base], alpha=alpha,
                           weight=base, eps=base*offset, eta=F(1, 4), lam=F(1, 2),
                           decay=F(7, 8), adamw=w, l2=l2, rates=rates, ratio=ratio)


def scale_cases():
    for r in [150, 300, 750, 7500, 75000, 75000000]:
        g = [F(r*r-50*r-3, 16*r), F(39, 25)]
        alpha = g[0]/g[1]
        plain = [[5*x/9, 8*x*x/9, x, x, F(5)] for x in g]
        adamw = [col[:-1]+[F(1, 4)] for col in plain]
        losses = [F(6*(r-5), 5*(r*r+3)), F(1, 67)]
        coupled = []
        for x, s, drop in zip(g, [F(r*r+3, 16*r), F(469, 100)], losses):
            first, second = x+F(7, 2), x+3
            m = (2*first+3*second)/5
            require(4*s*s == first**2+3*second**2 and s > 0, "coupled square")
            require(m == s*(1+drop) and drop > 0, "net shrinkage")
            coupled.append([5*m/9, 8*s*s/9, m, s, 5-drop])
        ratio = losses[1]/losses[0]
        require(1 < ratio < alpha and ratio > F(104, 335)*alpha, "scale divergence")
        yield dict(kind="scale", r=r, g=g, alpha=alpha, plain=plain,
                   l2=coupled, adamw=adamw, shrink=losses, ratio=ratio)


def pair_column(g, s, rule):
    # The two corrected moments have weights (1,16)/17 and (1,3)/4.
    u, v = -6*g-1, g
    if rule == "l2":
        u += F(2, 13)
        v += F(4, 13)
    factor = F(11, 13) if rule == "adamw" else F(1)
    require(u < 0 < v and s > 0 and u*u+3*v*v == 4*s*s, "root or sign")
    m = (u + 16*v)/17
    z = 1 + factor
    return [[u*15/16, u**2*2/3, u, u*u, -u, z],
            [m*255/256, s*s*8/9, m, s*s, s, factor*z-m/s]]


def paired_cases():
    for digits in (2, 3, 4, 6, 9, 12, 18, 24):
        unit = F(1, 10**digits)
        r = isqrt(39*10**(2*digits))*unit
        require(F(31, 5) < r and r*r < 39 < (r+unit)**2, "slope parameter")
        g = 2*(r-6)/(39-r*r)
        s = (1+r*g)/2
        alpha = g*7/5
        paths = {rule: [pair_column(g, s, rule), pair_column(F(5, 7), F(19, 7), rule)]
                 for rule in ("l2", "adamw", "plain")}
        losses = [F(66, 221)/s, F(66, 221)*7/19]
        for i, loss in enumerate(losses):
            x = paths["plain"][i][-1][-1]
            require(x-paths["l2"][i][-1][-1] == loss > 0, "incremental L2 shrink")
            require(x-paths["adamw"][i][-1][-1] == F(74, 169), "decoupled shrink")
        ratio = s*7/19
        require(F(15, 19)*alpha < ratio < alpha and losses[1] == ratio*losses[0],
                "unbounded distortion")
        yield dict(kind="paired", digits=digits, r=r, g=[g, F(5, 7)], alpha=alpha,
                   paths=paths, shrink=losses, ratio=ratio)


def fixed_cases():
    for a, b, lam, eta in product([F(), F(1, 4)], map(F, (-7, -2, 2, 7)),
                                  [F(1, 2), F(3, 2)], [F(1, 16), F(1)]):
        x = (1 if b < 0 else -1)/lam
        y = -b/(lam+a)
        g = b+a*x
        require(0 < eta*lam < 2 and g*b > 0 and abs(y) > abs(x), "fixed regime")
        require((1-eta*lam)*x-eta*g/abs(g) == x, "decoupled residual")
        require(b+(a+lam)*y == 0, "regularized residual")
        yield dict(kind="fixed", a=a, b=b, lam=lam, eta=eta, x=x, y=y,
                   g=g, reg=F(), t=13, m=g*geometric(F(9, 10), 13),
                   v=g*g*geometric(F(999, 1000), 13), s=abs(g), next_w=x, next_l2=y)


def coefficients(rates):
    # Ascending powers of the decay parameter in the retention polynomial.
    terms = [F(1)]
    for rate in rates:
        terms.append(F())
        for j in range(len(terms)-1, 0, -1):
            terms[j] -= rate*terms[j-1]
    return terms


def evaluate(terms, x):
    total = F()
    for term in reversed(terms):
        total = total*x + term
    return total


def budget_cases():
    # Each segment includes the right endpoint and excludes the left one.
    shapes = [(2, 1, [(2, "0")]), (1, 2, [(1, "0")]), (0, 3, [(3, "1/5")]),
              (4, 0, [(5, "1/3"), (3, "0")]),
              (7, 12, [(2, "3/4"), (4, "1/2"), (6, "1/16")]), (3, 5, [])]
    products = set()
    for (warm, stable, tail), peak, scale in product(shapes, [F(1, 4), F(2, 17)],
                                                    [F(3), F(2, 5)]):
        segments = ([(warm, F(), peak)] if warm else []) + [(stable, peak, peak)]
        start = peak
        for n, level in tail:
            end = peak*F(level)
            segments.append((n, start, end))
            start = end
        area = sum(((n-1)*x+(n+1)*y)/2 for n, x, y in segments if n)
        rates = [((n-i)*x+i*y)/n for n, x, y in segments for i in range(1, n+1)]
        lam = F(1, 3)
        poly = coefficients(rates)
        require(-poly[1] == area, "area coefficient")
        inflated = coefficients([r*scale for r in rates])
        require(inflated == [c*scale**i for i, c in enumerate(poly)], "scaling")
        decay = evaluate(poly, lam)
        changed = evaluate(poly, lam*scale)
        require(0 < decay < 1 and 0 < changed < 1 and
                evaluate(inflated, lam/scale) == decay, "retention identity")
        if area == F(3, 4):
            products.add(decay)
        yield dict(kind="wsd", warm=warm, stable=stable, tail=tail, peak=peak,
                   lam=lam, scale=scale, eta=rates, area=area, decay=decay,
                   scaled_area=scale*area, scaled_decay=changed, preserved=decay)
    require(len(products) >= 2, "missing equal-area counterexample")


def clip_cases():
    for text in ["0 0", "3 -4", "-3 4 12", "1 1", "1/3 0 -5/7", "-7"]:
        g = list(map(F, text.split()))
        norm = sum(map(lambda x: x**2, g))
        for tau in map(F, ["1/5", "1", "5", "13"]):
            cap = min(norm, tau*tau)
            clipped = norm != cap
            rad = F(1)
            num = g
            if clipped:
                a, b = norm.as_integer_ratio()
                root = isqrt(a*b)
                if root*root == a*b:
                    num = [v*tau*b/root for v in g]
                else:
                    num, rad = [v*tau for v in g], norm
            dot = sum(x*y for x, y in zip(g, num))
            require(sum(y*y for y in num) == rad*cap and rad > 0, "squared cap")
            if norm:
                require(dot > 0 and dot*dot == norm*rad*cap, "cosine")
            if not clipped:
                require(num == g and rad == 1, "inactive clip")
            yield dict(kind="clip", g=g, tau=tau, norm2=norm, numerator=num,
                       radicand=rad, result2=cap, active=int(clipped))


def changes(value):
    """Perturb each scalar leaf once while preserving the surrounding JSON."""
    if isinstance(value, dict):
        for key, item in value.items():
            for replacement in changes(item):
                yield {**value, key: replacement}
    elif isinstance(value, list):
        for i, item in enumerate(value):
            for replacement in changes(item):
                yield value[:i] + [replacement] + value[i+1:]
    elif type(value) is int:
        yield value ^ 1
    elif isinstance(value, F):
        yield value + 1
    else:
        yield "invalid"


def validate(actual, expected, index):
    require(actual == expected, f"certificate mismatch at row {index}")


def main(path):
    lines = path.read_bytes().splitlines(keepends=True)
    counts = {}
    index = killed = 0
    for family in (bias_cases, rate_cases, scale_cases, paired_cases, fixed_cases, budget_cases, clip_cases):
        for case in family():
            index += 1
            require(index <= len(lines), "missing row")
            kind = case["kind"]
            counts[kind] = counts.get(kind, 0)+1
            expected = encode(case)
            validate(lines[index-1], expected, index)
            for damaged in changes(case):
                try:
                    validate(encode(damaged), expected, index)
                except ValueError:
                    killed += 1
                else:
                    raise ValueError("undetected corruption")
    require(index == len(lines), "unexpected rows")
    print("core", *(f"{k}={v}" for k, v in counts.items()), f"mutations={killed}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: core_verify.py [file]")
    default = Path(__file__).resolve().parents[1] / "data" / "core.jsonl"
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else default)
