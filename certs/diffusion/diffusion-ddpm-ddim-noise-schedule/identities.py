"""Expand denominator-cleared polynomial identities over the integers."""

from collections import defaultdict


class Poly:
    """Sparse integer polynomial. Sorted letters encode a commutative monomial."""

    def __init__(self, terms):
        self.terms = {k: v for k, v in terms.items() if v}

    def __add__(self, other):
        terms = defaultdict(int, self.terms)
        for k, v in other.terms.items():
            terms[k] += v
        return Poly(terms)

    def __sub__(self, other):
        return self + Poly({k: -v for k, v in other.terms.items()})

    def __mul__(self, other):
        terms = defaultdict(int)
        for x, a in self.terms.items():
            for y, b in other.terms.items():
                terms["".join(sorted(x+y))] += a*b
        return Poly(terms)


def identities():
    """Yield left side, expected right side and an erroneous alternative."""
    one = Poly({"": 1})
    p, a, x, e, r, y, m, t, u = (Poly({k: 1}) for k in "paxerymtu")
    # p is the previous signal amplitude and a is the transition amplitude.
    c = a*p
    h, H, B = one-p*p, one-c*c, one-a*a
    propagated = a*a*h + B
    yield "VP variance", propagated, H, a*h+B
    yield "upper sandwich gap", H-h, p*p*B, p*B
    yield "lower innovation gap", H-B, a*a*h, a*h

    # Posterior mean and variance numerators over H. Precision is L/(h B).
    X, Y, V = p*B, a*h, h*B
    L = a*a*h + B
    yield "precision", V*L, H*h*B, H*B
    yield "data coefficient", X*L, p*B*H, p*h*H
    yield "noisy coefficient", Y*L, a*h*H, a*B*H
    yield "posterior noise form", a*(X*x+Y*y), H*y-B*(y-c*x), H*y+B*(y-c*x)

    # r is the arbitrary nonnegative slope. z = h-r²H ranges over [0,h]
    # when r² ranges over [0,h/H]. No discretization of sigma² is needed.
    z = h-r*r*H
    yield "DDIM mean", (p-r*c)*x+r*a*p*x, p*x, (p+r*c)*x+r*a*p*x
    yield "DDIM variance", r*r*propagated+z, h, r*propagated+z
    yield "DDPM slope square", h*H-V, Y*Y, Y
    yield "DDPM intercept", p*H-Y*c, X, p*H+Y*c

    # t is the prior variance. Both posterior formulas have denominator H+c²t.
    yield "Tweedie", c*(m*H+c*t*y), y*(H+c*c*t)+H*(c*m-y), y*(H+c*c*t)-H*(c*m-y)

    # Pythagorean numerators over D, rotation outputs over the same D.
    C, S, D = one-u*u, u+u, one+u*u
    obs, v = C*x+S*e, C*e-S*x
    yield "determinant", C*C+S*S, D*D, C*C-S*S
    yield "data inverse", C*obs-S*v, D*D*x, C*obs+S*v
    yield "noise inverse", S*obs+C*v, D*D*e, S*obs-C*v
    yield "energy", obs*obs+v*v, D*D*(x*x+e*e), D*(x*x+e*e)
    # For a clean error S*x at fixed observation, the noise error is -C*x.
    yield "velocity loss", (C*C*x+S*S*x)*(C*C*x+S*S*x), D*D*D*D*x*x, D*D*C*C*x*x


if __name__ == "__main__":
    count = 0
    for label, lhs, rhs, mutant in identities():
        if (lhs-rhs).terms:
            raise ArithmeticError(f"{label} residual {(lhs-rhs).terms}")
        if not (lhs-mutant).terms:
            raise ArithmeticError(f"{label} mutation escaped detection")
        count += 1
    print(f"PASS polynomial identities={count} residual=0 mutations={count}")
