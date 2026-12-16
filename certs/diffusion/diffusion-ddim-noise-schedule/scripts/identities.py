"""Universal certificates over Z[variables]. No schedules or samples are read.

Each row gives two polynomials that must agree after clearing denominators,
then a replacement for the right side that must fail the same comparison.
"""

from itertools import chain


class Poly:
    """A monomial is a sorted tuple of variable names, with repetitions."""

    def __init__(self, terms):
        self.terms = {m: c for m, c in terms.items() if c}

    @staticmethod
    def cast(value):
        if isinstance(value, int):
            return Poly({(): value})
        return value

    def __add__(self, other):
        terms = self.terms.copy()
        for m, c in Poly.cast(other).terms.items():
            terms[m] = terms.get(m, 0) + c
        return Poly(terms)

    def __mul__(self, other):
        terms = {}
        for m, c in self.terms.items():
            for n, d in Poly.cast(other).terms.items():
                key = tuple(sorted(m + n))
                terms[key] = terms.get(key, 0) + c * d
        return Poly(terms)

    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return -1 * self

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other


def variables(names):
    return (Poly({(name,): 1}) for name in names.split())


def sq(value):
    return value * value


def posterior():
    # p = a_(t-1), r = sqrt(alpha_t), both positive. The noise variances
    # U, B, V are respectively previous, incremental and cumulative.
    p, r, x, z, y, h, e, d = variables("p r x0 xprev xt b_t eps error")
    P, A = sq(p), sq(r)
    U, B, V = 1 - P, 1 - A, 1 - P * A
    yield "VP closure", A * U + B, V, 1 - P - A

    # Condition z on x,y. Posterior mean W/V, variance U*B/V.
    W = p * B * x + r * U * y
    joint = V * (B * sq(z - p * x) + U * sq(y - r * z))
    marginal = U * B * sq(y - r * p * x)
    yield "complete square", joint, sq(V * z - W) + marginal, sq(V * z + W) + marginal
    yield "precision", V, B + A * U, B + r * U
    innovation = U * (y * V - r * W)
    yield "mean stationarity", B * (W - p * x * V), r * innovation, innovation
    yield "mean at signal", p * B + r * U * r * p, p * V, p * U

    # For t>=2, 0<P,A<1 implies U,B,V>0. The next two differences have
    # denominators V and U*V, so both are strictly positive.
    yield "beta gap", B * V - U * B, P * sq(B), A * sq(B)
    gap = P * V - P * A * U
    yield "SNR gap", gap, P * B, A * B

    # For matched variance U*B/V, twice the x0 KL coefficient equals
    # the SNR gap. Both sides below have denominator U*B*V.
    shift = (p * B * (x + d) + r * U * y) - W
    yield "x0 KL", sq(shift), B * gap * sq(d), gap * sq(d)

    # Replace x by (y-h*e)/(r*p), h^2=V. F(e)=r*V*posterior_mean.
    def F(noise):
        return B * (y - h * noise) + A * U * y

    yield "epsilon mean", F(e), V * y - B * h * e, V * y - B * e
    # Exhibit an explicit multiple of h^2-V. Divide by A*V^2 to obtain
    # the squared mean error B^2*d^2/(A*V). Its KL multiplier is 1/(2s)
    # for reverse variance s>0, giving B*d^2/(2*A*U) at s=U*B/V.
    change = sq(F(e + d) - F(e))
    multiple = (sq(h) - V) * sq(B * d)
    yield "epsilon KL", change - multiple, V * sq(B * d), V * B * sq(d)


def circle(u):
    # (a,b)=(A/D,B/D), 0<=u<=1. D>0, A>0 iff u<1, B>0 iff u>0.
    return 1 - sq(u), 2 * u, 1 + sq(u)


def transport():
    t, s, j, x, e, y, d, n = variables("u_t u_s u_j x0 eps xt error n")
    A, B, D = circle(t)
    X, L = A * x + B * e, A * e - B * x
    yield "determinant", sq(A) + sq(B), sq(D), D
    yield "inverse x0", A * X - B * L, sq(D) * x, D * x
    yield "inverse epsilon", B * X + A * L, sq(D) * e, D * e
    yield "oracle noise", X - A * x, B * e, A * e

    # In the open interval, differentiate the path with respect to a.
    # a*b^2*(x0-a*eps/b) = b^2*xt - (xt-a*x0) is the conditional
    # variance-preserving probability-flow equation, scaled here by D^3.
    velocity = A * B * (B * x - A * e)
    yield "conditional flow", velocity, sq(B) * X - B * sq(D) * e, sq(B) * X

    # A source u<1 and any destination w. The fixed-noise map sends
    # y to (k*y+l*e)/m, derived from x_hat=(D*y-B*e)/A.
    def step(u, w):
        a, b, den = circle(u)
        f, g, out = circle(w)
        return f * den, g * a - f * b, out * a

    k, l, m = step(t, s)
    f, g, out = circle(s)
    landing = k * X + D * l * e
    yield "arbitrary stride", out * landing, D * m * (f * x + g * e), D * m * f * x
    c, h, q = step(s, j)
    i, b, r = step(t, j)
    composed = c * (k * y + l * e) + m * h * e
    yield "composition", r * composed, m * q * (i * y + b * e), m * q * i * y
    i, b, r = step(0, t)
    c, h, q = step(t, 0)
    back = c * (i * x + b * e) + r * h * e
    yield "round trip", back, q * r * x, q * r * (x + e)

    eps_error = X - B * (e + d) - A * x
    v_error = A * X - B * (L + D * d) - sq(D) * x
    yield "epsilon error", eps_error, -B * d, B * d
    yield "v error", v_error, -B * D * d, -A * D * d
    yield "v squared slack", sq(D * d) - sq(B * d), sq(A * d), sq(B * d)

    # Take u=(n-1)/n for integers n>1. B/A = 2n(n-1)/(2n-1) > n-1.
    num, den = 2 * n * (n - 1), sq(n) - sq(n - 1)
    yield "unbounded gain", num - (n - 1) * den, n - 1, 1 - n

    # Conditional on fixed x, e and z both have zero mean. The cross
    # term vanishes in expectation for every such coupling.
    z, = variables("inference")
    noise = B * e - D * z
    excess = sq(X - D * z) - sq(A * x)
    yield "MSE lower bound", excess, sq(noise) + 2 * A * x * noise, sq(noise)
    # Take expectations with E[z^2]=E[e^2]=1. The second term on
    # the right then becomes (D-B)^2. Equality is attained with z=e.
    split = B * D * sq(e - z) + (D - B) * (D * sq(z) - B * sq(e))
    yield "optimal coupling", sq(noise), split, B * D * sq(e - z)
    a, b, den = circle(1)
    terminal, velocity = a * x + b * e, a * e - b * x
    yield "terminal noise", terminal, den * e, den * x
    yield "terminal v", velocity, -den * x, den * x
    yield "terminal 0/0", sq(terminal - b * e) + sq(a), 0, sq(e)


class Mismatch(ValueError):
    pass


def compare(name, left, right):
    residual = (Poly.cast(left) - right).terms
    if residual:
        raise Mismatch(f"{name} residual {residual}")


def main():
    verified = set()
    for name, lhs, rhs, mutant in chain(posterior(), transport()):
        if name in verified:
            raise RuntimeError(f"duplicate identity {name}")
        compare(name, lhs, rhs)
        try:
            compare(name, lhs, mutant)
        except Mismatch:
            verified.add(name)
        else:
            raise RuntimeError(f"surviving mutant for {name}")
    if len(verified) != 27:
        raise RuntimeError("incomplete identity set")
    print(f"polynomial identities={len(verified)} mutations_rejected={len(verified)}")


if __name__ == "__main__":
    main()
