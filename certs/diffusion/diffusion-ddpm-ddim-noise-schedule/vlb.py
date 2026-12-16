"""Expected Gaussian negative ELBO by two factorizations of the path law."""

from dataclasses import dataclass, replace
from fractions import Fraction as F


@dataclass(frozen=True)
class Term:
    """Twice a cost, represented as value + log(argument) + n log(2π)."""

    value: F = F(0)
    argument: F = F(1)
    n: int = 0

    def __post_init__(self):
        if not isinstance(self.value, F) or not isinstance(self.argument, F):
            raise TypeError("expected exact rational terms")
        if self.argument <= 0:
            raise ValueError("nonpositive logarithm argument")

    def __add__(self, other):
        return Term(self.value + other.value, self.argument * other.argument, self.n + other.n)


@dataclass(frozen=True)
class Kernel:
    """Normal law with mean slope * input + offset."""

    slope: F
    offset: F
    var: F

    def __post_init__(self):
        if self.var <= 0:
            raise ValueError("a path density needs positive conditional variance")


def schedule(length):
    for t in range(length + 1):
        u = F(t, length + 1)
        yield (1 - u*u) / (1 + u*u), 2 * u / (1 + u*u)


def forward(grid, x0, implicit):
    """Construct x_t given x_(t-1) and fixed x0, in increasing t order."""
    for (cp, sp), (c, s) in zip(grid, grid[1:]):
        a = c / cp
        beta = 1 - a*a
        if implicit and sp:
            # rho = Corr(x_t, x_(t-1) | x0), with 1-rho² = eta² beta/s².
            rho = (4*s*s - beta) / (4*s*s + beta)
            slope = rho * s / sp
            yield Kernel(slope, (c - slope*cp) * x0, (1 - rho*rho)*s*s)
        else:
            yield Kernel(a, F(0), beta)


def joint_cost(x0, steps, model):
    """E_q[log q(path|x0) - log p(x0,path)] via independent innovations."""
    # x_(t-1) = mean + sum_i coeff[i] * noise[i], Var(noise[i]) = variances[i].
    mean, coeff, variances = x0, [], []
    total = Term()
    for q, p in zip(steps, model):
        nxt = q.slope * mean + q.offset
        next_coeff = [q.slope * w for w in coeff] + [F(1)]
        variances.append(q.var)
        # E[(x_(t-1) - p.slope * x_t - p.offset)²], including covariance.
        err = (mean - p.slope * nxt - p.offset)**2
        for w, z, v in zip(coeff + [F(0)], next_coeff, variances):
            err += (w - p.slope * z)**2 * v
        total += Term(err / p.var - 1, p.var / q.var)
        mean, coeff = nxt, next_coeff
    second_moment = mean**2 + sum(w*w*v for w, v in zip(coeff, variances))
    return total + Term(second_moment, F(1), 1)  # standard normal prior NLL


def posterior(grid, x0, implicit):
    """Reverse conditionals for t >= 2, indexed in increasing t order."""
    for (cp, sp), (c, s) in zip(grid[1:], grid[2:]):
        a = c / cp
        beta = 1 - a*a
        var = 1 / (1 / sp**2 + a*a / beta)
        if implicit:
            ratio = var / sp**2
            eta = 4 / (4 + ratio)
            slope = (2 * eta - 1) * sp / s
            yield Kernel(slope, (cp - slope * c) * x0, eta**2 * var)
        else:
            yield Kernel(a * var / beta, cp * x0 * var / sp**2, var)


def decomposition(grid, x0, reverse, model):
    """Expected decoder NLL, conditional KLs and prior KL by direct integration."""
    c, s = grid[1]
    first = model[0]
    loss = (x0 - first.slope * c * x0 - first.offset)**2 + (first.slope * s)**2
    yield Term(loss / first.var, first.var, 1)
    for (c, s), q, p in zip(grid[2:], reverse, model[1:]):
        delta = q.slope - p.slope
        mse = (delta * c * x0 + q.offset - p.offset)**2 + (delta * s)**2
        yield Term((mse + q.var) / p.var - 1, p.var / q.var)
    c, s = grid[-1]
    yield Term((c*x0)**2 + s*s - 1, 1 / s**2)


def perturb(kernels):
    for i, kernel in enumerate(kernels):
        for field in ("slope", "offset", "var"):
            changed = replace(kernel, **{field: getattr(kernel, field) + F(1, 17)})
            yield kernels[:i] + [changed] + kernels[i+1:]


def verify(length, x0, implicit):
    grid = list(schedule(length))
    steps = list(forward(grid, x0, implicit))
    reverse = list(posterior(grid, x0, implicit))
    model = [
        Kernel(F(t + 3, t + 4), F((-1)**t, 3*t + 1), F(2*t + 1, 5*t + 7))
        for t in range(1, length + 1)
    ]
    if len(steps) != length or len(reverse) != length - 1 or len(model) != length:
        raise ValueError("incomplete path")
    direct = joint_cost(x0, steps, model)
    parts = list(decomposition(grid, x0, reverse, model))
    if len(parts) != length + 1 or direct.n != 1 or direct != sum(parts, Term()):
        raise ArithmeticError(f"VLB mismatch at length={length}, x0={x0}, implicit={implicit}")

    if length != 4 or x0 != F(7, 11):
        return 0
    # Corrupt one factorization at a time, then omit each whole KL or NLL.
    faults = [joint_cost(x0, bad, model) for bad in perturb(steps)]
    faults.extend(joint_cost(x0, steps, bad) for bad in perturb(model))
    faults.extend(sum(decomposition(grid, x0, bad, model), Term()) for bad in perturb(reverse))
    faults.extend(sum(parts[:i] + parts[i+1:], Term()) for i in range(len(parts)))
    if direct in faults:
        raise ArithmeticError("VLB corruption escaped detection")
    return len(faults)


if __name__ == "__main__":
    cases = [
        verify(length, x0, implicit)
        for length in (1, 4, 12, 32)
        for x0 in (F(-3, 5), F(0), F(7, 11))
        for implicit in (False, True)
    ]
    print(f"VLB PASS paths={len(cases)} residual=0 mutations={sum(cases)}")
