"""Exact LegS moment, bilinear, Euler and LTI witnesses."""

from fractions import Fraction as F


def _legs(n):
    if n not in (2, 4, 6, 8):
        raise ValueError("unsupported LegS order")
    return [
        [F(-2 * i - 1 if j < i else -i - 1 if j == i else 0) for j in range(n)]
        for i in range(n)
    ]


def _transpose(a):
    return list(zip(*a))


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def _product(a, b):
    cols = _transpose(b)
    return [[_dot(row, col) for col in cols] for row in a]


def _lower_spectrum(a, expected):
    for i, row in enumerate(a):
        if any(row[i + 1 :]) or row[i] != expected[i]:
            raise ValueError("triangular spectrum mismatch")


def hippo(n):
    a = _legs(n)
    spectrum = [-k for k in range(1, n + 1)]
    _lower_spectrum(a, spectrum)
    if any(lam >= 0 for lam in spectrum):
        raise ValueError("non-Hurwitz LegS spectrum")

    # Write the normalized state as sqrt(w_i) u_i. The operator acting
    # on u is D^{-1} A D, so only the rational weights w_i remain.
    w = [2 * i + 1 for i in range(n)]
    raw = [
        [F(-w[j] if j < i else -(i + 1) if j == i else 0) for j in range(n)]
        for i in range(n)
    ]
    for i in range(n):
        for j in range(n):
            if w[i] * raw[i][j] != a[i][j] * w[j]:
                raise ValueError("LegS entrywise basis change")

    # Rodrigues' formula gives the ratio of successive shifted-Legendre
    # moments of s**m, including the zero at degree m+1.
    for m in range(2 * n + 1):
        u = [F(1, m + 1)]
        for i in range(1, n):
            u.append(u[-1] * F(m + 1 - i, m + 1 + i))
        z = [weight * value for weight, value in zip(w, u)]
        for i in range(n):
            normalized = _dot(raw[i], u) + 1
            scaled = _dot(a[i], z) + w[i]
            if scaled != w[i] * normalized or scaled != m * z[i]:
                raise ValueError("LegS polynomial moment identity")
    return z[-1]


def _last_pivot(a):
    """Return the last LDLᵀ pivot, or None for a non-SPD input."""
    n = len(a)
    if any(a[i][j] != a[j][i] for i in range(n) for j in range(i)):
        return None
    d = []
    lower = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    for j in range(n):
        for i in range(j, n):
            residual = a[i][j] - sum(
                lower[i][k] * d[k] * lower[j][k] for k in range(j)
            )
            if i == j:
                if residual <= 0:
                    return None
                d.append(residual)
            else:
                lower[i][j] = residual / d[j]
    ld = [[x * d[k] for k, x in enumerate(row)] for row in lower]
    if _product(ld, _transpose(lower)) != a:
        raise ValueError("LDL reconstruction")
    return d[-1]


def _lower_inverse(a):
    n = len(a)
    inverse = [[F(0) for _ in range(n)] for _ in range(n)]
    for i, row in enumerate(a):
        for j in range(i + 1):
            rhs = F(int(i == j)) - sum(row[k] * inverse[k][j] for k in range(j, i))
            inverse[i][j] = rhs / row[i]
    return inverse


def tustin(n, num, den):
    a = _legs(n)
    if num <= 0 or den <= 0:
        raise ValueError("nonpositive Tustin step")
    dt = F(num, den)

    def shifted(sign):
        return [
            [int(i == j) + sign * dt * x / 2 for j, x in enumerate(row)]
            for i, row in enumerate(a)
        ]

    left, right = shifted(-1), shifted(1)
    inv = _lower_inverse(left)
    t = _product(inv, right)
    if _product(left, t) != right:
        raise ValueError("Cayley solve")
    eigenvalues = [(2 - dt * k) / (2 + dt * k) for k in range(1, n + 1)]
    _lower_spectrum(t, eigenvalues)
    if any(abs(x) >= 1 for x in eigenvalues):
        raise ValueError("Tustin Schur condition")

    # Build Q from the continuous-time dissipation by congruence, then
    # independently check the discrete Lyapunov equation.
    p = [[F(int(i == j), 2 * i + 1) for j in range(n)] for i in range(n)]
    dissipation = [[dt * (x + 1) for x in row] for row in p]
    q = _product(_transpose(inv), _product(dissipation, inv))
    propagated = _product(_transpose(t), _product(p, t))
    if any(p[i][j] - propagated[i][j] != q[i][j] for i in range(n) for j in range(n)):
        raise ValueError("discrete Lyapunov residual")
    if _last_pivot([[F(1), F(1)], [F(1), F(1)]]) is not None:
        raise ValueError("LDL accepted a zero pivot")
    if _last_pivot([[F(1), F(2)], [F(2), F(1)]]) is not None:
        raise ValueError("LDL accepted a negative pivot")
    pivot = _last_pivot(q)
    if _last_pivot(p) is None or pivot is None:
        raise ValueError("nonpositive Lyapunov certificate")
    return pivot


def euler(n, steps):
    if n != 6 or not 1 <= steps <= 64:
        raise ValueError("Euler witness domain")
    matrix = [
        [int(i == j) + x / 2 for j, x in enumerate(row)]
        for i, row in enumerate(_legs(n))
    ]
    lam = matrix[-1][-1]
    if lam != -2 or abs(lam) <= 1:
        raise ValueError("Euler instability condition")
    h = [F(0)] * (n - 1) + [F(1)]
    for t in range(1, steps + 1):
        h = [_dot(row, h) for row in matrix]
        if any(h[:-1]) or h[-1] != (-2) ** t or abs(h[-1]) != 1 << t:
            raise ValueError("Euler growth along last basis vector")
    return h[-1]


def lti(length, kind):
    if length not in (8, 16, 32, 64) or kind not in (0, 1, 2):
        raise ValueError("LTI witness domain")
    a = [[F(3, 2), F(-2)], [F(1), F(-3, 2)]]
    b, c, d = [F(1, 2), F(-1, 4)], [F(-2, 3), F(3, 5)], F(1, 7)
    u = [(int(t == 0), 1, (-1) ** t)[kind] for t in range(length)]
    row = c
    taps = []
    for _ in u:
        taps.append(_dot(row, b))
        row = [_dot(row, col) for col in _transpose(a)]

    state = [F(0), F(0)]
    for t, value in enumerate(u):
        state = [_dot(r, state) + value * bi for r, bi in zip(a, b)]
        direct = _dot(c, state) + d * value
        convolution = d * value + _dot(taps[: t + 1], u[t::-1])
        if direct != convolution:
            raise ValueError("LTI convolution versus recurrence")
    return direct
