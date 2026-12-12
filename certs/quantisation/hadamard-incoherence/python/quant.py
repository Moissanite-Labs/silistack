"""Exact, row-wise symmetric RTN on a gated product and synthetic matrices."""

from fractions import Fraction


N = 256
BITS = (2, 4)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _pointwise(x, y):
    return [a * b for a, b in zip(x, y, strict=True)]


def _shape(v):
    energy = _dot(v, v)
    _require(energy > 0, "zero vector has undefined shape")
    mu = Fraction(len(v) * max(map(abs, v)) ** 2, energy)
    kappa = Fraction(len(v) * sum(x**4 for x in v), energy**2)
    _require(1 <= kappa <= mu <= len(v), "moment bounds")
    return mu, kappa


def rtn(v, bits):
    """Return dequantized values and MSE, with half-step ties away from zero."""
    _require(type(bits) is int and bits >= 2, "need at least two bits")
    _require(len(v) and all(type(x) is int for x in v), "expected nonempty integer row")
    peak = max(map(abs, v))
    if not peak:
        return [Fraction(0)] * len(v), Fraction(0)

    limit = (1 << (bits - 1)) - 1
    step = Fraction(peak, limit)
    reconstructed = []
    for x in v:
        magnitude, remainder = divmod(abs(x) * limit, peak)
        if 2 * remainder >= peak:
            magnitude += 1
        _require(magnitude <= limit, "RTN code out of range")
        value = step * (-magnitude if x < 0 else magnitude)
        _require(2 * abs(value - x) <= step, "exceeded half step")
        reconstructed.append(value)

    sse = sum((q - x) ** 2 for q, x in zip(reconstructed, v, strict=True))
    _require(4 * sse <= len(v) * step**2, "RTN squared error bound")
    return reconstructed, sse / len(v)


def _measure(w, y, bits):
    """Compare w to y/sqrt(N) by homogeneity, without constructing sqrt(N)."""
    _require(len(w) == len(y) == N, "unexpected dimension")
    _require(_dot(y, y) == N * _dot(w, w), "signed energy")
    _, pre = rtn(w, bits)
    q, raw = rtn(y, bits)
    post = raw / N
    _require(post > 0, "expected finite gain")
    return q, pre, post


def _fraction(value):
    return f"{value.numerator}/{value.denominator}"


def _product(fwht, signs):
    # Small integer factors model a gate times an up projection. The seed is
    # selected for this fixed input, so this is an existence witness.
    gate = [15] + [4] * 15 + [2] + [0] * (N - 17)
    up = [16] + [4] * 15 + [5] + [0] * (N - 17)
    w = _pointwise(gate, up)
    seed = 3513
    y = fwht(_pointwise(signs(N, seed), w))
    mu0, k0 = _shape(w)
    mu1, k1 = _shape(y)
    _require(k0 > 180 and k1 < 3, "product kurtosis")
    for bits in BITS:
        _, pre, post = _measure(w, y, bits)
        _require(pre > 20 * post, "product MSE ratio")
        metrics = (mu0, mu1, k0, k1, pre, post, pre / post)
        yield f"PRODUCT {N} {bits} {seed} " + " ".join(map(_fraction, metrics))


def _weights(t, r, sign):
    # Construct D w on a translated binary subgroup, then add one off-group
    # entry. The Walsh spectrum has three magnitudes B, m*A-B and m*A+B.
    m = 16 << r
    a = 32 + t
    b = (2 * a // 3, a // 2, 2 * a // 3, a)[r] + r + 1
    offset = (47 * t + 53 * r) % N
    z = [0] * N
    z[offset] = (m - 1) * a
    for k in range(1, m):
        z[offset ^ k] = -a
    z[offset ^ m] = b
    return _pointwise(sign, z)


def _matrix(t, fwht, signs):
    seed = 100 + t
    sign = signs(N, seed)
    x = [(17 * i + 3 * t) % 23 - 11 for i in range(N)]
    rotated_x = fwht(_pointwise(sign, x))
    rows = []
    for r in range(4):
        w = _weights(t, r, sign)
        y = fwht(_pointwise(sign, w))
        _require(_shape(w)[1] > 180 and _shape(y)[1] < 3, "matrix kurtosis")
        dot = _dot(w, x)
        _require(_dot(y, rotated_x) == N * dot, "signed bilinear invariance")
        rows.append((w, y, dot))

    for bits in BITS:
        before = after = Fraction(0)
        dots = []
        for w, y, dot in rows:
            q, pre, post = _measure(w, y, bits)
            _require(10 * post <= pre <= 100 * post, "row MSE ratio")
            before += pre
            after += post
            error = _dot(q, rotated_x) / N - dot
            residual = [v - u for v, u in zip(q, y, strict=True)]
            _require(_dot(residual, rotated_x) == N * error, "de-rotated dot error")
            _require(error**2 <= N * post * _dot(x, x), "Cauchy-Schwarz error bound")
            dots.extend((str(dot), _fraction(error)))

        metrics = (before / len(rows), after / len(rows), before / after)
        _require(10 <= metrics[-1] <= 100, "matrix MSE ratio")
        fields = [*map(_fraction, metrics), *dots]
        yield f"QUANT {t} {bits} {seed} " + " ".join(fields)


def records(fwht, signs):
    """Emit the canonical product and matrix records in construction order."""
    for bits in BITS:
        _require(rtn([0, 0], bits) == ([0, 0], 0), "zero row")
        # Make the step two and exercise every midpoint on each side of zero.
        peak = (1 << bits) - 2
        midpoints = list(range(1 - peak, peak, 2))
        q, mse = rtn([-peak, *midpoints, peak], bits)
        target = [x + (1 if x > 0 else -1) for x in midpoints]
        _require(q == [-peak, *target, peak], "ties away from zero")
        _require(mse == Fraction(peak, peak + 2), "midpoint MSE")
    yield from _product(fwht, signs)
    for t in range(16):
        yield from _matrix(t, fwht, signs)
