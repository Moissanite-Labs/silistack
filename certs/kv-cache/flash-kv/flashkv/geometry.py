"""Exact rotations, signed Walsh transforms and group quantization certificates.

All coordinates are integers or fractions. For d=128 the normalized transform
has irrational entries. We retain H D x and divide quadratic forms by d.
"""
from fractions import Fraction as F
from itertools import product
from math import prod


def _check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def _vector(x):
    x = tuple(x)
    if not x or not all(type(v) in (int, F) for v in x):
        raise ValueError("expected a nonempty vector of rational coordinates")
    return tuple(map(F, x))


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def cayley(a, b):
    """Parameterize the unit circle by the slope b/a, including a=0."""
    a, b = _vector((a, b))
    den = a*a + b*b
    if not den:
        raise ValueError("undefined slope")
    return (a*a - b*b) / den, 2*a*b / den


def compose(r, s):
    """Multiply two planar rotations represented by their first columns."""
    c, u = r
    p, v = s
    return c*p - u*v, u*p + c*v


def phase(r, t):
    """Raise a fixed rational unit rotation to a signed integer position."""
    c, s = _vector(r)
    if type(t) is not int or c*c + s*s != 1:
        raise ValueError("expected a unit rotation and an integer position")
    base = (c, -s if t < 0 else s)
    power = abs(t)
    ans = (F(1), F(0))
    while power:
        if power & 1:
            ans = compose(ans, base)
        power >>= 1
        if power:
            base = compose(base, base)
    return ans


def rope(x, frequencies, t):
    """Apply independent rotations to adjacent pairs, with no rounding."""
    x = _vector(x)
    if len(x) != 2 * len(frequencies):
        raise ValueError("one frequency required per pair")
    result = []
    for j, r in enumerate(frequencies):
        result.extend(compose(phase(r, t), x[2*j:2*j + 2]))
    return tuple(result)


def hd(x, signs):
    """Unnormalized H D x, computed directly from binary inner products."""
    x, signs = _vector(x), _vector(signs)
    d = len(x)
    if d & (d - 1) or len(signs) != d or any(abs(s) != 1 for s in signs):
        raise ValueError("expected a power of two and one sign per coordinate")
    terms = [(j, s*v) for j, (s, v) in enumerate(zip(signs, x)) if v]
    return tuple(sum((-v if (i & j).bit_count() & 1 else v)
                     for j, v in terms) for i in range(d))


def coherence(x):
    """Return d times the squared peak divided by the energy."""
    x = _vector(x)
    energy = _dot(x, x)
    if not energy:
        raise ValueError("zero vector has no coherence")
    return len(x) * max(map(abs, x))**2 / energy


def tail_bound(d, threshold, r):
    """Upper bound on Pr[coherence(H D x) >= threshold] for fixed x != 0.

    For independent unbiased signs, only even multiplicities survive in
    each row's 2r-th moment. Pairings cover those terms with multiplicity
    at least one, giving (2r-1)!! ||x||_2^(2r). Apply Markov and a union
    bound over rows. No independence between rows is needed.
    """
    threshold, = _vector((threshold,))
    if (type(d) is not int or d < 1 or d & (d - 1) or threshold <= 0
            or type(r) is not int or r < 1):
        raise ValueError("invalid dimension, threshold or moment order")
    return min(F(1), d * prod(range(1, 2*r, 2)) / threshold**r)


def _grid(x, bits):
    if type(bits) is not int or bits not in (2, 4):
        raise ValueError("expected 2 or 4 bits")
    qmax = (1 << (bits - 1)) - 1
    for j in range(0, len(x), 32):
        block = x[j:j+32]
        peak = max(map(abs, block))
        scale = peak / qmax
        for v in block:
            if not v or abs(v) == peak:
                yield v, F(0)
            else:
                magnitude = (abs(v) / scale + F(1, 2)) // 1
                yield (-magnitude if v < 0 else magnitude) * scale, scale / 2


def quantize(x, bits):
    """Symmetric max-absolute groups of 32, nearest with ties away from zero."""
    return tuple(v for v, _ in _grid(_vector(x), bits))


def envelope(key, query, bits, signs=None):
    """Bound key and score errors in the input frame, query unquantized.

    A pre-rotation key takes an inverse-rotated query. With signs, encode in
    the transformed frame and use its scaled isometry for both arguments.
    The squared norm change (||decoded|| - ||key||)^2 is at most error_sq.
    """
    x, q = _vector(key), _vector(query)
    target = _dot(x, q)
    factor = 1
    if signs is not None:
        signs = tuple(signs)
        x, q = hd(x, signs), hd(q, signs)
        factor = len(x)
        _check(_dot(x, q) == factor * target, "Walsh score identity")
    decoded, radii = zip(*_grid(_vector(x), bits))
    errors = tuple(a - b for a, b in zip(decoded, x))
    err2 = _dot(errors, errors) / factor
    budget = _dot(radii, radii) / factor
    dot_error = _dot(decoded, q) / factor - target
    dot_bound = _dot(radii, map(abs, q)) / factor
    energy_error = (_dot(decoded, decoded) - _dot(x, x)) / factor
    energy_bound = 2 * _dot(radii, map(abs, x)) / factor + budget
    _check(all(abs(e) <= b for e, b in zip(errors, radii)), "quantization radius")
    _check(err2 <= budget and abs(dot_error) <= dot_bound, "score or key bound")
    _check(abs(energy_error) <= energy_bound, "squared norm bound")
    return dict(error_sq=err2, error_sq_bound=budget,
                dot_error=dot_error, dot_abs_bound=dot_bound,
                energy_error=energy_error, energy_abs_bound=energy_bound)


def _rotations():
    frequencies = tuple(cayley(a, b) for a, b in ((2, 1), (5, -2), (12, 5)))
    h = (F(3, 2), -2, F(5, 7))
    rows = [(j, 1-j, j % 3) for j in range(6)]
    key = tuple(_dot(row, h) for row in rows)
    bias = (7, 2, -3, F(-1, 5), 1, 0)
    biased = tuple(x + y for x, y in zip(key, bias))
    positions = (-257, -1, 0, 1, 37, 1024)
    for n in positions:
        full = rope(biased, frequencies, n)
        split = tuple(x + b for x, b in zip(rope(key, frequencies, n),
                                             rope(bias, frequencies, n)))
        _check(full == split, "bias linearity")
        _check(_dot(full, full) == _dot(biased, biased), "orthogonality")
        for m in positions:
            for r in frequencies:
                _check(compose(phase(r, -m), phase(r, n)) == phase(r, n-m),
                       "relative rotation")
            left = _dot(rope(bias, frequencies, m), full)
            right = _dot(bias, rope(biased, frequencies, n-m))
            _check(left == right, "relative score")
    return dict(frequencies=[[str(c), str(s)] for c, s in frequencies],
                offsets=positions, relative_pairs=len(positions)**2,
                bias_drift=0, relative_score_drift=0, extra_bits_per_cached_key=0)


def _order(bits):
    r = (cayley(2, 1),)
    q = (1, 0)
    result = {}
    for key, label in (((35, 0), "axis"), ((21, -28), "inverse_axis")):
        pre = envelope(key, rope(q, r, -1), bits)
        post = envelope(rope(key, r, 1), q, bits)
        first, second = (pre, post) if label == "axis" else (post, pre)
        _check(first["error_sq"] == 0 < second["error_sq"], "order witness")
        result[label] = {"pre": pre, "post": post}
    # Two identical raw tokens at positions 0 and 1. Each channel has a
    # separate scale computed across time, instead of across coordinates.
    raw = ((35, 0), (35, 0))
    rotated = tuple(rope(x, r, j) for j, x in enumerate(raw))

    def channels(rows):
        return tuple(zip(*(quantize(col, bits) for col in zip(*rows))))

    pre = rope(channels(raw)[1], r, 1)
    post = channels(rotated)[1]
    _check(pre == rotated[1] != post, "channel order witness")
    result["channel_post_dot_error"] = post[0] - pre[0]
    return result


def _spread(d):
    ones = (1,) * d
    signs = tuple(-1 if i == 33 else 1 for i in range(d))
    spike = tuple(35 if i == 33 else 0 for i in range(d))
    flat = hd(spike, signs)
    _check(coherence(spike) == d and coherence(flat) == 1, "spike collapse")
    _check(_dot(flat, flat) == d * _dot(spike, spike), "Walsh energy")
    row = tuple((-1)**((i & 13).bit_count()) for i in range(d))
    for pattern in (ones, signs):
        adversary = tuple(v*s for v, s in zip(row, pattern))
        _check(hd(adversary, pattern) == tuple(d if i == 13 else 0
                                               for i in range(d)), "Walsh adversary")
    key = tuple(35 if i in (0, 32) else 2 if i in (1, 33) else 0 for i in range(d))
    query = tuple(int(i in (1, 33)) for i in range(d))
    result = dict(spike_peak_ratio_sq=F(1, d), adversarial_coherence=d,
                  probability_coherence_ge_24=tail_bound(d, 24, 12))
    for bits in (2, 4):
        raw = envelope(key, query, bits)
        plain = envelope(key, query, bits, ones)
        signed = envelope(key, query, bits, signs)
        _check(raw["error_sq"] == 8 and signed["error_sq"] == 0, "spread witness")
        result[str(bits)] = dict(raw=raw, walsh=plain, signed=signed)
    return result


def report():
    """Return deterministic, JSON-compatible certificates and counterexamples."""
    fixed = (9,) + (1,)*63
    _check(hd(fixed, (1,)*64) == tuple(8*v for v in fixed), "fixed point")
    count = sum(coherence(hd((1,)*8, signs)) == 8
                for signs in product((-1, 1), repeat=8))
    _check(F(count, 256) <= tail_bound(8, 8, 4), "enumerated tail")

    def encode(value):
        if isinstance(value, F):
            return str(value)
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        return value

    return encode(dict(rope=_rotations(),
                       order={str(b): _order(b) for b in (2, 4)},
                       spread={str(d): _spread(d) for d in (64, 128)},
                       fixed_coherence_64=coherence(fixed),
                       probability_coherence_eq_8=F(count, 256)))
