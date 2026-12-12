"""Exact block rotations, affine decomposition and rational frequency schedules.

A head contains one adjacent coordinate pair per band. A flat vector can hold
several consecutive heads sharing that schedule. All scalar inputs must be
ints or Fractions. Positions are signed integers.
"""

from fractions import Fraction
from math import gcd


def _q(value):
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    raise TypeError("expected an int or Fraction")


def _position(value):
    if type(value) is not int:
        raise TypeError("expected an integer position")
    return value


def _vector(values):
    result = tuple(_q(x) for x in values)
    if not result:
        raise ValueError("empty vector")
    return result


def _rows(matrix):
    rows = tuple(map(_vector, matrix))
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected a nonempty rectangular matrix")
    return rows


def _unit(t):
    n, d = _q(t).as_integer_ratio()
    a, b, z = d * d - n * n, 2 * n * d, d * d + n * n
    g = gcd(a, b)
    return a // g, b // g, z // g


def circle(t):
    """The unit point at angle 2 atan(t)."""
    a, b, z = _unit(t)
    return Fraction(a, z), Fraction(b, z)


def homogeneous(t, m):
    """Return integer (u,v,d) for (cos(mθ),sin(mθ)) = (u/d,v/d).

    Track T_k and T_{k+1} using the Chebyshev product identity
    2 T_i T_j = T_{i+j} + T_{|i-j|}. Each position bit doubles k
    and optionally increments it. No floating-point angle is formed.
    """
    _position(m)
    a, b, z = _unit(t)
    if not b or not m:
        return 1, 0, 1

    # With x = a/z, keep u = d*T_k(x), w = d*z*T_{k+1}(x), d = z**k.
    u, w, d = 1, a, 1
    for bit in bin(abs(m))[2:]:
        squared = d * d
        middle = 2 * u * w - a * squared
        if bit == "0":
            u, w, d = 2 * u * u - squared, middle, squared
        else:
            u, w, d = middle, 2 * w * w - z * z * squared, z * squared
    # sin(kθ) sin(θ) = cos(kθ) cos(θ) - cos((k+1)θ).
    v, remainder = divmod(a * u - w, b)
    if remainder:
        raise ArithmeticError("inexact sine reconstruction")
    return u, v if m > 0 else -v, d


def power(t, m):
    """Evaluate the signed m-th power of a rational circle point."""
    a, b, z = homogeneous(t, m)
    return Fraction(a, z), Fraction(b, z)


def _apply(x, blocks):
    if len(x) % (2 * len(blocks)):
        raise ValueError("incomplete head")
    out = []
    for i in range(0, len(x), 2):
        c, s = blocks[(i // 2) % len(blocks)]
        u, v = x[i:i + 2]
        out.extend((c * u - s * v, s * u + c * v))
    return tuple(out)


def rotate(x, bands, m):
    """Apply the same position m to every head in x."""
    return _apply(_vector(x), tuple(power(t, m) for t in _vector(bands)))


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def dot(x, y):
    return _dot(_vector(x), _vector(y))


def norm2(x):
    x = _vector(x)
    return _dot(x, x)


def frobenius2(matrix):
    return sum(_dot(row, row) for row in _rows(matrix))


def _add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def fold(codes, scales):
    """Fold one positive rational scale per output row into integer weights."""
    rows = tuple(tuple(row) for row in codes)
    if any(type(code) is not int for row in rows for code in row):
        raise TypeError("weight codes must be integers")
    scales = _vector(scales)
    if any(scale <= 0 for scale in scales):
        raise ValueError("expected positive row scales")
    return tuple(tuple(scale * code for code in row)
                 for row, scale in zip(_rows(rows), scales, strict=True))


def project(w, h, b=None):
    """Apply a rectangular rational linear map with optional bias."""
    h = _vector(h)
    result = tuple(_dot(row, h) for row in _rows(w))
    return result if b is None else _add(result, _vector(b))


def affine(w, h, b, bands, m):
    """Return R(Wh+b) and R(Wh)+R(b) for the same effective weights.

    Rational row scales, or other linear factors, may already be folded
    into w. The equality makes no claim about rounding an activation.
    """
    w, h, b, bands = _rows(w), _vector(h), _vector(b), _vector(bands)
    joint = rotate(project(w, h, b), bands, m)
    split = _add(rotate(project(w, h), bands, m), rotate(b, bands, m))
    return joint, split


def _overlap(left, right):
    # Form R_left^T R_right from the two absolute positions. Delay reducing
    # large rational components until the common shift has cancelled.
    a, b, z = left
    c, s, d = right
    denom = z * d
    return Fraction(a * c + b * s, denom), Fraction(a * s - b * c, denom)


def scores(q, k, bands, positions, shift=0):
    """Full score matrix for one batch item, summed over heads.

    Entry i,j is <R_{p_i+shift} q_i, R_{p_j+shift} k_j>. The common
    shift preserves the entire matrix and hence its Frobenius norm.
    """
    q, k, bands = _rows(q), _rows(k), _vector(bands)
    positions, shift = tuple(map(_position, positions)), _position(shift)
    if len(q) != len(k) or len(q) != len(positions) or len(q[0]) != len(k[0]):
        raise ValueError("query, key and position shapes disagree")
    blocks = [tuple(homogeneous(t, p + shift) for t in bands) for p in positions]
    result = []
    for row, left in zip(q, blocks, strict=True):
        values = []
        for key, right in zip(k, blocks, strict=True):
            overlap = tuple(_overlap(a, b) for a, b in zip(left, right, strict=True))
            values.append(_dot(row, _apply(key, overlap)))
        result.append(tuple(values))
    return tuple(result)


def _ordered(bands):
    bands = _vector(bands)
    if bands[-1] <= 0 or any(a <= b for a, b in zip(bands, bands[1:])):
        raise ValueError("bands must be positive and strictly decreasing")
    return bands


def ntk(bands, ratio):
    """Increase a geometric base by the rational per-band factor ratio."""
    bands, ratio = _ordered(bands), _q(ratio)
    if ratio < 1:
        raise ValueError("ratio must be at least one")
    return _ordered(t / ratio**i for i, t in enumerate(bands))


def ramp(bands, lo, hi):
    """Interpolation weights increasing with the rational wavelength proxy 1/t."""
    bands, lo, hi = _ordered(bands), _q(lo), _q(hi)
    if not 0 <= lo < hi:
        raise ValueError("expected 0 <= lo < hi")
    return tuple(max(Fraction(0), min(Fraction(1), (1 / t - lo) / (hi - lo)))
                 for t in bands)


def yarn(bands, scale, weights):
    """Interpolate t between unscaled and stretched bands in the rational chart."""
    bands, scale, weights = _ordered(bands), _q(scale), _vector(weights)
    if scale < 1:
        raise ValueError("scale must be at least one")
    if weights[0] < 0 or weights[-1] > 1 or any(
        a > b for a, b in zip(weights, weights[1:])
    ):
        raise ValueError("weights must be nondecreasing in [0,1]")
    return _ordered(t * (1 - r + r / scale)
                    for t, r in zip(bands, weights, strict=True))


def witnesses():
    """Small counterexamples, including a long-range scaling-induced collision."""
    q, k = (1, 2), (2, -1)

    def score(t, n):
        return dot(q, rotate(k, (t,), n))

    periodic = (7, 32775)
    distant = (1, 8193)
    # At t=2 the denominator is a power of 5. Unequal residues mod 11
    # prove distinct rational scores before the naive t -> t/2 scaling.
    unscaled = tuple(score(2, n) for n in distant)
    residues = tuple(x.numerator * pow(x.denominator, -1, 11) % 11 for x in unscaled)
    scaled = Fraction(2) / 2
    c, s = Fraction(3, 5), Fraction(3, 5)
    t = Fraction(1, 2)

    def nonlinear(m, n):
        return dot(rotate(q, (t,), m * m), rotate(k, (t,), n * n))

    return {
        "periodic": (*periodic, *(score(1, n) for n in periodic)),
        "scaled": (*distant, *(score(scaled, n) for n in distant), *residues),
        "nonunit": (c, s, c * c + s * s - 1),
        "nonlinear": (nonlinear(0, 1), nonlinear(1, 2)),
        "bad_ramp": (0, Fraction(3, 4), Fraction(1, 4), 1),
    }
