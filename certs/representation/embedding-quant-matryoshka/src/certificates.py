"""Exact retrieval certificates. Coordinates must be integers or Fractions."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isqrt
from typing import Sequence

LADDER = (16, 32, 64, 128, 256)
Scalar = int | Fraction
Vector = Sequence[Scalar]


def _exact(x: Scalar) -> Scalar:
    if type(x) not in (int, Fraction):
        raise ValueError("expected an integer or Fraction")
    return x


def _same(x: Vector, y: Vector) -> None:
    if not x or len(x) != len(y):
        raise ValueError("expected equal nonzero dimensions")


def dot(x: Vector, y: Vector) -> Scalar:
    _same(x, y)
    return sum(_exact(a) * _exact(b) for a, b in zip(x, y))


def energy(x: Vector) -> Scalar:
    """Squared norm, including the empty tail at full dimension."""
    return sum(_exact(t) ** 2 for t in x)


def difference(x: Vector, y: Vector) -> tuple[Scalar, ...]:
    _same(x, y)
    return tuple(_exact(a) - _exact(b) for a, b in zip(x, y))


def energy_ladder(x: Vector, widths: Sequence[int] = LADDER) -> tuple[Scalar, ...]:
    if not widths or widths[-1] != len(x):
        raise ValueError("ladder must end at full dimension")
    start = 0
    total = 0
    result = []
    for stop in widths:
        if type(stop) is not int or stop <= start:
            raise ValueError("prefix lengths must be positive and increasing")
        total += energy(x[start:stop])
        result.append(total)
        start = stop
    return tuple(result)


def sufficient(delta: Scalar, query_tail: Scalar, diff_tail: Scalar) -> bool:
    """The two tail inputs are trusted squared norms, in the same units as the gap."""
    if _exact(query_tail) < 0 or _exact(diff_tail) < 0:
        raise ValueError("negative squared norm")
    return _exact(delta) > 0 and delta ** 2 > query_tail * diff_tail


def pair_terms(q: Vector, x: Vector, y: Vector, d: int) -> tuple[Scalar, ...]:
    """Offline audit. Return the prefix gap, both tail energies and the full gap."""
    _same(q, x)
    if type(d) is not int or not 1 <= d <= len(q):
        raise ValueError("invalid prefix length")
    diff = difference(x, y)
    delta = dot(q[:d], diff[:d])
    qt = energy(q[d:])
    dt = energy(diff[d:])
    full = dot(q, diff)
    if (full - delta) ** 2 > qt * dt:
        raise ArithmeticError("tail violates Cauchy-Schwarz")
    if sufficient(delta, qt, dt) and full <= 0:
        raise ArithmeticError("certified order reversed")
    return delta, qt, dt, full


@dataclass(frozen=True)
class Tails:
    """Offline metadata. Pair energies follow lexicographic unordered index pairs."""

    d: int
    dimension: int
    query: Scalar
    pairs: tuple[Scalar, ...]


def prepare_tails(q: Vector, docs: Sequence[Vector], d: int) -> Tails:
    if type(d) is not int or not 1 <= d <= len(q) or len(docs) < 2:
        raise ValueError("invalid prefix or corpus size")
    for doc in docs:
        _same(q, doc)
    pairs = tuple(energy(difference(x[d:], y[d:])) if d < len(q) else 0
                  for x, y in combinations(docs, 2))
    return Tails(d, len(q), energy(q[d:]), pairs)


def prefix_topk(q: Vector, docs: Sequence[Vector], k: int,
                tails: Tails, *, ordered: bool = False) -> tuple[int, ...] | None:
    """Accept prefixes only. Certify set membership, returning indices in prefix order.

    Metadata must correspond to this query, document order and prefix width.
    Set ordered=True to certify every pair within the returned set as well.
    None means that at least one required comparison is inconclusive.
    """
    if type(ordered) is not bool:
        raise ValueError("ordered must be a boolean")
    n = len(docs)
    if type(k) is not int or not 1 <= k < n:
        raise ValueError("expected 1 <= k < corpus size")
    if (type(tails.d) is not int or type(tails.dimension) is not int
            or not 1 <= len(q) == tails.d <= tails.dimension
            or len(tails.pairs) != n * (n - 1) // 2):
        raise ValueError("inconsistent metadata dimensions")
    scores = [dot(q, doc) for doc in docs]
    winners = tuple(sorted(range(n), key=scores.__getitem__, reverse=True)[:k])
    chosen = set(winners)
    for (i, j), dt in zip(combinations(range(n), 2), tails.pairs):
        if _exact(dt) < 0:
            raise ValueError("negative pair energy")
        if (i in chosen) == (j in chosen):
            if not ordered or i not in chosen:
                continue
            a, b = (i, j) if scores[i] >= scores[j] else (j, i)
        else:
            a, b = (i, j) if i in chosen else (j, i)
        if not sufficient(scores[a] - scores[b], tails.query, dt):
            return None
    return winners


def _codes(x: Sequence[int], alphabet: tuple[int, ...]) -> None:
    if not x or any(type(t) is not int or t not in alphabet for t in x):
        raise ValueError("invalid quantized vector")


def sign_bits(x: Vector) -> int:
    """Pack coordinate zero at the least significant bit. Zero maps to +1."""
    if not x:
        raise ValueError("empty signature")
    return sum(1 << i for i, t in enumerate(x) if _exact(t) >= 0)


def binary_dot(u: Sequence[int], v: Sequence[int]) -> int:
    _same(u, v)
    _codes(u, (-1, 1))
    _codes(v, (-1, 1))
    h = (sign_bits(u) ^ sign_bits(v)).bit_count()
    return len(u) - 2 * h


def planes(x: Sequence[int]) -> tuple[int, int]:
    _codes(x, (-1, 0, 1))
    pos = sum(1 << i for i, t in enumerate(x) if t == 1)
    neg = sum(1 << i for i, t in enumerate(x) if t == -1)
    return pos, neg


def intersections(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
    _same(a, b)
    p, n = planes(a)
    r, s = planes(b)
    return ((p & r).bit_count(), (n & s).bit_count(),
            (p & s).bit_count(), (n & r).bit_count())


def ternary_dot(a: Sequence[int], b: Sequence[int]) -> int:
    pp, nn, pn, np = intersections(a, b)
    return pp + nn - pn - np


def asymmetric(q: Sequence[int], doc: Sequence[int]) -> tuple[int, int]:
    """Return the exact signed score and its tight, query-specific absolute bound."""
    _same(q, doc)
    _codes(doc, (-1, 1))
    if any(type(t) is not int or not -128 <= t <= 127 for t in q):
        raise ValueError("query outside int8")
    bits = sign_bits(doc)
    selected = sum(t for i, t in enumerate(q) if bits & (1 << i))
    return 2 * selected - sum(q), sum(abs(t) for t in q)


def hadamard(x: Vector) -> tuple[Fraction, ...]:
    """Normalized Sylvester transform in rational dimensions 1, 4, 16, ..."""
    size = len(x)
    scale = isqrt(size)
    if not size or size & (size - 1) or scale * scale != size:
        raise ValueError("dimension must be a power of four")
    out = [_exact(t) for t in x]
    step = 1
    while step < size:
        for base in range(0, size, 2 * step):
            for j in range(base, base + step):
                a, b = out[j], out[j + step]
                out[j], out[j + step] = a + b, a - b
        step *= 2
    return tuple(Fraction(t, scale) for t in out)
