"""Exact online attention for one query. The score lattice may have any origin."""

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

Q = Fraction
Vector = tuple[Q, ...]


def _rational(x):
    if type(x) not in (int, Q):
        raise ValueError("expected int or Fraction")
    return Q(x)


def _base(base):
    base = _rational(base)
    if base <= 1:
        raise ValueError("base must exceed one")
    return base


def _scale(base, gap):
    gap = _rational(gap)
    if gap.denominator != 1:
        raise ValueError("scores must differ by integers")
    return base ** gap.numerator


@dataclass(frozen=True)
class Mask:
    """Intersect a causal prefix, a trailing window with sinks, and allowed blocks."""

    query: int | None = None
    window: int | None = None
    sinks: int = 0
    block_size: int = 1
    blocks: frozenset[int] | None = None

    def __post_init__(self):
        if self.query is not None and type(self.query) is not int:
            raise ValueError("query must be an integer")
        if self.window is not None and (
            self.query is None or type(self.window) is not int or self.window < 1
        ):
            raise ValueError("a positive window requires a query")
        if type(self.sinks) is not int or self.sinks < 0:
            raise ValueError("invalid sink count")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("invalid block size")
        if self.blocks is not None and (
            type(self.blocks) is not frozenset
            or any(type(k) is not int or k < 0 for k in self.blocks)
        ):
            raise ValueError("expected a frozen set of nonnegative block indices")

    def allows(self, j):
        if self.query is not None and j > self.query:
            return False
        if self.window is not None and j >= self.sinks and j <= self.query - self.window:
            return False
        return self.blocks is None or j // self.block_size in self.blocks


class State(NamedTuple):
    m: Q | None
    ell: Q
    o: Vector


class Backward(NamedTuple):
    p: Vector
    dp: Vector
    D: Q
    ds: Vector


def identity(d):
    if type(d) is not int or d < 1:
        raise ValueError("expected a positive value dimension")
    return State(None, Q(0), (Q(0),) * d)


def _check_state(state):
    if not state.o or type(state.ell) not in (int, Q) or any(
        type(x) not in (int, Q) for x in state.o
    ):
        raise ValueError("expected exact sums")
    if state.m is None:
        if state.ell != 0 or any(state.o):
            raise ValueError("invalid identity")
    elif type(state.m) not in (int, Q) or state.ell <= 0:
        raise ValueError("invalid maximum or mass")


def merge(a, b, base=2):
    """Combine summaries from the same score lattice, base and value dimension."""
    base = _base(base)
    _check_state(a)
    _check_state(b)
    if len(a.o) != len(b.o):
        raise ValueError("inconsistent value dimension")
    if a.m is None:
        return b
    if b.m is None:
        return a
    m = max(a.m, b.m)
    left = _scale(base, a.m - m)
    right = _scale(base, b.m - m)
    ell = a.ell * left + b.ell * right
    o = tuple(x * left + y * right for x, y in zip(a.o, b.o, strict=True))
    return State(m, ell, o)


def _shape(scores, values, mask):
    if not scores or len(scores) != len(values) or not isinstance(mask, Mask):
        raise ValueError("expected aligned, nonempty rows and a mask")
    d = len(values[0])
    if not d or any(len(v) != d for v in values):
        raise ValueError("ragged or zero-dimensional values")
    origin = _rational(scores[0])
    for s in scores:
        if (_rational(s) - origin).denominator != 1:
            raise ValueError("non-integral score gap")
    for row in values:
        for x in row:
            _rational(x)
    return d


def _tile(scores, values, mask, start, stop, base, d):
    active = [j for j in range(start, stop) if mask.allows(j)]
    if not active:
        return identity(d)
    m = max(Q(scores[j]) for j in active)
    ell = Q(0)
    o = [Q(0)] * d
    for j in active:
        weight = _scale(base, scores[j] - m)
        ell += weight
        for k in range(d):
            o[k] += weight * values[j][k]
    return State(m, ell, tuple(o))


def tile(scores, values, mask, start, stop, base=2):
    """Summarize the half-open range [start, stop) using global key indices."""
    d = _shape(scores, values, mask)
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(scores):
        raise ValueError("tile outside row")
    return _tile(scores, values, mask, start, stop, _base(base), d)


def reduce_tiles(states, tree, base=2):
    base = _base(base)
    if tree == "linear":
        stream = iter(states)
        out = next(stream, None)
        if out is None:
            raise ValueError("no tiles")
        _check_state(out)
        for state in stream:
            out = merge(out, state, base)
        return out
    if tree != "split":
        raise ValueError("unknown reduction tree")
    level = list(states)
    if not level:
        raise ValueError("no tiles")
    if len(level) == 1:
        _check_state(level[0])
    while len(level) > 1:
        pairs = [merge(level[j], level[j + 1], base) for j in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            pairs.append(level[-1])
        level = pairs
    return level[0]


def forward(scores, values, mask, widths, tree, base=2):
    """Repeat a width pattern and clip the final tile at the end of the row."""
    d = _shape(scores, values, mask)
    base = _base(base)
    if not widths or any(type(w) is not int or w <= 0 for w in widths):
        raise ValueError("expected positive tile widths")

    def summaries():
        start = i = 0
        while start < len(scores):
            stop = min(start + widths[i % len(widths)], len(scores))
            yield _tile(scores, values, mask, start, stop, base, d)
            start = stop
            i += 1

    return reduce_tiles(summaries(), tree, base)


def normalize(state):
    _check_state(state)
    if state.m is None:
        raise ValueError("undefined attention for an empty row")
    mass = Q(state.ell)
    return tuple(x / mass for x in state.o)


def _dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Q(0))


def backward(scores, values, mask, state, grad, base=2):
    """Recompute probabilities from a matching forward state. ds is in natural-log units."""
    d = _shape(scores, values, mask)
    base = _base(base)
    if len(grad) != d or len(state.o) != d:
        raise ValueError("gradient dimension mismatch")
    grad = tuple(_rational(x) for x in grad)
    D = _dot(grad, normalize(state))
    p = tuple(
        _scale(base, s - state.m) / state.ell if mask.allows(j) else Q(0)
        for j, s in enumerate(scores)
    )
    dp = tuple(_dot(row, grad) for row in values)
    ds = tuple(prob * (g - D) for prob, g in zip(p, dp, strict=True))
    return Backward(p, dp, D, ds)
