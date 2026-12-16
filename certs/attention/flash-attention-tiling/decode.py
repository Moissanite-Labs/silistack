"""Split-KV reduction. A leaf is a split index, a node is a tuple of children."""

from fractions import Fraction
from operator import mul


def partials(query, keys, values, base, offset, visible, cuts):
    """Summarize contiguous KV ranges independently, including invisible ones."""
    base = Fraction(base)
    if base <= 0 or len(keys) != len(values) or not 0 <= visible <= len(keys):
        raise ValueError("invalid base, KV length or visible prefix")
    if any(len(key) != len(query) for key in keys):
        raise ValueError("incompatible dot product dimensions")
    bounds = (0, *cuts, len(keys))
    states = []
    for a, b in zip(bounds, bounds[1:]):
        if type(b) is not int or b <= a:
            raise ValueError("splits must partition the keys")
        end = min(b, visible)
        if a >= end:
            states.append(None)
            continue
        logits = [offset + sum(map(mul, query, key)) for key in keys[a:end]]
        peak = max(logits)
        factors = [base ** (s - peak) for s in logits]
        vector = tuple(sum(map(mul, factors, column))
                       for column in zip(*values[a:end], strict=True))
        states.append((peak, sum(factors), vector))
    return states


def merge(children, base):
    base = Fraction(base)
    if base <= 0:
        raise ValueError("expected positive base")
    active = [s for s in children if s is not None]
    if not active:
        return None
    maximum = max(s[0] for s in active)
    ell = Fraction(0)
    u = [Fraction(0)] * len(active[0][2])
    for m, mass, vector in active:
        if len(vector) != len(u):
            raise ValueError("inconsistent state widths")
        denominator = base ** (maximum - m)
        ell += mass / denominator
        for t, x in enumerate(vector):
            u[t] += x / denominator
    return maximum, ell, tuple(u)


def evaluate(states, tree, base):
    """Require a permutation of all split indices, even for empty splits."""
    remaining = set(range(len(states)))

    def visit(node):
        if type(node) is int:
            if node not in remaining:
                raise ValueError("duplicate or unknown split")
            remaining.remove(node)
            return states[node]
        if not isinstance(node, tuple) or len(node) < 2:
            raise ValueError("expected at least two children")
        return merge((visit(child) for child in node), base)

    state = visit(tree)
    if remaining or state is None:
        raise ValueError("missing split or empty row")
    m, ell, u = state
    return m, ell, u, tuple(Fraction(x) / ell for x in u)
