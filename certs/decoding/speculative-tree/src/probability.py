"""Finite exact rejection sampling and homogeneous speculative chains."""

from fractions import Fraction
from typing import NamedTuple


def unit(x):
    """Admit only exact inputs. In particular, True is not a probability."""
    if type(x) not in (int, Fraction) or not 0 <= x <= 1:
        raise ValueError("expected a rational probability")
    return Fraction(x)


def distribution(xs):
    ps = tuple(map(unit, xs))
    if sum(ps) != 1:
        raise ValueError("distribution must sum to one")
    return ps


class Coupling(NamedTuple):
    accept: tuple     # Conditional on a proposal (zero on impossible proposals)
    joint: tuple      # Unconditional accepted mass by token
    beta: Fraction
    tv: Fraction
    residual: tuple   # All zeros when the rejection branch is unreachable
    marginal: tuple


def couple(target, draft):
    """Compute each branch, including null events, and check both identities."""
    p, q = distribution(target), distribution(draft)
    if len(p) != len(q):
        raise ValueError("vocabulary mismatch")
    pairs = tuple(zip(p, q))
    accept = tuple(min(1, a / b) if b else 0 for a, b in pairs)
    joint = tuple(b * t for b, t in zip(q, accept))
    beta = sum(joint)
    tv = sum(abs(a - b) for a, b in pairs) / 2
    deficit = tuple(max(a - b, 0) for a, b in pairs)
    z = sum(deficit)
    residual = tuple(d / z if z else Fraction(0) for d in deficit)
    marginal = tuple(m + (1 - beta) * r for m, r in zip(joint, residual))
    if joint != tuple(min(a, b) for a, b in pairs) or beta != 1 - tv or z != tv:
        raise ArithmeticError("invalid acceptance identity")
    if marginal != p or sum(residual) != int(z > 0):
        raise ArithmeticError("invalid output law")
    return Coupling(accept, joint, beta, tv, residual, marginal)


def chain(alpha, k):
    """Expected tokens emitted, counting the correction or bonus exactly once."""
    a = unit(alpha)
    if type(k) is not int or k < 0:
        raise ValueError("draft depth must be a nonnegative integer")
    if a == 1:
        return Fraction(k + 1)
    return (1 - a ** (k + 1)) / (1 - a)


def branch_masses(parents, tokens, laws):
    """Map each outgoing token to its accepted mass, without renormalizing.

    laws[i] is a (target, draft) pair at an internal context and None at a leaf.
    """
    n = len(parents)
    if n == 0 or len(tokens) != n or len(laws) != n:
        raise ValueError("tree shape mismatch")
    if any(type(x) is not int for x in (*parents, *tokens)) or parents[0] != -1 or tokens[0] < 0:
        raise ValueError("invalid tree indices")
    groups = [{} for _ in parents]
    for i in range(1, n):
        parent, token = parents[i], tokens[i]
        if not 0 <= parent < i or token < 0 or token in groups[parent]:
            raise ValueError("invalid parent or sibling label")
        groups[parent][token] = i
    out = [Fraction(1)] * n
    for group, pair in zip(groups, laws):
        if not group:
            if pair is not None:
                raise ValueError("leaf has no draft law")
            continue
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("internal context requires two distributions")
        joint = couple(*pair).joint
        for token, i in group.items():
            if token >= len(joint):
                raise ValueError("token outside vocabulary")
            out[i] = joint[token]
    return tuple(out)
