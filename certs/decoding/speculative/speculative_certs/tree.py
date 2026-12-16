"""Exact emitted lengths and regular-tree throughput under a linear draft cost."""

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import count, repeat

from .coupling import Weights, couple, distribution, multi_draft

Node = tuple[Weights, Iterable[Weights]]
Policy = Callable[[int, Hashable], Node]
Transition = Callable[[int, Hashable, int, int], Hashable]
Matrix = Sequence[Sequence[Fraction | int]]
_ONE = Fraction(1)


def _natural(n: int) -> int:
    if type(n) is not int or n < 0:
        raise ValueError("expected a nonnegative integer")
    return n


def _rational(x: Fraction | int) -> Fraction:
    if type(x) not in (Fraction, int):
        raise TypeError("expected int or Fraction")
    return Fraction(x)


def iid_expected(alpha: Fraction | int, depth: int) -> Fraction:
    """Expected emitted tokens, including one recovery or bonus token."""
    a = _rational(alpha)
    if not 0 <= a <= 1:
        raise ValueError("acceptance must lie in [0, 1]")
    n = _natural(depth) + 1
    return Fraction(n) if a == 1 else (1 - a**n) / (1 - a)


@dataclass(frozen=True, slots=True)
class LengthLaw:
    """survival[d] is the probability of taking at least d draft edges."""

    survival: tuple[Fraction, ...]

    @property
    def pmf(self) -> tuple[Fraction, ...]:
        """Masses for lengths 1 through depth + 1, in order."""
        return tuple(x - y for x, y in zip(self.survival, self.survival[1:] + (0,)))

    @property
    def expected(self) -> Fraction:
        return sum(self.survival, Fraction())


def _last_token(level, state, branch, token):
    return token


def tree_law(depth: int, policy: Policy, *, start: Hashable = 0,
             transition: Transition = _last_token) -> LengthLaw:
    """Propagate unconditional path mass, merging equal future states.

    policy(level, state) returns the target and ordered proposals at a node.
    Only reachable states are queried. Each proposal law must hold conditional
    on earlier rejections. transition(level, state, branch, token) maps accepted
    edges to child states. By default the next state is the accepted token.
    Branch-dependent states may encode different draft subtrees. The target
    conditional must remain consistent for a given emitted prefix.
    """
    live = {start: _ONE}
    survival = [_ONE]
    for level in range(_natural(depth)):
        children = defaultdict(Fraction)
        stopped = Fraction()
        for state, mass in live.items():
            step = multi_draft(*policy(level, state))
            stopped += mass * step.rejection
            for branch, row in enumerate(step.by_draft):
                for token, prob in enumerate(row):
                    if prob:
                        child = transition(level, state, branch, token)
                        children[child] += mass * prob
        live = children
        survival.append(sum(live.values(), Fraction()))
        if survival[-1] + stopped != survival[-2]:
            raise ArithmeticError("path probability is not conserved")
    return LengthLaw(tuple(survival))


def markov_law(layers: Sequence[tuple[Matrix, Matrix]], start: int = 0) -> LengthLaw:
    """Each time step supplies target and single-draft transition matrices."""
    _natural(start)
    if any(len(pair) != 2 for pair in layers):
        raise ValueError("expected a target and a draft matrix")
    if layers:
        size = len(layers[0][0])
        if start >= size:
            raise ValueError("unknown initial state")
        for pair in layers:
            for matrix in pair:
                if len(matrix) != size or any(len(distribution(r)) != size for r in matrix):
                    raise ValueError("expected square matrices of a common size")

    def policy(t, state):
        p, q = layers[t]
        return p[state], (q[state],)

    return tree_law(len(layers), policy, start=start)


@dataclass(frozen=True, slots=True)
class Plan:
    k: int
    depth: int
    nodes: int
    expected: Fraction
    score: Fraction


_BASELINE = Plan(0, 0, 0, _ONE, _ONE)


def _best_depth(k: int, cost: Fraction, gains: Iterable[Fraction]) -> Plan:
    """Adding level d gains survival[d] and costs c k**d.

    Successive gains decrease weakly and costs increase weakly. Once a
    marginal gain cannot improve the average, no longer prefix can beat it.
    """
    best = Plan(k, 0, 0, _ONE, _ONE)
    for depth, gain in enumerate(gains, 1):
        nodes = k * (best.nodes + 1)
        expected = best.expected + gain
        score = expected / (1 + cost * nodes)
        if score <= best.score:
            break
        best = Plan(k, depth, nodes, expected, score)
    return best


def optimal_bounded(cost: Fraction | int, max_width: int, max_depth: int,
                    policy: Callable[[int, int, Hashable], Node], *,
                    start: Hashable = 0, transition: Transition = _last_token) -> Plan:
    """Optimize over full regular trees with a depth-independent prefix policy.

    policy(k, level, state) supplies exactly k proposals. Costs include all
    proposed edges, even on unused paths. Ties favor smaller k, then depth.
    """
    c = _rational(cost)
    if c < 0:
        raise ValueError("negative draft cost")
    _natural(max_depth)
    best = _BASELINE
    for k in range(1, _natural(max_width) + 1):
        def node(t, state):
            target, drafts = policy(k, t, state)
            drafts = tuple(drafts)
            if len(drafts) != k:
                raise ValueError("wrong number of proposals")
            return target, drafts

        law = tree_law(max_depth, node, start=start, transition=transition)
        candidate = _best_depth(k, c, law.survival[1:])
        if candidate.score > best.score:
            best = candidate
    return best


@dataclass(frozen=True, slots=True)
class Optimum:
    """Depth winners at each searched width and an upper bound on the rest."""

    best: Plan
    by_width: tuple[Plan, ...]
    ceiling: Plan


def optimal_iid(p: Weights, q: Weights, cost: Fraction | int) -> Optimum:
    """Globally optimize over all finite regular trees with repeated iid drafts.

    For k >= 2 the all-accepted bound has a finite best depth and bounds
    every larger width at every depth. For c*k >= 1 even the first level
    cannot beat the baseline, so the width search always terminates.
    """
    c = _rational(cost)
    if c <= 0:
        raise ValueError("unbounded search needs a positive draft cost")
    current, q = distribution(p), distribution(q)
    if current == q and c < 1:
        raise ValueError("no finite maximizer, perfect chains approach 1/c")
    best = _BASELINE
    winners = []
    rejection = _ONE
    for k in count(1):
        if k >= 2:
            ceiling = _best_depth(k, c, repeat(_ONE))
            if ceiling.score <= best.score:
                return Optimum(best, tuple(winners), ceiling)
        if current is not None:
            step = couple(current, q)
            rejection *= step.rejection
            current = step.residual
        alpha = 1 - rejection
        candidate = _best_depth(k, c, (alpha**d for d in count(1)))
        winners.append(candidate)
        if candidate.score > best.score:
            best = candidate


def _plan(plan: Plan) -> dict:
    return {"k": plan.k, "depth": plan.depth, "nodes": plan.nodes,
            "expected": str(plan.expected), "score": str(plan.score)}


def _law(law: LengthLaw) -> dict:
    return {"pmf": list(map(str, law.pmf)), "expected": str(law.expected)}


def certificate() -> dict:
    """Worked homogeneous and time-varying examples, all starting in state 0."""
    def binary(a):
        return (Fraction(a, 4), Fraction(4 - a, 4))

    layers = (
        ((binary(3), binary(3)), (binary(2), binary(2))),
        ((binary(2), binary(1)), (binary(3), binary(3))),
        ((binary(3), binary(1)), (binary(1), binary(2))),
    )

    def policy(k, t, s):
        p, q = layers[t]
        return p[s], (q[s],) * k

    cost = Fraction(1, 64)
    bounded = optimal_bounded(cost, 4, 3, policy)
    branching = tree_law(3, lambda t, s: policy(2, t, s))
    p, q = binary(1), binary(3)
    optimum = optimal_iid(p, q, cost)
    winner = optimum.best
    node = multi_draft(p, (q,) * winner.k)
    law = tree_law(winner.depth, lambda t, s: (p, (q,) * winner.k))
    if law.expected != iid_expected(node.alpha, winner.depth) or law.expected != winner.expected:
        raise ArithmeticError("geometric, path and cost recursions disagree")
    return {
        "iid": {"alpha": "3/4", "depth": 4, "expected": str(iid_expected(Fraction(3, 4), 4))},
        "cost_per_edge": str(cost),
        "markov": {
            "p0_by_time_state": [[str(row[0]) for row in a] for a, _ in layers],
            "q0_by_time_state": [[str(row[0]) for row in b] for _, b in layers],
            "chain": _law(markov_law(layers)), "width_two": _law(branching),
            "max_width": 4, "max_depth": 3, "best": _plan(bounded),
        },
        "iid_global": {
            "p": list(map(str, p)), "q": list(map(str, q)),
            "best": _plan(winner), "alpha": str(node.alpha), "law": _law(law),
            "by_width": list(map(_plan, optimum.by_width)),
            "all_accept_bound_from_width": _plan(optimum.ceiling),
        },
    }
