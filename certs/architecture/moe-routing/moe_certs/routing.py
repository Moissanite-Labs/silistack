"""Integral routing, capacitated matching and exact rational price certificates.

Token and expert IDs are zero-based. Loads count edges, so one token can
contribute to several loads. All score and probability inputs must be integers
or fractions. No implicit conversion from a binary floating-point value occurs.
"""

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import lcm, prod
from typing import Sequence

Q = int | Fraction
Scores = Sequence[Sequence[Q]]
Choices = Sequence[Sequence[int]]
IDs = tuple[int, ...]
Assignment = tuple[IDs, ...]


def _integer(x, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return x


def _rational(x):
    if type(x) is int:
        return Fraction(x)
    if type(x) is Fraction:
        return x
    raise ValueError("expected int or Fraction")


def _matrix(scores):
    rows = tuple(tuple(map(_rational, row)) for row in scores)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected a nonempty rectangular score matrix")
    return rows


def _width(E, k):
    if _integer(k, 1) > _integer(E, 1):
        raise ValueError("k cannot exceed the number of experts")


def _choices(choices, E):
    rows = tuple(map(tuple, choices))
    if not rows:
        raise ValueError("expected at least one token")
    for row in rows:
        if any(_integer(e) >= E for e in row) or len(set(row)) != len(row):
            raise ValueError("expert IDs must be distinct and in range")
    return rows


def capacity(T: int, E: int, k: int, gamma: Q = 1) -> int:
    """Ceiling of gamma * k * T / E, including the case gamma = 0."""
    _width(E, k)
    bound = _rational(gamma) * k * _integer(T, 1) / E
    if bound < 0:
        raise ValueError("negative capacity factor")
    return -(-bound.numerator // bound.denominator)


def _bias(values, E):
    b = tuple(map(_rational, values))
    if len(b) != E:
        raise ValueError("expected one bias per expert")
    return b


def top_k(scores: Scores, k: int, bias: Sequence[Q] | None = None) -> Assignment:
    """Rank by descending shifted score, then ascending expert ID."""
    rows = _matrix(scores)
    E = len(rows[0])
    _width(E, k)
    b = (0,) * E if bias is None else _bias(bias, E)
    return tuple(
        tuple(sorted(range(E), key=lambda e: -(row[e] + b[e]))[:k])
        for row in rows
    )


def expert_choice(scores: Scores, C: int) -> Assignment:
    """Return the best min(C,T) token IDs per expert, ties by token ID."""
    rows = _matrix(scores)
    _integer(C)
    return tuple(
        tuple(sorted(range(len(rows)), key=lambda t: -rows[t][e])[:C])
        for e in range(len(rows[0]))
    )


@dataclass(frozen=True)
class Dispatch:
    accepted: Assignment
    loads: IDs
    drops: int
    starved: IDs


def greedy(choices: Choices, E: int, C: int) -> Dispatch:
    """Admit the first C requests at each expert in token order.

    Loads count requests before admission. Drops count rejected requests.
    Starved lists the tokens left with no accepted edge.
    """
    _integer(E, 1)
    _integer(C)
    loads = [0] * E
    accepted = []
    for row in _choices(choices, E):
        accepted.append(tuple(e for e in row if loads[e] < C))
        for e in row:
            loads[e] += 1
    drops = sum(max(0, count - C) for count in loads)
    starved = tuple(t for t, row in enumerate(accepted) if not row)
    return Dispatch(tuple(accepted), tuple(loads), drops, starved)


def frequencies(loads: Sequence[int]) -> tuple[Fraction, ...]:
    """Normalize counts over all requested slots."""
    counts = tuple(map(_integer, loads))
    M = sum(counts)
    if M == 0:
        raise ValueError("empty load")
    return tuple(Fraction(x, M) for x in counts)


def entropy(loads: Sequence[int]) -> tuple[int, Fraction]:
    """Return M,R encoding Shannon entropy in bits as log2(R)/M.

    This keeps the logarithm symbolic even when the entropy is irrational.
    Zero loads contribute a factor of one. The entropy deficit relative to
    uniform is log2(E**M / R) / M.
    """
    counts = tuple(map(_integer, loads))
    M = sum(counts)
    if M == 0:
        raise ValueError("empty load")
    return M, Fraction(M**M, prod(x**x for x in counts if x))


def _distribution(values):
    masses = tuple(map(_rational, values))
    if sum(masses) != 1 or any(x < 0 for x in masses):
        raise ValueError("expected a probability vector")
    return masses


def auxiliary(f: Sequence[Q], p: Sequence[Q]) -> Fraction:
    """E times the dot product of slot frequencies and mean gate mass."""
    left, right = _distribution(f), _distribution(p)
    if len(left) != len(right):
        raise ValueError("distribution lengths disagree")
    return len(left) * sum(x * y for x, y in zip(left, right))


@dataclass(frozen=True)
class Hall:
    flow: int
    assignment: Assignment
    subset: IDs
    degrees: IDs
    deficit: int


def _augment(assigned, owners, parent, e):
    """Flip an alternating path ending at free expert e.

    Expert vertices precede token vertices. Each token's predecessor is
    its old expert, or -1 at the unsatisfied starting token.
    """
    E = len(owners)
    while e != -1:
        v = parent[e]
        t = v - E
        assigned[t].add(e)
        owners[e].add(t)
        e = parent[v]
        if e != -1:
            assigned[t].remove(e)
            owners[e].remove(t)


def hall(candidates: Choices, E: int, k: int, C: int) -> Hall:
    """Find a maximum unit-edge assignment and matching cut certificate.

    Each token requests k distinct experts among its candidates. The
    deficiency of U is k|U| - sum_e min(C, degree_U(e)). The returned
    subset maximizes this quantity and is empty for a full assignment.
    """
    _width(E, k)
    _integer(C)
    rows = _choices(candidates, E)
    T = len(rows)
    owners = [set() for _ in range(E)]
    assigned = [set() for _ in rows]
    # Seed the flow with first-fit admission. It already attains maximum
    # cardinality on fixed top-k rows, even when an expert overflows.
    for t, row in enumerate(rows):
        for e in row:
            if len(assigned[t]) == k:
                break
            if len(owners[e]) < C:
                assigned[t].add(e)
                owners[e].add(t)

    while True:
        roots = [E + t for t in range(T) if len(assigned[t]) < k]
        parent = dict.fromkeys(roots, -1)
        frontier = deque(roots)
        while frontier:
            v = frontier.popleft()
            if v < E:
                if len(owners[v]) < C:
                    _augment(assigned, owners, parent, v)
                    break
                for t in sorted(owners[v]):
                    if E + t not in parent:
                        parent[E + t] = v
                        frontier.append(E + t)
            else:
                t = v - E
                for e in rows[t]:
                    if e not in assigned[t] and e not in parent:
                        parent[e] = v
                        frontier.append(e)
        else:
            # No augmenting path. The residual source side yields the cut.
            break

    U = tuple(t for t in range(T) if E + t in parent)
    degrees = [0] * E
    for t in U:
        for e in rows[t]:
            degrees[e] += 1
    deficit = k * len(U) - sum(min(C, d) for d in degrees)
    flow = sum(map(len, assigned))
    if flow + deficit != T * k:
        raise ArithmeticError("flow and cut disagree")
    assignment = tuple(tuple(sorted(row)) for row in assigned)
    return Hall(flow, assignment, U, tuple(degrees), deficit)


@dataclass(frozen=True)
class Equilibrium:
    assignment: Assignment
    bias: tuple[Fraction, ...]
    loads: IDs
    primal: Fraction
    dual: Fraction


def verify(scores: Scores, k: int, C: int, assignment: Choices,
           bias: Sequence[Q]) -> Equilibrium:
    """Check the primal assignment against an independently evaluated dual.

    The negative of a nonnegative capacity price is an additive bias b.
    For each token maximize the adjusted row over all k-subsets, then
    subtract C times the sum of biases. Equality with the primal forces
    both row optimality (allowing ties) and complementary slackness.
    """
    rows = _matrix(scores)
    E = len(rows[0])
    _width(E, k)
    _integer(C)
    b = _bias(bias, E)
    if any(value > 0 for value in b):
        raise ValueError("a capacity price cannot be negative")
    chosen = _choices(assignment, E)
    if len(chosen) != len(rows) or any(len(row) != k for row in chosen):
        raise ValueError("expected exactly k choices per token")
    loads = [0] * E
    primal = Fraction(0)
    dual = -C * sum(b)
    for row, selection in zip(rows, chosen):
        for e in selection:
            loads[e] += 1
            primal += row[e]
        shifted = sorted((x + y for x, y in zip(row, b)), reverse=True)
        dual += sum(shifted[:k])
    if max(loads) > C:
        raise ValueError("expert capacity exceeded")
    if primal != dual:
        raise ValueError("nonzero duality gap")
    return Equilibrium(chosen, b, tuple(loads), primal, dual)


def _shortest_path(rows, assigned, owners, C, potential, source):
    """Augment one token slot using nonnegative reduced edge costs."""
    E = len(owners)
    distance = {source: 0}
    parent = {source: -1}
    queue = [(0, source)]
    while queue:
        d, v = heappop(queue)
        if d != distance[v]:
            continue
        if v < E:
            if len(owners[v]) < C:
                # The free expert has potential zero. Subtract the sink
                # distance from truncated distances to leave the sink at
                # zero and keep every residual reduced cost nonnegative.
                for node, cost in distance.items():
                    if cost < d:
                        potential[node] += cost - d
                _augment(assigned, owners, parent, v)
                return
            edges = ((E + t, rows[t][v]) for t in sorted(owners[v]))
        else:
            t = v - E
            edges = ((e, -x) for e, x in enumerate(rows[t]) if e not in assigned[t])
        for u, cost in edges:
            reduced = cost + potential[v] - potential[u]
            if reduced < 0:
                raise ArithmeticError("negative residual reduced cost")
            new = d + reduced
            if u not in distance or new < distance[u]:
                distance[u] = new
                parent[u] = v
                heappush(queue, (new, u))
    raise ArithmeticError("no augmenting path in a feasible complete graph")


def solve(scores: Scores, k: int, C: int) -> Equilibrium:
    """Maximize total score under row sums k and column upper bounds C.

    Successive shortest paths operate on a complete bipartite graph with
    unit token-expert edges of cost -score. Scaling by a common denominator
    keeps all paths integral. A tied optimum can require coordinated choices
    different from independently applying the lowest-ID tie rule.
    """
    rows = _matrix(scores)
    T, E = len(rows), len(rows[0])
    _width(E, k)
    if E * _integer(C) < k * T:
        raise ValueError("insufficient aggregate capacity")
    scale = 1
    for row in rows:
        for x in row:
            scale = lcm(scale, x.denominator)
    costs = tuple(
        tuple(x.numerator * (scale // x.denominator) for x in row)
        for row in rows
    )
    assigned = [set() for _ in rows]
    owners = [set() for _ in range(E)]
    potential = [0] * (T + E)
    for t, row in enumerate(costs):
        # A new row initially has only forward edges. This potential makes
        # its smallest reduced cost zero without changing any previous row.
        potential[E + t] = max(x + potential[e] for e, x in enumerate(row))
        for _ in range(k):
            _shortest_path(costs, assigned, owners, C, potential, E + t)
    bias = tuple(Fraction(p, scale) for p in potential[:E])
    chosen = tuple(
        tuple(sorted(ids, key=lambda e: (-(row[e] + potential[e]), e)))
        for row, ids in zip(costs, assigned)
    )
    return verify(rows, k, C, chosen, bias)
