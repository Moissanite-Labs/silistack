"""Exact prefix-closed optimization for disjoint accepted-child events."""

from fractions import Fraction
from typing import NamedTuple


class Allocation(NamedTuple):
    reach: tuple
    expected: Fraction
    optimum: Fraction
    selected: tuple
    spent: int
    upper: Fraction


def allocate(parents, masses, budget, costs=None):
    """Maximize expected yield for an integer cost budget.

    Slot 0 is a mandatory, free context. masses[i] is the conditional
    probability of continuing to i given arrival at its parent. Missing
    mass ends the walk. Removing a branch never redistributes its mass.
    """
    n = len(parents)
    if costs is None:
        costs = (0,) + (1,) * (n - 1)
    if not n or len(masses) != n or len(costs) != n:
        raise ValueError("expected one mass and cost per slot")
    if type(budget) is not int or budget < 0:
        raise ValueError("expected nonnegative integer budget")
    if any(type(x) is not int for x in (*parents, *costs)):
        raise ValueError("expected integer parents and costs")
    if any(type(x) not in (int, Fraction) or not 0 <= x <= 1 for x in masses):
        raise ValueError("invalid conditional mass")
    if parents[0] != -1 or costs[0] != 0 or masses[0] != 1:
        raise ValueError("bad root")

    children = [[] for _ in parents]
    reach = [Fraction(1)]
    for i in range(1, n):
        p = parents[i]
        if not 0 <= p < i or costs[i] <= 0:
            raise ValueError("invalid parent or nonpositive cost")
        children[p].append(i)
        reach.append(reach[p] * masses[i])

    # A table maps exact spend to (incremental yield, membership bitset).
    # For equal yields choose the smaller bitset. Free each child after merging.
    tables = {}
    tails = [Fraction(1)] * n
    for i in reversed(range(n)):
        if sum(masses[j] for j in children[i]) > 1:
            raise ValueError("sibling events exceed unit mass")
        table = {costs[i]: (reach[i], 1 << i)} if costs[i] <= budget else {}
        for j in children[i]:
            tails[i] += masses[j] * tails[j]
            merged = table.copy()  # Omit the entire child subtree.
            child = tables.pop(j)
            for a, (left, mask) in table.items():
                for b, (right, sub) in child.items():
                    if a + b > budget:
                        continue
                    gain, bits = left + right, mask | sub
                    prev = merged.get(a + b)
                    if prev is None or gain > prev[0] or (gain == prev[0] and bits < prev[1]):
                        merged[a + b] = gain, bits
            table = merged
        tables[i] = table

    best, spent, chosen = min(
        ((v, c, bits) for c, (v, bits) in tables[0].items()),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    selected = tuple(i for i in range(n) if chosen >> i & 1)

    # Fractional knapsack relaxation drops the ancestor constraint.
    upper, left = Fraction(1), budget
    order = sorted(range(1, n), key=lambda i: reach[i] / costs[i], reverse=True)
    for i in order:
        take = min(left, costs[i])
        upper += reach[i] * take / costs[i]
        left -= take
        if left == 0:
            break

    if tails[0] != sum(reach) or not best <= upper <= tails[0]:
        raise ArithmeticError("inconsistent yield bounds")
    if (0 not in selected or any(i and not (chosen >> parents[i] & 1) for i in selected)
            or spent != sum(costs[i] for i in selected) or spent > budget
            or best != sum(reach[i] for i in selected)):
        raise ArithmeticError("invalid prefix witness")
    return Allocation(tuple(reach), tails[0], best, selected, spent, upper)
