"""One exact coordinate update for the convex capacity dual."""

from fractions import Fraction
from .routing import _bias, _integer, _matrix, _width


def coordinate(scores, k, C, bias, expert):
    """Minimize the dual over a single nonpositive bias.

    Each token contributes a hinge at the price that would admit this
    expert instead of its kth best competitor. The midpoint of the
    minimizing interval avoids a spurious tie when there is room.
    """
    rows = _matrix(scores)
    E = len(rows[0])
    _width(E, k)
    _integer(C)
    b = list(_bias(bias, E))
    if _integer(expert) >= E or max(b) > 0:
        raise ValueError("invalid expert or bias")
    x = Fraction(0)
    if k == E and C < len(rows):
        raise ValueError("unbounded coordinate, insufficient capacity")
    if k < E and C < len(rows):
        thresholds = []
        for row in rows:
            others = sorted((s + b[e] for e, s in enumerate(row) if e != expert),
                            reverse=True)
            thresholds.append(others[k - 1] - row[expert])
        thresholds.sort()
        if C == 0:
            x = min(x, thresholds[0] - 1)
        else:
            x = min(x, (thresholds[C-1] + thresholds[C]) / 2)
    b[expert] = x
    return tuple(b)
