"""Certify continuous W8A8 output optima for two exact two-channel grids."""

from fractions import Fraction as F
from typing import NamedTuple


class Problem(NamedTuple):
    x: tuple
    w: tuple
    points: int
    lo: F
    hi: F
    optimum: F


CASES = (
    Problem(((F(16), 1), (F(8), -1)), ((1, 1), (1, F(1, 3))),
            240, F(968, 127), F(254, 33), F(9341204, 2341301769)),
    Problem(((F(81, 16), 1), (F(27, 16), 1)), ((1, 0), (1, F(1, 3))),
            206, F(14337, 4064), F(14499, 4064), F(58340249, 599373252864)),
)


def partition(case):
    """Invert each possible half-code transition in z = A**alpha."""
    a = case.x[0][0]
    peaks_x = [max(map(abs, col)) for col in zip(*case.x, strict=True)]
    peaks_w = [max(map(abs, row)) for row in case.w]
    if a <= 1 or peaks_x != [a, 1] or peaks_w != [1, 1]:
        raise ValueError("unexpected peak geometry")
    points = {F(1), a}
    for n in range(127):
        half = F(2 * n + 1, 254)
        points.update(a * half / abs(u) for _, u in case.x if u)
        points.update(abs(v) / half for v in case.w[1] if v)
    return sorted(z for z in points if 1 <= z <= a)


def arguments(case, z):
    # Peaks are A/z and z. The first channel therefore has constant codes.
    a = case.x[0][0]
    return ([127 * x / a for x, _ in case.x]
            + [127 * u * z / a for _, u in case.x]
            + [127 * w for w in case.w[0]]
            + [127 * v / z for v in case.w[1]])


def check_codes(values, codes, include_ties):
    for value, code in zip(values, codes, strict=True):
        gap = 2 * abs(value - code)
        if abs(code) > 127 or gap > 1 or (gap == 1 and include_ties and code % 2):
            raise ValueError("invalid nearest-even code or missed transition")


def cell_loss(case, left, right):
    # Each argument is monotone or constant. A midpoint code whose closed
    # rounding bin contains both endpoint values holds throughout the open
    # interval. Exact ties on singletons and constant arguments need parity.
    values = arguments(case, (left + right) / 2)
    codes = list(map(round, values))
    check_codes(values, codes, True)
    for endpoint in (left, right):
        check_codes(arguments(case, endpoint), codes, False)

    # The dequantization step product is A/127² everywhere in this cell.
    step = case.x[0][0] / 127**2
    t = len(case.x)
    m = len(case.w[0])
    qx, qu = codes[:t], codes[t:2*t]
    qw, qv = codes[2*t:2*t+m], codes[2*t+m:]
    total = F(0)
    for i, (x, u) in enumerate(case.x):
        for k, (w, v) in enumerate(zip(*case.w, strict=True)):
            dot = qx[i] * qw[k] + qu[i] * qv[k]
            total += (dot * step - x * w - u * v)**2
    return total


def certify(case, points):
    a = case.x[0][0]
    if points[0] != 1 or points[-1] != a or points != sorted(set(points)):
        raise ValueError("invalid partition endpoints or order")
    cells = [(z, z) for z in points] + list(zip(points, points[1:]))
    scores = {cell: cell_loss(case, *cell) for cell in cells}
    best = min(scores.values())
    winners = [cell for cell, loss in scores.items() if loss == best]
    if len(points) != case.points or best != case.optimum or winners != [(case.lo, case.hi)]:
        raise ValueError("continuous optimum mismatch")
    return len(cells)


def mutations(case, points):
    rejected = 0
    for bad_case, bad_points in (
        (case, points[:1] + points[2:]),
        (case._replace(optimum=case.optimum + 1), points),
        (case._replace(lo=case.hi), points),
    ):
        try:
            certify(bad_case, bad_points)
        except ValueError:
            rejected += 1
        else:
            raise RuntimeError("accepted a corrupt continuous certificate")
    return rejected


def main():
    rejected = 0
    for case in CASES:
        points = partition(case)
        count = certify(case, points)
        rejected += mutations(case, points)
        print(f"A={case.x[0][0]} points={len(points)} cells={count} "
              f"optimal_z=({case.lo},{case.hi}) witness={(case.lo + case.hi) / 2} "
              f"output_sse={case.optimum}")
    print(f"continuous PASS mutations={rejected}")


if __name__ == "__main__":
    main()
