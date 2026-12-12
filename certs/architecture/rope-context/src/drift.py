"""Long-horizon errors for one non-periodic rational RoPE block.

Each floating operation in a rotation or score rounds separately. Direct
evaluation uses the system math functions, rounding the angle, its product
with position and both trigonometric outputs to the requested precision.
The exact comparator keeps a common integer denominator for each block.
"""

import json
import math
import struct
from fractions import Fraction

LENGTHS = (8192, 16384, 32768, 65536)
Q, K = (2, -3), (5, 1)
GAP = 17
STEP = (4, 3, 5)  # t = 1/3
QUARTERS = ((1, 0, 1), (0, 1, 1), (-1, 0, 1), (0, -1, 1))
_SINGLE = struct.Struct("=f")


def binary32(x):
    return _SINGLE.unpack(_SINGLE.pack(x))[0]


def _rotate(block, vector, rnd):
    c, s = block
    x, y = vector
    return rnd(rnd(c * x) - rnd(s * y)), rnd(rnd(s * x) + rnd(c * y))


def _dot(a, b, rnd):
    return rnd(rnd(a[0] * b[0]) + rnd(a[1] * b[1]))


def _score(a, b, rnd):
    return _dot(_rotate(a, Q, rnd), _rotate(b, K, rnd), rnd)


def power(n: int) -> tuple[int, int, int]:
    """Return real numerator, imaginary numerator and denominator of STEP**n."""
    if type(n) is not int or n < 0:
        raise ValueError("a nonnegative integer position is required")
    c, s, d = STEP
    x, y = 1, 0
    for bit in bin(n)[2:]:
        x, y = x * x - y * y, 2 * x * y
        if bit == "1":
            x, y = c * x - s * y, s * x + c * y
    return x, y, d**n


def _chebyshev(n, c, d):
    """Compute C_n, C_(n+1), d**n with C_j = d**j T_j(c/d)."""
    a, b, scale = 1, c, 1
    for bit in bin(n)[2:]:
        square = scale * scale
        odd = 2 * a * b - c * square
        if bit == "1":
            a, b, scale = odd, 2 * b * b - d * d * square, d * square
        else:
            a, b, scale = 2 * a * a - square, odd, square
    return a, b, scale


def _positions(length):
    return 0, GAP, length - GAP, length


def _certify(points, step, length):
    """Check integer residual numerators, including the orientation of each phase."""
    c, s, d = step
    phase = 0
    for n in _positions(length):
        x, y, scale = points[n]
        a, b, expected_scale = _chebyshev(n, c, d)
        # The next cosine determines the current sine as s is nonzero.
        phase = max(
            phase, abs(x - a), abs(c * x - s * y - b), abs(scale - expected_scale)
        )

    def score_pair(m, n):
        a, b = points[m], points[n]
        return _score(a[:2], b[:2], int), a[2] * b[2]

    left, left_den = score_pair(0, GAP)
    right, right_den = score_pair(length - GAP, length)
    x, y, scale = points[length]
    z = _rotate((x, y), Q, int)
    errors = {
        "norm": abs(_dot(z, z, int) - scale**2 * _dot(Q, Q, int)),
        "orthogonality": abs(x * x + y * y - scale**2),
        "shift": abs(left * right_den - right * left_den),
        "phase": phase,
    }
    for name, residual in errors.items():
        if residual:
            raise ArithmeticError(f"failed exact {name} check at length {length}")
    return errors


def _phase_error(point, exact):
    """Use exact cross and dot products before rounding for atan2."""
    c, s = point
    a, b = c.as_integer_ratio()
    u, v = s.as_integer_ratio()
    x, y, d = exact
    cross = u * b * x - a * v * y
    dot = a * v * x + u * b * y
    denominator = b * v * d
    return math.atan2(abs(cross) / denominator, dot / denominator)


def _errors(points, exact, length, rnd):
    end = points[length]
    z = _rotate(end, Q, rnd)
    left = _score(points[0], points[GAP], rnd)
    right = _score(points[length - GAP], end, rnd)
    # Observe the rounded vectors exactly so small defects stay visible.
    return {
        "norm": float(abs(sum(Fraction(t)**2 for t in z) - _dot(Q, Q, int))),
        "orthogonality": float(abs(sum(Fraction(t)**2 for t in end) - 1)),
        "shift": abs(left - right),
        "phase": _phase_error(end, exact),
    }


def _floating(positions, rnd):
    c, s, d = STEP
    step = rnd(c / d), rnd(s / d)
    angle = rnd(math.atan2(s, c))
    direct = {}
    for n in positions:
        a = rnd(n * angle)
        direct[n] = rnd(math.cos(a)), rnd(math.sin(a))

    current = (1.0, 0.0)
    incremental = {0: current}
    for n in range(1, max(positions) + 1):
        current = _rotate(step, current, rnd)
        if n in positions:
            incremental[n] = current
    return incremental, direct


def metrics():
    """Return eight observations. The quarter-turn control has its own phase."""
    positions = {n for length in LENGTHS for n in _positions(length)}
    rational = {n: power(n) for n in positions}
    table = {n: QUARTERS[n % 4] for n in positions}
    controls = {
        n: (_certify(rational, STEP, n), _certify(table, QUARTERS[1], n))
        for n in LENGTHS
    }
    rows = []
    for bits, rnd in ((32, binary32), (64, float)):
        incremental, direct = _floating(positions, rnd)
        for n in LENGTHS:
            exact, quarter = controls[n]
            rows.append({
                "bits": bits,
                "length": n,
                "incremental": _errors(incremental, rational[n], n, rnd),
                "direct": _errors(direct, rational[n], n, rnd),
                "exact": exact.copy(),
                "table": quarter.copy(),
            })
    return rows


if __name__ == "__main__":
    print(json.dumps(metrics(), indent=2, allow_nan=False))
