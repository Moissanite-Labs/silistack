"""Binomial checkpoint plans and a checked interpreter for a single chain.

The initial state takes one slot. A turn evaluates a single step and uses
its fresh linearization immediately. Every other forward evaluation counts
toward the replay cost. Only the working state and adjoints are uncharged.
"""

from collections.abc import Iterable, Iterator
from functools import cache
from math import comb, isqrt
from typing import NamedTuple

Action = tuple[str, int]


def _positive(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("expected a positive integer")


def beta(slots: int, t: int) -> int:
    """Maximum number of steps with at most t extra evaluations per step."""
    _positive(slots)
    if type(t) is not int or t < 0:
        raise ValueError("expected a nonnegative integer replay limit")
    return comb(slots + t, slots)


def level(length: int, slots: int) -> int:
    """Find the least t with enough capacity. One slot always suffices at L-1."""
    _positive(length)
    _positive(slots)
    lo, hi = 0, length - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if beta(slots, mid) < length:
            lo = mid + 1
        else:
            hi = mid
    return lo


def minimum(length: int, slots: int) -> int:
    """Closed form for the minimum total number of extra evaluations."""
    t = level(length, slots)
    return t * length - comb(slots + t, slots + 1)


def split(length: int, slots: int) -> int:
    """Pick a prefix in the preceding binomial level that leaves enough suffix."""
    t = level(length, slots)
    if length < 2 or slots < 2:
        raise ValueError("a split requires at least two steps and two slots")
    return min(beta(slots, t - 1), length - beta(slots - 1, t - 1))


@cache
def _costs(n: int, s: int) -> tuple[int, int]:
    if n == 1:
        return 0, 0
    if s == 1:
        return n * (n - 1) // 2, n - 1
    # Optimize each objective separately. No binomial quantities enter this DP.
    total, worst = n * n, n
    for k in range(1, n):
        left, a = _costs(k, s)
        right, b = _costs(n - k, s - 1)
        total = min(total, k + left + right)
        worst = min(worst, max(1 + a, b))
    return total, worst


def exhaustive(length: int, slots: int) -> tuple[int, int]:
    """Return the optimal total and per-step replay limits over every split."""
    _positive(length)
    _positive(slots)
    return _costs(length, slots)


def _segment(start: int, n: int, slots: int) -> Iterator[Action]:
    # The segment starts with a live working copy of its bottom checkpoint.
    if n == 1:
        yield "turn", start
    elif slots == 1:
        for i in range(start + n - 1, start - 1, -1):
            if i != start + n - 1:
                yield "restore", start
            if i != start:
                yield "advance", i
            yield "turn", i
    else:
        k = split(n, slots)
        yield "advance", start + k
        yield "save", start + k
        yield from _segment(start + k, n - k, slots - 1)
        yield "drop", start + k
        yield "restore", start
        yield from _segment(start, k, slots)


def schedule(length: int, slots: int) -> Iterator[Action]:
    """Emit stack operations, forward targets and reverse steps, indexed from 0."""
    _positive(length)
    _positive(slots)
    yield "save", 0
    yield from _segment(0, length, slots)
    yield "drop", 0


def uniform(length: int) -> Iterator[Action]:
    """Keep equally spaced block starts. Reuse released slots within each block."""
    _positive(length)
    width = isqrt(length)
    if width * width != length:
        raise ValueError("the uniform example requires a square length")
    yield "save", 0
    for start in range(width, length, width):
        yield "advance", start
        yield "save", start
    for budget in range(1, width + 1):
        start = length - budget * width
        if budget > 1:
            yield "restore", start
        yield from _segment(start, width, budget)
        yield "drop", start


def full_tape(length: int) -> tuple[int, int, int]:
    """Store all local derivatives of x[i+1] = sign[i] * (x[i]^2 - p)."""
    _positive(length)
    x, p = 2, 7
    tape = []
    for i in range(length):
        sign = -1 if i % 3 == 1 else 1
        tape.append((2 * sign * x, -sign))
        x = sign * (x * x - p)
    dx, dp = 1, 0
    for local_x, local_p in reversed(tape):
        dp += dx * local_p
        dx *= local_x
    return x, dx, dp


class Replay(NamedTuple):
    output: int
    dx: int
    dp: int
    peak: int
    per_step: tuple[int, ...]

    @property
    def extra(self) -> int:
        return sum(self.per_step)

    @property
    def t(self) -> int:
        return max(self.per_step)


def replay(length: int, slots: int, actions: Iterable[Action]) -> Replay:
    """Run a plan without reading a reference tape. Reject invalid traces."""
    _positive(length)
    _positive(slots)
    stack = []
    peak = 0
    advances = [0] * length
    cursor, x = 0, 2
    pending = length - 1
    output, dx, dp = 0, 1, 0
    for op, i in actions:
        if type(i) is not int or not 0 <= i < length:
            raise ValueError("invalid step index")
        if not stack and (op != "save" or i != 0 or pending != length - 1):
            raise ValueError("missing initial checkpoint")
        if op == "save":
            if cursor != i or len(stack) >= slots or (stack and stack[-1][0] >= i):
                raise ValueError("invalid save or slot overflow")
            stack.append((i, x))
            peak = max(peak, len(stack))
        elif op == "restore":
            if stack[-1][0] != i:
                raise ValueError("checkpoint unavailable")
            cursor, x = stack[-1]
        elif op == "drop":
            if stack[-1][0] != i or pending >= i:
                raise ValueError("invalid checkpoint release")
            stack.pop()
        elif op == "advance":
            if not 0 <= cursor < i <= pending:
                raise ValueError("invalid forward target")
            for j in range(cursor, i):
                x = x**2 - 7
                if j % 3 == 1:
                    x = -x
                advances[j] += 1
            cursor = i
        elif op == "turn":
            if i != cursor or i != pending:
                raise ValueError("wrong reverse order or missing activation")
            y = x**2 - 7
            if i % 3 == 1:
                y, dx = -y, -dx
            if i == length - 1:
                output = y
            dp -= dx
            dx *= 2 * x
            pending -= 1
            cursor = -1
        else:
            raise ValueError("unknown action")
    if stack or pending != -1:
        raise ValueError("incomplete schedule")
    return Replay(output, dx, dp, peak, tuple(advances))


def records() -> Iterator[dict]:
    """Check every schedule, both optima and a matched-memory counterexample."""
    for length in range(1, 129):
        reference = full_tape(length)
        for slots in range(1, 9):
            result = replay(length, slots, schedule(length, slots))
            total, worst = exhaustive(length, slots)
            t = level(length, slots)
            if not (
                result[:3] == reference
                and result.peak <= slots
                and result.extra == total == minimum(length, slots)
                and result.t == worst == t
                and (t == 0 or beta(slots, t - 1) < length)
                and length <= beta(slots, t)
            ):
                raise ArithmeticError(f"certificate failure at {length} steps, {slots} slots")
            yield {
                "kind": "revolve", "id": f"{length}/{slots}",
                "length": length, "slots": slots, "t": t, "capacity": beta(slots, t),
                "peak": result.peak, "extra": result.extra, "per_step": list(result.per_step),
                "dp_extra": total, "dp_t": worst,
                "output": result.output, "dx": result.dx, "dp": result.dp,
            }

    fixed = replay(64, 8, uniform(64))
    optimal = replay(64, 8, schedule(64, 8))
    if not (
        fixed[:3] == optimal[:3] == full_tape(64)
        and fixed.peak == optimal.peak == 8
        and fixed.extra > optimal.extra
    ):
        raise ArithmeticError("uniform gap witness failed")
    yield {
        "kind": "uniform", "id": "64/8", "length": 64, "slots": 8,
        "uniform": fixed.extra, "optimal": optimal.extra, "gap": fixed.extra - optimal.extra,
        "uniform_t": fixed.t, "optimal_t": optimal.t,
    }
