"""Proof witnesses and rational enclosures for scalar softmax-weighted sums.

Mass and signed moment form two finite exponential sums. A state with pivot
m stores exponents s - m. Changing m to M adds m - M to each exponent, so
a term from a child has exponent (s - m) + (m - M) = s - M. Equal exponents
add their coefficients. Induction on any binary reduction tree gives exactly
the same final formal state, including when the signed moment cancels.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import cycle
from math import copysign, exp, inf, isnan, nan
from struct import Struct


_UNIT = 1 << 256


def _rational(x):
    if type(x) not in (int, Fraction):
        raise TypeError("expected an integer or Fraction")
    return x


@lru_cache(maxsize=1024)
def _exp_units(x):
    """Enclose exp(x) in integer multiples of 2^-256, for rational x <= 0."""
    if x > 0:
        raise ValueError("expected a nonpositive exponent")
    if x == 0:
        return _UNIT, _UNIT
    if x <= -256:  # e > 2
        return 0, 1

    # Reduce to [-1/2, 0]. The alternating terms decrease in magnitude,
    # so the sums of degrees 55 and 56 bracket the exponential.
    y = Fraction(x)
    squares = 0
    while 2 * y < -1:
        y /= 2
        squares += 1
    total = term = Fraction(1)
    for k in range(1, 57):
        term = term * y / k
        total += term
    lower = ((total - term) * _UNIT) // 1
    upper = -((-total * _UNIT) // 1)
    for _ in range(squares):
        lower = lower * lower // _UNIT
        upper = -((-upper * upper) // _UNIT)
    return lower, min(upper, _UNIT)


def exp_bounds(x):
    """Return exact rational lower and upper bounds for exp(x), x <= 0."""
    lo, hi = _exp_units(_rational(x))
    return Fraction(lo, _UNIT), Fraction(hi, _UNIT)


def _inputs(scores, values):
    scores = tuple(map(_rational, scores))
    values = tuple(map(_rational, values))
    if not scores or len(scores) != len(values):
        raise ValueError("scores and values must have the same positive length")
    return scores, values


def _spans(n, tiles):
    if type(tiles) is int:
        if tiles <= 0:
            raise ValueError("tile width must be positive")
        for start in range(0, n, tiles):
            yield start, min(start + tiles, n)
        return
    start = 0
    for width in tiles:
        if type(width) is not int or width <= 0 or start + width > n:
            raise ValueError("invalid tile width")
        yield start, start + width
        start += width
    if start != n:
        raise ValueError("tile widths must cover the input exactly")


def formal(scores, values, tiles):
    """Return (pivot, exponent -> (mass coefficient, moment coefficient))."""
    scores, values = _inputs(scores, values)
    terms = {}
    pivot = scores[0]
    for start, stop in _spans(len(scores), tiles):
        local = max(scores[start:stop])
        merged = max(pivot, local)
        if pivot != merged:
            terms = {e + (pivot - merged): pair for e, pair in terms.items()}
        for i in range(start, stop):
            exponent = (scores[i] - local) + (local - merged)
            count, moment = terms.get(exponent, (0, 0))
            terms[exponent] = count + 1, moment + values[i]
        pivot = merged
    return pivot, terms


def reference(scores, values):
    """Global rational enclosure, combining signed coefficients before exp."""
    scores, values = _inputs(scores, values)
    groups = {}
    for s, v in zip(scores, values):
        count, total = groups.get(s, (0, 0))
        groups[s] = count + 1, total + v
    pivot = max(groups)
    mass_lo = mass_hi = moment_lo = moment_hi = 0
    for s, (count, total) in groups.items():
        lo, hi = exp_bounds(s - pivot)
        mass_lo += count * lo
        mass_hi += count * hi
        a, b = total * lo, total * hi
        moment_lo += min(a, b)
        moment_hi += max(a, b)
    corners = [u / z for u in (moment_lo, moment_hi) for z in (mass_lo, mass_hi)]
    return min(corners), max(corners)


def _shift(state, delta):
    """Multiply both intervals by a positive factor and round outwards."""
    if delta == 0:
        return state
    low, high = _exp_units(delta)
    a, b, c, d = state
    return (a * low // _UNIT,
            -((-b * high) // _UNIT),
            c * (low if c >= 0 else high) // _UNIT,
            -((-d * (high if d >= 0 else low)) // _UNIT))


def online(scores, values, tiles):
    """Enclose a signed scalar attention output using the running maximum.

    tiles is a positive block size (partial final block allowed) or a
    partition given as exact positive widths. Each interval endpoint is in
    units of 2^-256 until division. A maximal score guarantees mass >= 1.
    """
    scores, values = _inputs(scores, values)
    state = (0, 0, 0, 0)
    pivot = scores[0]
    for start, stop in _spans(len(scores), tiles):
        local = max(scores[start:stop])
        a = b = c = d = 0
        for i in range(start, stop):
            low, high = _exp_units(scores[i] - local)
            a += low
            b += high
            v = values[i]
            if v < 0:
                low, high = high, low
            c += v * low
            d += v * high
        merged = max(pivot, local)
        old = _shift(state, pivot - merged)
        new = _shift((a, b, c, d), local - merged)
        state = tuple(x + y for x, y in zip(old, new))
        pivot = merged

    a, b, c, d = state
    if not (_UNIT <= a <= b and c <= d):
        raise ArithmeticError("broken interval invariant")
    return Fraction(c, b if c >= 0 else a), Fraction(d, a if d >= 0 else b)


def error_bound(mass_floor, output_cap, mass_error, moment_error):
    """Bound the absolute output error given absolute error budgets.

    For y = U / Z, perturbing the sums gives
    y' - y = (delta_U - y * delta_Z) / (Z + delta_Z).
    The bound holds even at exact cancellation, where relative error fails.
    """
    for x in (mass_floor, output_cap, mass_error, moment_error):
        if _rational(x) < 0:
            raise ValueError("magnitudes must be nonnegative")
    if mass_error >= mass_floor:
        raise ValueError("the perturbed denominator must stay positive")
    return Fraction(moment_error + output_cap * mass_error, mass_floor - mass_error)


def cases():
    """Return deterministic long-context probes with exactly representable data."""
    n = 8192
    result = {}
    for delta in range(40, 91, 10):
        scores = [0] + [-8 - i % 5 for i in range(n - 3)] + [delta - 1, delta]
        values = [1, -1] * (n // 2 - 1) + [-1, 1]
        result[f"late_{delta}"] = scores, values
    result["alternating"] = (
        [(96 if (i // 32) % 2 else -96) - i % 5 for i in range(n)],
        [1 if i % 3 else -1 for i in range(n)],
    )
    result["plateau"] = (
        [-128] * 2048 + [-256] * 2048 + [-128] * 4096,
        [1] * 2048 + [-1] * 6144,
    )
    result["cancellation"] = (
        [0, -40] + [0] * 8189 + [-128],
        [1, 1] + [-1, 1] * 4094 + [-1, -1],
    )
    result["rising"] = (
        [91 * i // n - 90 - i % 7 for i in range(n)],
        [-1 if i % 11 < 5 else 1 for i in range(n)],
    )
    return result


def _simulate(scores, values, kind, shifted):
    """Negative controls only. Round each update to binary16 or binary32.

    These experiments use binary64 intermediates and library exp. Neither
    enters the rational reference or the online certificate.
    """
    fmt = Struct(kind)

    def cast(x):
        try:
            return fmt.unpack(fmt.pack(x))[0]
        except OverflowError:
            return copysign(inf, x)

    pivot = scores[0] if shifted else 0
    mass = moment = 0.0
    for s, v in zip(scores, values):
        if shifted and s > pivot:
            factor = cast(exp(pivot - s))
            mass, moment = cast(mass * factor), cast(moment * factor)
            pivot = s
        w = cast(exp(s - pivot))
        mass = cast(mass + w)
        moment = cast(moment + cast(w * v))
    return cast(moment / mass) if mass else nan


def _uneven(n):
    widths = []
    for width in cycle((7, 31, 2, 109, 17, 1)):
        widths.append(min(width, n))
        n -= widths[-1]
        if not n:
            return widths


def report():
    """Check each partition against the coefficient identity and global bounds."""
    records = {}
    max_online = max_reference = Fraction(0)
    checks = 0
    for name, (scores, values) in cases().items():
        lo, hi = reference(scores, values)
        max_reference = max(max_reference, hi - lo)
        target = formal(scores, values, len(scores))
        for tiles in (1, 4, 16, 32, 64, _uneven(len(scores))):
            if formal(scores, values, tiles) != target:
                raise ArithmeticError(f"{name} failed coefficient identity")
            lower, upper = online(scores, values, tiles)
            if max(lower, lo) > min(upper, hi):
                raise ArithmeticError(f"{name} has disjoint enclosures")
            max_online = max(max_online, upper - lower)
            checks += 1
        witnesses = {}
        for kind, bits in (("e", 16), ("f", 32)):
            for shifted, mode in ((False, "raw"), (True, "shifted")):
                value = _simulate(scores, values, kind, shifted)
                witnesses[f"{mode}_{bits}"] = "NaN" if isnan(value) else str(Fraction(value))
        records[name] = {"reference": [str(lo), str(hi)], **witnesses}
        if name.startswith("late_") and witnesses["raw_16"] != "NaN":
            raise ArithmeticError("expected unshifted overflow")
        if name == "plateau":
            drift = lo - Fraction(witnesses["shifted_16"])
            if drift <= Fraction(1, 10):
                raise ArithmeticError("expected severe binary16 mass stagnation")
        if name == "cancellation":
            if lo <= 0 or witnesses["shifted_32"] != "0":
                raise ArithmeticError("expected loss of a positive residual")
            # All |v_i| = 1. The signed sum condition number is exactly 1/|y|.
            condition = 1 / hi
    if max(max_online, max_reference) >= Fraction(1, 1 << 220):
        raise ArithmeticError("enclosure too wide")
    return {
        "cases": records,
        "partitions": [1, 4, 16, 32, 64, "uneven"],
        "formal_checks": checks,
        "max_online_width": str(max_online),
        "max_reference_width": str(max_reference),
        "plateau_shifted_16_drift_lower": str(drift),
        "cancellation_condition_lower": str(condition),
    }
