"""Verify deadline reversals on the binary32 grid using only integer rounding."""

from fractions import Fraction


# Every finite binary32 number is an integer multiple of this grid's unit 2^-149.
_SCALE = 1 << 149


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _round_units(numerator, denominator=1):
    """Round a positive ratio of grid units to 24 significant bits."""
    high = (numerator // denominator).bit_length()
    shift = max(0, high - 24)
    divisor = denominator << shift
    mantissa, residue = divmod(numerator, divisor)
    if 2 * residue > divisor or (2 * residue == divisor and mantissa % 2):
        mantissa += 1
    units = mantissa << shift
    _require(24 <= units.bit_length() <= 277, "result outside positive normal range")
    return units


def _bits(units):
    # Recompute the shift after rounding, since a carry can raise the exponent.
    shift = units.bit_length() - 24
    exponent = shift + 1
    fraction = (units >> shift) - (1 << 23)
    return (exponent << 23) | fraction


def verify_drift(row):
    """Verify a constant-step accumulation with an exactly encoded deadline."""
    fields = {"n", "hardware", "step", "deadline", "exact", "step_bits",
              "final_bits", "rounded", "exact_ok", "float_ok"}
    _require(type(row) is dict and row.keys() == fields, "wrong drift fields")
    n = row["n"]
    _require(type(n) is int and 1 <= n <= 4096, "bad iteration count")
    hardware = row["hardware"]
    _require(type(hardware) is list and len(hardware) == 4 and
             all(type(x) is int and x > 0 for x in hardware), "bad hardware")
    for field in ("step_bits", "final_bits", "exact_ok", "float_ok"):
        _require(type(row[field]) is int, f"bad type for {field}")
    for field in ("step", "deadline", "exact", "rounded"):
        _require(type(row[field]) is str, f"bad type for {field}")

    try:
        deadline = Fraction(row["deadline"])
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid deadline") from exc
    _require(deadline > 0 and str(deadline) == row["deadline"], "bad deadline")
    target = _round_units(deadline.numerator * _SCALE, deadline.denominator)
    _require(target * deadline.denominator == deadline.numerator * _SCALE,
             "deadline has no exact encoding")

    rate, weights, size, bandwidth = hardware
    step = max(Fraction(2, rate), Fraction(weights, bandwidth))
    # The memory term is monotone, so endpoints suffice for constancy.
    _require(Fraction(weights + (n - 1) * size, bandwidth) <= step,
             "iteration time changes")
    exact = n * step
    _require(row["step"] == str(step) and row["exact"] == str(exact),
             "wrong exact times")
    increment = _round_units(step.numerator * _SCALE, step.denominator)
    total = 0
    for _ in range(n):
        total = _round_units(total + increment)

    _require(row["step_bits"] == _bits(increment) and row["final_bits"] == _bits(total),
             "wrong encoding")
    _require(row["rounded"] == str(Fraction(total, _SCALE)), "wrong rounded time")
    exact_ok = int(exact <= deadline)
    float_ok = int(total <= target)
    _require(exact_ok != float_ok, "no deadline reversal")
    _require(row["exact_ok"] == exact_ok and row["float_ok"] == float_ok,
             "wrong deadline decisions")
