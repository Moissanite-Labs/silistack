"""Independent bit-field and integer-division oracle for the FP8 JSONL tables."""

import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple


class Format(NamedTuple):
    name: str
    bits: int
    bias: int
    last: int


E4 = Format("E4M3FN", 3, 7, 0x7E)
E5 = Format("E5M2", 2, 15, 0x7B)
TWO = Fraction(2)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(fmt, code):
    """Return kind, signed integer significand, grid exponent and value."""
    magnitude = code & 127
    sign = "-" if code & 128 else "+"
    exponent, tail = divmod(magnitude, 1 << fmt.bits)
    if magnitude > fmt.last:
        kind = sign + "inf" if fmt == E5 and tail == 0 else "NaN"
        return kind, None, None, None
    if exponent == 0:
        kind = "subnormal" if tail else sign + "0"
        exponent = 1
    else:
        kind = "normal"
        tail += 1 << fmt.bits
    m = -tail if code & 128 else tail
    e = exponent - fmt.bias - fmt.bits
    return kind, m, e, m * TWO**e


def rtne(fmt, x, saturate, negative_zero=False):
    """Round the significand once. A carry advances the stored exponent."""
    if not x:
        return 128 if negative_zero else 0
    sign = 128 if x < 0 else 0
    x = abs(x)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < TWO**exponent:
        exponent -= 1
    exponent = max(exponent, 1 - fmt.bias)
    scaled = x * TWO**(fmt.bits - exponent)
    q, r = divmod(scaled.numerator, scaled.denominator)
    if 2 * r > scaled.denominator or (2 * r == scaled.denominator and q % 2):
        q += 1
    # Subnormals and the lowest normal binade share a grid.
    raw = ((exponent + fmt.bias - 1) << fmt.bits) + q
    return sign | min(raw, fmt.last if saturate else fmt.last + 1)


def cast(target, code, kind, value, saturate):
    if kind == "NaN":
        return (code & 128) | 127
    if value is None:
        return (code & 128) | (target.last if saturate else target.last + 1)
    return rtne(target, value, saturate, kind == "-0")


def code_rows(fmt, target):
    counts = Counter()
    for code in range(256):
        kind, m, e, x = fields(fmt, code)
        counts[kind] += 1
        if x is not None:
            require(fields(fmt, code ^ 128)[3] == -x, f"{fmt.name} sign {code}")
            for sat in (False, True):
                require(rtne(fmt, x, sat, kind == "-0") == code,
                        f"{fmt.name} round trip {code}")
        yield dict(code=code, kind=kind, m=m, e=e, value=None if x is None else str(x),
                   cast_sat=cast(target, code, kind, x, True),
                   cast_nonsat=cast(target, code, kind, x, False))
    if fmt == E4:
        expected = {"+0": 1, "-0": 1, "subnormal": 14, "normal": 238, "NaN": 2}
    else:
        expected = {"+0": 1, "-0": 1, "subnormal": 6, "normal": 240,
                    "+inf": 1, "-inf": 1, "NaN": 6}
    require(dict(counts) == expected, f"{fmt.name} classes")


def midpoint_rows(fmt):
    unit = 1 << fmt.bits
    values = [fields(fmt, c)[3] for c in range(fmt.last + 1)]
    endpoints = (TWO**-9, TWO**-6, 448, 464) if fmt == E4 else (TWO**-16, TWO**-14, 57344, 61440)
    require((values[1], values[unit], values[-1]) == endpoints[:3],
            f"{fmt.name} endpoints")
    require(values[unit - 1] == (unit - 1) * values[1], f"{fmt.name} last subnormal")
    eps = TWO**-30
    worst = {}
    for lo, left in enumerate(values):
        binade = max(1, lo // unit) - fmt.bias
        ulp = TWO**(binade - fmt.bits)
        overflow = lo == fmt.last
        right = left + ulp if overflow else values[lo + 1]
        label = f"{fmt.name} after {lo}"
        require(right > left and right - left == ulp, f"{label} spacing")
        mid = (left + right) / 2
        if overflow:
            require(mid == endpoints[3], f"{label} overflow threshold")
        elif lo >= unit:
            # On [left, mid] relative error increases, on [mid, right] it decreases.
            peak = ulp / (2 * mid)
            require(peak <= Fraction(1, 2 * unit), f"{label} error bound")
            worst[binade] = max(peak, worst.get(binade, 0))
        probes = (mid - eps, mid, mid + eps)
        row = dict(format=fmt.name, lower=lo, mid=str(mid))
        for mode, sat in (("sat", True), ("nonsat", False)):
            want = [lo, lo + (lo & 1), lo + 1]
            if sat and overflow:
                want = [lo] * 3
            result = [rtne(fmt, x, sat) for x in probes]
            require(result == want, f"{label} {mode} parity or neighbor")
            require([rtne(fmt, -x, sat) for x in probes] == [128 | c for c in want],
                    f"{label} {mode} negative probes")
            row[mode] = result
        yield row
    bins = range(-6, 9) if fmt == E4 else range(-14, 16)
    require(worst == {b: Fraction(1, 2 * unit + 1) for b in bins},
            f"{fmt.name} sharp relative error")


def unique_keys(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def reject_number(_):
    raise ValueError("expected an integer")


def verify(path, rows):
    with path.open(encoding="utf-8") as stream:
        for line, expected in enumerate(rows, 1):
            try:
                actual = json.loads(stream.readline(), object_pairs_hook=unique_keys,
                                    parse_float=reject_number, parse_constant=reject_number)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path.name} line {line} missing or invalid") from exc
            # Typed equality matters here. A JSON boolean must never stand for a bit.
            require(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True),
                    f"{path.name} line {line} differs from oracle")
        require(not stream.readline(), f"{path.name} trailing row")


def main():
    require(len(sys.argv) <= 2, "usage: verify_tables.py [data-directory]")
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("data")
    verify(root / "e4m3fn.jsonl", code_rows(E4, E5))
    verify(root / "e5m2.jsonl", code_rows(E5, E4))
    verify(root / "midpoints.jsonl", (r for fmt in (E4, E5) for r in midpoint_rows(fmt)))
    print("tables PASS  codes=512 finite=254+248 midpoints=126+123 overflow=2 binades=15+30")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        sys.exit(f"FAIL data input ({error.strerror})")
    except ValueError as error:
        sys.exit(f"FAIL {error}")
