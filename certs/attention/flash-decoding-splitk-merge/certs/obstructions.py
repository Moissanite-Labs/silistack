"""Replay biased reductions, empty blocks and positive binary32 rounding exactly."""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product, zip_longest
from math import factorial
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "data" / "obstructions.jsonl"


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(message)


def mean(parts, weights):
    mass = sum(weights)
    return tuple(sum(x * w for x, w in zip(column, weights)) / mass
                 for column in zip(*parts))


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def sink(row):
    p, r, gap, scale = (row[k] for k in ("p", "r", "gap", "scale"))
    needle = (F(scale - 2), F(1, 2) - F(scale, 3), -F(scale, 2))
    background = (F(-2), F(1, 2), F(-scale))
    diameter = distance(needle, background)
    require(diameter == scale, "diameter")
    outputs = [needle] + [background] * (p - 1)
    counts = [1] + [r] * (p - 1)
    # Independent unshifted token sum with equal terms collected.
    total_bg = sum(counts) - 1
    full = tuple(((1 << gap) * a + total_bg * b) / ((1 << gap) + total_bg)
                 for a, b in zip(needle, background))
    alpha = [F(1)] + [F(r, 1 << gap)] * (p - 1)
    require(mean(outputs, alpha) == full, "nonzero merge residual")
    share = alpha[0] / sum(alpha)
    require(str(share) == row["share"], "needle probability")
    uniform = distance(mean(outputs, [1] * p), full)
    count = distance(mean(outputs, counts), full)
    require(str(uniform) == row["uniform_error"], "uniform error")
    require(str(count) == row["count_error"], "count error")
    require(0 < uniform <= count < diameter, "strict bias")
    require(uniform / diameter < 1 - F(1, p), "finite split bound")
    if gap == 192 and p == 4096:
        require(uniform / diameter > F(9997, 10000), "near diameter")


def combine(a, b):
    if a is None or b is None:
        return a if b is None else b
    m = max(a[0], b[0])
    left, right = F(2) ** (a[0] - m), F(2) ** (b[0] - m)
    return (m, left * a[1] + right * b[1], left * a[2] + right * b[2])


def padding(row):
    e = row["exponent"]
    live = (e, F(1), F(3))
    good = bad = live
    for _ in range(row["masked"]):
        good = combine(None, good)
        bad = combine(bad, (0, 1, 0))
    require(good == live and combine(good, None) == live, "empty changed state")
    require(combine(None, None) is None, "all masked")
    mass = F(2) ** bad[0] * bad[1]
    output = bad[2] / bad[1]
    require(str(mass) == row["phantom_mass"] and mass > F(2) ** e, "phantom mass")
    require(str(output) == row["phantom_output"] and output < 3, "phantom value")
    # A finite max with zero mass alone cannot produce the extra unit.
    zero = combine(live, (0, 0, 0))
    require(zero[2] / zero[1] == 3 and F(2) ** zero[0] * zero[1] == F(2) ** e,
            "zero-mass control")


def bits(x):
    """Round an exact nonnegative rational to nearest binary32, ties to even."""
    require(x >= 0, "negative operand")
    if not x:
        return 0
    x = F(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2) ** e:
        e -= 1
    e = max(-126, e)
    scaled = x * F(2) ** (23 - e)
    units, remainder = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * remainder
    if twice > scaled.denominator or (twice == scaled.denominator and units % 2):
        units += 1
    # A carried significand increments the biased exponent automatically.
    return min(0x7f800000, ((e + 126) << 23) + units)


def rounded(x):
    encoded = bits(x)
    field, trail = divmod(encoded, 1 << 23)
    require(field < 255, "nonfinite intermediate")
    return (trail + (1 << 23 if field else 0)) * F(2) ** (max(1, field) - 150)


def shift(row):
    tiny = F(1, 1 << row["gap"])
    require(bits(tiny) == row["bits"], "max-shift rounding")
    exact = tiny / (1 + tiny)
    require(str(exact) == row["exact_output"] and exact > 0, "secondary contribution")
    if row["gap"] >= 150:
        require(rounded(tiny) == 0, "expected underflow")


def cancellation(row):
    tiny = F(1, 1 << row["gap"])
    # Three values +1,+1,-1 have respective masses 1,tiny,1.
    denominator = rounded(2 + tiny)
    lost = rounded(1 + tiny) - 1
    retained = rounded((1 - 1) + tiny)
    require(bits(lost / denominator) == row["lost_bits"] == 0, "cancellation")
    require(bits(retained / denominator) == row["retained_bits"] == bits(tiny / (2 + tiny)),
            "subnormal result")


def overflow(row):
    # A finite lower bound proves overflow for exp(89) without calling libm.
    lower = sum(F(row["logit"] ** i, factorial(i)) for i in range(129))
    require(lower > 2**128 and bits(lower) == row["bits"], "overflow bound")


def absorption(row):
    total = row["large"]
    for _ in range(row["ones"]):
        total = rounded(total + 1)
    grouped = rounded(row["large"] + rounded(row["ones"]))
    require(total == row["sequential"] < grouped == row["grouped"], "absorption")
    require(grouped == row["large"] + row["ones"], "exact grouped sum")


CHECKS = {
    "sink": sink, "padding": padding, "shift": shift,
    "overflow": overflow, "cancellation": cancellation, "absorption": absorption,
}


def cases():
    for p, r, gap, scale in product((2, 4, 8, 16, 64, 256, 1024, 4096),
                                    (1, 7, 257), (24, 64, 192), (1, 10**12)):
        yield dict(kind="sink", p=p, r=r, gap=gap, scale=scale)
    for e in (-200, -17, -1, 0, 4):
        for length in (1, 3, 15):
            yield dict(kind="padding", exponent=e, masked=length)
    for gap in (126, 127, 148, 149, 150, 151, 200):
        yield dict(kind="shift", gap=gap)
    yield dict(kind="cancellation", gap=148)
    yield dict(kind="overflow", logit=89)
    yield dict(kind="absorption", large=100000000, ones=8)


def main():
    counts = Counter()
    killed = 0
    with SOURCE.open(encoding="ascii") as stream:
        for inputs, line in zip_longest(cases(), stream):
            require(inputs is not None and line is not None, "wrong record count")
            row = json.loads(line)
            require(all(type(v) in (int, str) for v in row.values()), "field type")
            require(inputs.items() <= row.items(), "wrong inputs")
            kind = row["kind"]
            verify = CHECKS[kind]
            verify(row)
            if not counts[kind]:
                for key in sorted(row.keys() - inputs.keys()):
                    value = row[key]
                    changed = value + 1 if type(value) is int else str(F(value) + 1)
                    try:
                        verify({**row, key: changed})
                    except Invalid:
                        killed += 1
                    else:
                        raise RuntimeError(f"accepted altered {kind} {key}")
            counts[kind] += 1
    require(killed == 12, "incomplete mutations")
    print("obstructions", *(f"{k}={n}" for k, n in counts.items()), f"mutations={killed}")


if __name__ == "__main__":
    main()
