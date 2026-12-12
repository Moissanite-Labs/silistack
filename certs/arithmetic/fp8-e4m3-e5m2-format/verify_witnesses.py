"""Exact witnesses using only the certified tables and binary integer arithmetic."""

import json
from fractions import Fraction
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(label)


def table(name):
    with (Path(__file__).with_name("data") / (name + ".jsonl")).open(encoding="ascii") as f:
        rows = list(map(json.loads, f))
    return [Fraction(r["value"]) for r in rows[:128] if r["value"] is not None]


def nearest(values, x, saturate=True):
    """Use distances to all finite magnitudes and the first unavailable one."""
    sign = 128 if x < 0 else 0
    x = abs(x)
    candidates = values if saturate else values + [2 * values[-1] - values[-2]]
    c = min(range(len(candidates)), key=lambda i: (abs(candidates[i] - x), i % 2))
    return sign | c


def binary(x, bits, bias):
    """Pack and unpack a nonnegative finite binary16 or binary32 result."""
    require(x >= 0, "unsigned binary witness")
    e = 1 - bias
    while x >= Fraction(2)**(e + 1):
        e += 1
    t = x * Fraction(2)**(bits - e)
    m, r = divmod(t.numerator, t.denominator)
    if 2 * r > t.denominator or (2 * r == t.denominator and m % 2):
        m += 1
    raw = ((e + bias - 1) << bits) + m
    field, part = divmod(raw, 1 << bits)
    require(field <= 2 * bias, "binary overflow")
    restored = (part + ((1 << bits) if field else 0)) * Fraction(2)**(max(field, 1) - bias - bits)
    return raw, restored


def ranges(a, b):
    r4, r5 = a[-1] / a[8], b[-1] / b[4]
    require((r4, r5, r5 / r4) == (28672, 939524096, 32768), "normal span")
    for e in range(-6, 9):
        start = Fraction(2)**e
        bounds, sharp = [], []
        for values in (a, b):
            cells = [(x, y) for x, y in zip(values, values[1:]) if start <= x < 2 * start]
            require(cells[-1][1] == min(values[-1], 2 * start), "binade extent")
            bounds.append(max((y - x) / (2 * start) for x, y in cells))
            sharp.append(max((y - x) / (y + x) for x, y in cells))
        require(bounds == [Fraction(1, 16), Fraction(1, 8)] and bounds[1] / bounds[0] == 2,
                "half-ULP relative bounds")
        require(sharp == [Fraction(1, 17), Fraction(1, 9)], "sharp relative bounds")
    require(nearest(a, 480, False) == 127 and (480 - a[nearest(a, 480)]) / 480 > Fraction(1, 16),
            "truncated top binade")


def boundaries(a, b):
    eps = Fraction(1, 1 << 30)
    for values, threshold in ((a, Fraction(1, 1024)), (b, Fraction(1, 131072))):
        for sign in (1, -1):
            mask = 128 if sign < 0 else 0
            for sat in (True, False):
                got = [nearest(values, sign * q, sat) for q in (threshold - eps, threshold, threshold + eps)]
                require(got == [mask, mask, mask + 1], "signed zero cell")
    for values, edge, expected in ((a, 464, [126, 126, 127]), (b, 61440, [123, 124, 124])):
        xs = (edge - 1, edge, edge + 1)
        require([nearest(values, x, False) for x in xs] == expected, "overflow")
        require([nearest(values, x) for x in xs] == [len(values) - 1] * 3, "saturate")


def casts(a, b):
    for values in (a, b):
        for i, x in enumerate(values):
            raw, half = binary(x, 10, 15)
            require(x == half == binary(x, 23, 127)[1], "widening")
            if values is b:
                require(raw == i << 8, "E5M2 prefix")
    q = Fraction(4863, 4096)
    word, single = binary(q, 23, 127)
    short, half = binary(single, 10, 15)
    mid = (a[0x39] + a[0x3A]) / 2
    require(word == 0x3F97F800 and single == q, "binary32 input")
    require(short == 0x3CC0 and half == mid == Fraction(19, 16), "binary16 midpoint")
    require(nearest(a, single) == 0x39 and nearest(a, half) == 0x3A, "double rounding")


def swamping(a):
    # Both products are binary32-exact, but the small one disappears on addition.
    small, big = a[1] ** 2, a[-1] ** 2
    require(binary(small, 23, 127)[1] == small and binary(big + small, 23, 127)[1] == big,
            "binary32 cancellation")
    for step, count, stall in ((Fraction(1, 8), 256, 2), (Fraction(1), 32, 16)):
        acc = single = Fraction(0)
        for i in range(1, count + 1):
            acc = a[nearest(a, acc + step)]
            single = binary(single + step, 23, 127)[1]
            require(acc == min(i * step, stall) and single == i * step, "prefix")
        require(acc == stall and single == 32, "swamping")
        require(a[nearest(a, stall + step)] == stall, "fixed point")


def main():
    a, b = table("e4m3fn"), table("e5m2")
    ranges(a, b)
    boundaries(a, b)
    casts(a, b)
    swamping(a)
    print("witnesses PASS  span_ratio=32768 double_round=0x39/0x3a eighths=2 ones=16 exact=32")


if __name__ == "__main__":
    main()
