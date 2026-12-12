"""Check the certificate independently of the generator, with exact arithmetic."""

import argparse
import json
from bisect import bisect_right
from fractions import Fraction as Q
from pathlib import Path

THEOREMS = [
    "E3M2 codebook", "E2M3 codebook", "E3M2 binades", "E2M3 binades",
    "E3M2 sharp ceiling", "E2M3 sharp ceiling", "range and precision ratios",
    "block storage", "exact finite scales", "top binade selection",
]
COUNTEREXAMPLES = [
    "E3M2 saturation", "E2M3 saturation", "outlier block", "flat block",
    "binary16 double rounding",
]
FORMATS = ("E3M2", "E2M3")
SCALES = [Q(2) ** e for e in range(-127, 128)]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def check(actual, expected, field):
    # Distinguish JSON booleans from integers, and reject surplus fields.
    if type(actual) is not type(expected):
        raise ValueError(f"{field} has the wrong type")
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"{field} keys")
        for key, value in expected.items():
            check(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{field} length")
        for i, value in enumerate(expected):
            check(actual[i], value, f"{field}[{i}]")
    else:
        require(actual == expected, f"{field} expected {expected}, found {actual}")


def codebook(fmt):
    # Build the positive lattice by accumulating gaps, including the gap
    # across each exponent transition. Reflection preserves the zero code.
    n, unit = (4, Q(1, 16)) if fmt == "E3M2" else (8, Q(1, 8))
    positive = [Q(0)]
    for lower in range(31):
        positive.append(positive[-1] + unit * (1 << max(0, lower // n - 1)))
    return positive + [-v for v in positive]


TABLE = {fmt: codebook(fmt) for fmt in FORMATS}


def nearest(fmt, x):
    values = TABLE[fmt]
    code = min(range(32), key=lambda i: (abs(abs(x) - values[i]), i % 2))
    return code + (32 if x < 0 else 0)


def format_evidence(fmt):
    if fmt == "E3M2":
        m, bias, top, largest, bound = 2, 3, 4, Q(28), Q(1, 9)
    else:
        m, bias, top, largest, bound = 3, 1, 2, Q(15, 2), Q(1, 17)
    n = 1 << m
    table = TABLE[fmt]
    require(len(set(table)) == 63 and table[0] == table[32] == 0, "signed zeros")
    require(table[31] == largest and table[n] == Q(2) ** (1 - bias), "endpoints")
    require(table[1] == table[n] / n, "gradual underflow")
    for code, x in enumerate(table):
        require(nearest(fmt, x) == (0 if code == 32 else code), "code round trip")

    cells, rows = [], []
    for exponent in range(1 - bias, top + 1):
        base = Q(2) ** exponent
        step = base / n
        start = (exponent + bias) * n
        require(table[start] == base, "binade origin")
        if rows:
            require(step == 2 * Q(rows[-1]["step"]), "binade doubling")
        maxima = []
        for i in range(start, min(start + n, 31)):
            a, b = table[i:i+2]
            require(b - a == step, "binade spacing")
            # On [a,h] the relative error 1-a/x increases, on [h,b]
            # b/x-1 decreases. The sole peak on this interval is at h.
            h = (a + b) / 2
            error = (b - a) / (a + b)
            tie = i + i % 2
            require(nearest(fmt, h) == tie and nearest(fmt, -h) == tie + 32, "tie")
            require(abs(table[tie] - h) / h == error <= bound, "cell maximum")
            if error == bound:
                maxima.append(h)
            cells.append(dict(lower_code=i, midpoint=str(h), tie_code=tie,
                              relative_error=str(error)))
        require(maxima == [base + step / 2], "unique peak in this binade")
        rows.append(dict(exponent=exponent, step=str(step), peak_at=str(maxima[0])))
    require(len(cells) == 31 - n, "all adjacent normal pairs")
    return dict(bias=bias, fraction_bits=m, emax=top, min_subnormal=str(table[1]),
                min_normal=str(table[n]), max_normal=str(largest),
                values=list(map(str, table)), binades=rows, cells=cells,
                ceiling=str(bound), normalised_peak=str(1 + Q(1, 2 * n)))


def scale(fmt, largest):
    # Search the exact finite scale lattice instead of taking a logarithm.
    if largest == 0:
        return 127
    anchor = 16 if fmt == "E3M2" else 4
    return max(0, bisect_right(SCALES, largest / anchor) - 1)


def scale_evidence():
    clamps, saturation = [], []
    for fmt, top, x in [("E3M2", 4, Q(31)), ("E2M3", 2, Q(63, 8))]:
        anchor = 1 << top
        require(scale(fmt, 0) == 127, "zero block")
        for code, s in enumerate(SCALES):
            # All maxima in [lo,2*lo) select this scale. Division by s
            # gives exactly [anchor,2*anchor), including the open upper end.
            lo = Q(2) ** (code - 127 + top)
            require(lo / s == anchor and 2 * lo / s == 2 * anchor, "top binade")
            require(scale(fmt, lo) == code, "scale threshold")
            require(scale(fmt, 2 * lo) == min(254, code + 1), "next threshold")
            for value in TABLE[fmt]:
                require((value * s) / s == value, "finite scale loss")
        for ideal, clipped in [(-128, 0), (128, 254)]:
            maximum = Q(2) ** (ideal + top)
            require(scale(fmt, maximum) == clipped, "scale clamp")
            clamps.append(dict(format=fmt, maximum=str(maximum),
                               exponent=ideal, scale_code=clipped))
        selected = scale(fmt, x)
        limit = TABLE[fmt][31]
        require(limit * SCALES[selected] < x <= limit * SCALES[selected + 1],
                "smallest scale that covers the maximum")
        require(nearest(fmt, x / SCALES[selected]) == 31, "saturation")
        saturation.append(dict(format=fmt, maximum=str(x), scale_code=selected,
                               rounded=str(limit * SCALES[selected]),
                               safe_scale_code=selected + 1))
    return dict(finite=list(map(str, SCALES)), nan=255, zero_block=127,
                clamps=clamps), saturation


def block_evidence(xs):
    require(len(xs) == 32, "block length")
    evidence = {"inputs": list(map(str, xs))}
    for fmt in FORMATS:
        s = scale(fmt, max(map(abs, xs)))
        codes = [nearest(fmt, x / SCALES[s]) for x in xs]
        errors = [abs(x - TABLE[fmt][c] * SCALES[s]) for x, c in zip(xs, codes)]
        evidence[fmt] = dict(scale_code=s, codes=codes,
                             mse=str(sum(e * e for e in errors) / 32))
    return evidence


def witnesses():
    xs = [Q(16)] + [Q(1, 8)] * 31
    tails = block_evidence(xs)
    require(xs[0] > 60 * xs[1] and tails["E3M2"]["mse"] == "0", "outlier range")
    require(tails["E2M3"]["codes"][1:] == [0] * 31 and
            tails["E2M3"]["mse"] == "31/2048", "31 underflows")

    source = [Q(x, 16) for x in [77, 0, 0, 1, 2, -1, -1, 0] + [0] * 8]
    # Four stages of sum/difference butterflies give H_16 without
    # constructing the generator's matrix of signs.
    half = source.copy()
    for stride in (1, 2, 4, 8):
        for start in range(0, 16, 2 * stride):
            for i in range(start, start + stride):
                a, b = half[i], half[i + stride]
                half[i], half[i + stride] = a + b, a - b
    half = [x / 4 for x in half]
    require(sum(x*x for x in half) == sum(x*x for x in source), "rotation norm")
    require(1 <= min(half) <= max(half) <= Q(15, 2), "flat range")
    flat = block_evidence(half * 2)
    flat["hadamard_source"] = list(map(str, source))
    require(Q(flat["E3M2"]["mse"]) == 4 * Q(flat["E2M3"]["mse"]) > 0, "MSE ratio")

    x = Q(4353, 4096)
    # Enumerate all possible binary16 neighbours on [1,2], ties to even.
    index = min(range(1024, 2049), key=lambda i: (abs(x - Q(i, 1024)), i % 2))
    intermediate = Q(index, 1024)
    direct, via = (nearest("E2M3", v) for v in [x, intermediate])
    a, b = (abs(TABLE["E2M3"][code] - x) for code in [direct, via])
    require(intermediate == Q(17, 16) and a < b and direct == 9 and via == 8,
            "double rounding")
    return tails, flat, dict(input=str(x), binary16=str(intermediate), direct_code=direct,
                             via_code=via, direct_error=str(a), via_error=str(b))


def verify(doc):
    formats = {fmt: format_evidence(fmt) for fmt in FORMATS}

    def ratio(key):
        return Q(formats["E3M2"][key]) / Q(formats["E2M3"][key])

    ratios = dict(max_normal=str(ratio("max_normal")), ceiling=str(ratio("ceiling")),
                  span=str(ratio("max_normal") / ratio("min_subnormal")))
    check(ratios, dict(max_normal="56/15", span="112/15", ceiling="17/9"), "ratios")
    block = dict(size=32, element_bits=6, scale_bits=8, payload_bytes=32 * 6 // 8,
                 total_bytes=(32 * 6 + 8) // 8, bits_per_element=str(Q(32 * 6 + 8, 32)))
    scales, saturation = scale_evidence()
    outlier, flat, double_rounding = witnesses()
    check(doc, dict(theorems=THEOREMS, counterexamples=COUNTEREXAMPLES, formats=formats,
                    ratios=ratios, block=block, scales=scales, saturation=saturation,
                    outlier=outlier, flat=flat, double_rounding=double_rounding), "certificate")


def reject_number(token):
    raise ValueError(f"non-integer JSON number {token}")


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path, nargs="?",
                        default=Path(__file__).with_name("certificate.json"))
    try:
        verify(json.loads(parser.parse_args().certificate.read_bytes(),
                          parse_constant=reject_number, parse_float=reject_number,
                          object_pairs_hook=unique))
    except ValueError as exc:
        raise SystemExit(f"rejected certificate: {exc}") from None
    print(f"Verified {len(THEOREMS)} theorems and {len(COUNTEREXAMPLES)} counterexamples")
