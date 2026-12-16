"""Exact witnesses for exceptional or lossy softmax operations."""

import json
from fractions import Fraction as F
from math import factorial


def records():
    """Closed-form witnesses. Exceptional results are strings, never JSON floats."""
    for fmt, x, cutoff in (
        ("binary16", 12, 65520),
        ("bfloat16", 89, (1 << 128) - (1 << 119)),
    ):
        yield {
            "kind": "overflow", "format": fmt, "logits": [x, x],
            "exp_lower_floor": 163**x // 60**x, "overflow_midpoint": cutoff,
            "weights": ["inf", "inf"], "raw": ["NaN", "NaN"], "shifted": ["1/2", "1/2"],
        }
    yield {
        "kind": "empty", "query": 2, "window": 2, "documents": [0, 0, 1],
        "visible": [], "mass": 0, "weighted_sum": 0, "output": "NaN",
    }
    yield {
        "kind": "rescale", "format": "binary16", "logits": [0, 0, 26, 26],
        "values": [32768, -8192, 4096, -4096], "split": 2,
        "factor": "1/67108864", "rounded_factor": "0",
        "early_mass": "2", "early_sum": "24576", "output": "0",
        "exact": "12288/67108865", "rounded_exact": "3/16384",
    }
    for fmt, large, rounded in (("binary16", 4096, "1365/4096"), ("bfloat16", 512, "171/512")):
        yield {
            "kind": "cancellation", "format": fmt, "logits": [0, 0, 0],
            "values": [1, -large, large], "left_sum": "0", "right_sum": "1",
            "left_output": "0", "right_output": rounded, "exact": "1/3",
        }


# Number of trailing significand bits and largest unbiased exponent.
_FORMATS = {"binary16": (10, 15), "bfloat16": (7, 127)}


def _rnd(fmt, value):
    """Round finite rationals to nearest, ties to even, with gradual underflow."""
    bits, emax = _FORMATS[fmt]
    x = abs(F(value))
    if not x:
        return F(0)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2)**exponent:
        exponent -= 1
    spacing = F(2)**(max(1 - emax, exponent) - bits)
    y = round(x / spacing) * spacing
    if y >= 1 << (emax + 1):
        return "-inf" if value < 0 else "inf"
    return -y if value < 0 else y


def _divide(fmt, a, b):
    if (a == b == "inf") or (a == b == 0):
        return "NaN"
    return str(_rnd(fmt, F(a) / b))


def _replay():
    for fmt, x in (("binary16", 12), ("bfloat16", 89)):
        bits, emax = _FORMATS[fmt]
        ulp = 1 << (emax - bits)
        largest = ((1 << (bits + 1)) - 1) * ulp
        cutoff = largest + ulp // 2
        lower = sum(F(1, factorial(k)) for k in range(6)) ** x
        # Monotone rounding proves the result for exp(x) from a strict lower bound.
        bound = _rnd(fmt, lower)
        if lower <= cutoff or bound != "inf":
            raise ValueError("insufficient exponential lower bound")
        logits = [x, x]
        weights = [bound] * len(logits)
        mass = "inf"  # The sum of positive infinities.
        arguments = [_rnd(fmt, s - max(logits)) for s in logits]
        if any(arguments):
            raise ValueError("shifted exponential argument must vanish")
        shifted = [_rnd(fmt, 1) for _ in arguments]  # exp(0) = 1
        total = _rnd(fmt, sum(shifted))
        yield {
            "kind": "overflow", "format": fmt, "logits": logits,
            "exp_lower_floor": int(lower), "overflow_midpoint": cutoff,
            "weights": weights, "raw": [_divide(fmt, w, mass) for w in weights],
            "shifted": [_divide(fmt, w, total) for w in shifted],
        }

    docs, query, width = [0, 0, 1], 2, 2
    visible = [j for j, doc in enumerate(docs)
               if query - width <= j < query and doc == docs[query]]
    mass = sum(1 for _ in visible)
    numerator = sum(j + 1 for j in visible)
    yield {
        "kind": "empty", "query": query, "window": width, "documents": docs,
        "visible": visible, "mass": mass, "weighted_sum": numerator,
        "output": _divide("binary16", numerator, mass),
    }

    fmt = "binary16"
    scores = [0, 0, 26, 26]
    values = [32768, -8192, 4096, -4096]
    split = 2
    # Both blocks have constant scores. Each local shifted weight is one.
    factor = F(2)**(max(scores[:split]) - max(scores[split:]))
    rounded = _rnd(fmt, factor)
    early = _rnd(fmt, sum(values[:split]))
    late = _rnd(fmt, sum(values[split:]))
    mass = _rnd(fmt, _rnd(fmt, rounded * split) + (len(scores) - split))
    numerator = _rnd(fmt, _rnd(fmt, rounded * early) + late)
    dense = [F(2)**s for s in scores]
    exact = sum(w * v for w, v in zip(dense, values)) / sum(dense)
    yield {
        "kind": "rescale", "format": fmt, "logits": scores,
        "values": values, "split": split,
        "factor": str(factor), "rounded_factor": str(rounded),
        "early_mass": str(split), "early_sum": str(early),
        "output": _divide(fmt, numerator, mass),
        "exact": str(exact), "rounded_exact": str(_rnd(fmt, exact)),
    }

    for fmt, (bits, _) in _FORMATS.items():
        large = 1 << (bits + 2)
        a, b, c = 1, -large, large
        left = _rnd(fmt, _rnd(fmt, a + b) + c)
        right = _rnd(fmt, a + _rnd(fmt, b + c))
        yield {
            "kind": "cancellation", "format": fmt, "logits": [0, 0, 0],
            "values": [a, b, c], "left_sum": str(left), "right_sum": str(right),
            "left_output": _divide(fmt, left, 3), "right_output": _divide(fmt, right, 3),
            "exact": str(F(a + b + c, 3)),
        }


def verify(rows):
    """Recompute all witnesses and require an exact, ordered JSON match."""
    rows = list(rows)
    expected = list(_replay())
    if len(rows) != len(expected):
        raise ValueError("wrong precision witness count")
    for i, (actual, wanted) in enumerate(zip(rows, expected)):
        if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(wanted, sort_keys=True):
            raise ValueError(f"precision witness {i} differs from exact replay")


def exhaustive():
    """Decode both 16-bit layouts and check every magnitude interval, in both signs."""
    count = 0
    for fmt, bits, bias, stop in (("binary16", 10, 15, 0x7C00),
                                  ("bfloat16", 7, 127, 0x7F80)):
        previous = F(0)
        unit = 1 << bits
        for code in range(1, stop + 1):
            exponent, fraction = divmod(code, unit)
            significand = unit + fraction if exponent else fraction
            # At the infinity code this gives the hypothetical next power of two.
            value = significand * F(2)**(max(1, exponent) - bias - bits)
            midpoint = (previous + value) / 2
            for sign, infinity in ((1, "inf"), (-1, "-inf")):
                endpoint = sign * value if code < stop else infinity
                if _rnd(fmt, sign * value) != endpoint:
                    raise ValueError(f"{fmt} endpoint failed at {sign * code}")
                even = endpoint if code % 2 == 0 else sign * previous
                if _rnd(fmt, sign * midpoint) != even:
                    raise ValueError(f"{fmt} midpoint failed at {sign * code}")
            previous = value
            count += 1
    return count


def self_test():
    for fmt, (bits, emax) in _FORMATS.items():
        tiny = F(2)**(1 - emax - bits)
        top = (1 << (emax + 1)) - (1 << (emax - bits))
        edge = top + (1 << (emax - bits - 1))
        for x, target in ((tiny / 2, 0), (tiny, tiny), (3 * tiny / 2, 2 * tiny),
                          (edge - 1, top), (edge, "inf")):
            if _rnd(fmt, x) != target:
                raise ValueError(f"{fmt} rounding boundary failed")

    good = list(records())
    verify(good)
    faults = [
        (0, "raw", ["1/2", "1/2"]), (1, "overflow_midpoint", 1 << 128),
        (1, "shifted", ["NaN", "NaN"]), (2, "visible", [2]), (2, "output", "0"),
        (3, "rounded_factor", "1/16777216"), (3, "exact", "0"),
        (4, "left_sum", "1"), (5, "right_output", "0"),
    ]
    for index, key, value in faults:
        bad = good.copy()
        bad[index] = {**good[index], key: value}
        try:
            verify(bad)
        except ValueError:
            continue
        raise ValueError(f"undetected precision mutation at {index}.{key}")
    return len(faults)
