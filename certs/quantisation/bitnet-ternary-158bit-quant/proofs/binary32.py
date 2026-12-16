"""Exact binary32 witnesses with a rounded multiply followed by separate adds.

All operands are rational. The examples are finite, with positive activations
and no negative zero operands. Exact cancellation produces positive zero.
"""

from copy import deepcopy
from fractions import Fraction


THEOREMS = ()
COUNTEREXAMPLES = ("scale_underflow", "accumulator_drift")
SIGN = 1 << 31
UNIT = 1 << 23
INFINITY = 255 * UNIT


def _round(value):
    """Round an exact rational to a finite word, with ties going to even."""
    if value == 0:
        return "0x00000000"
    sign = SIGN if value < 0 else 0
    a = abs(value)
    exponent = a.numerator.bit_length() - a.denominator.bit_length()
    if a < Fraction(2) ** exponent:
        exponent -= 1
    exponent = max(-126, exponent)
    scaled = a * Fraction(2) ** (23 - exponent)
    mantissa, rem = divmod(scaled.numerator, scaled.denominator)
    if 2 * rem > scaled.denominator or (2 * rem == scaled.denominator and mantissa % 2):
        mantissa += 1
    # The hidden bit supplies one exponent unit. A carry naturally enters
    # the next binade, including at the subnormal to normal boundary.
    magnitude = (exponent + 126) * UNIT + mantissa
    if magnitude >= INFINITY:
        raise OverflowError("binary32 overflow")
    return f"0x{sign + magnitude:08x}"


def _value(magnitude):
    exponent, tail = divmod(magnitude, UNIT)
    if exponent == 0:
        return Fraction(tail, 1 << 149)
    return (UNIT + tail) * Fraction(2) ** (exponent - 150)


def _read(word):
    bits = int(word, 16)
    magnitude = _value(bits % SIGN)
    return -magnitude if bits & SIGN else magnitude


def _pair(value):
    return [value.numerator, value.denominator]


def _trace(scale, trits, activations, orders):
    weights = [_round(scale * q) for q in trits]
    products = [_round(_read(w) * x) for w, x in zip(weights, activations)]
    sums = []
    totals = []
    for order in orders:
        trace = []
        acc = Fraction(0)
        total = 0
        for i in order:
            word = _round(acc + _read(products[i]))
            trace.append(word)
            acc = _read(word)
            total += activations[i] if trits[i] > 0 else -activations[i]
        sums.append(trace)
        totals.append(total)
    outer = scale * totals[0]
    return {
        "scale": _pair(scale), "trits": trits, "activations": activations,
        "weight_bits": weights, "product_bits": products, "orders": orders,
        "sum_bits": sums, "integer_totals": totals,
        "exact_dot": _pair(outer), "rounded_dot_bits": _round(outer),
    }


def generate():
    # Every trit here has unit magnitude, so the absolute mean of the
    # original row (scale times trits) is exactly the supplied scale.
    return {
        "scale_underflow": _trace(Fraction(1, 1 << 150), [1, 1],
                                  [127, 1], [[0, 1], [1, 0]]),
        "accumulator_drift": _trace(Fraction(1, 10), [1, 1, -1],
                                    [127, 1, 127], [[0, 1, 2], [0, 2, 1]]),
    }


def _check_word(exact, word):
    """Verify the nearest word by distances to neighbours without calling _round."""
    bits = int(word, 16)
    mag = bits % SIGN
    if (word != f"0x{bits:08x}" or bits // SIGN != int(exact < 0)
            or mag >= INFINITY):
        raise ValueError("invalid finite word or sign")
    distance = abs(abs(exact) - _value(mag))
    for neighbour in (mag - 1, mag + 1):
        if neighbour < 0:
            continue
        # At the top of the finite range the next lattice point is 2**128.
        other = abs(abs(exact) - _value(neighbour))
        if distance > other or (distance == other and mag % 2):
            raise ValueError("incorrect binary32 rounding")
    return _read(word)


def verify(claims):
    for name in COUNTEREXAMPLES:
        row = claims[name]
        scale = Fraction(*row["scale"])
        q, x = row["trits"], row["activations"]
        n = len(q)
        if (scale <= 0 or row["scale"] != _pair(scale) or not n
                or any(t not in (-1, 1) for t in q)
                or len(x) != n or any(a not in range(1, 128) for a in x)):
            raise ValueError("invalid ternary row or activation")
        products = []
        for t, a, weight, product in zip(q, x, row["weight_bits"],
                                         row["product_bits"], strict=True):
            w = _check_word(scale * t, weight)
            products.append(_check_word(w * a, product))
        total = sum(t * a for t, a in zip(q, x))
        exact = scale * total
        if row["integer_totals"] != [total, total] or row["exact_dot"] != _pair(exact):
            raise ValueError("integer accumulation mismatch")
        rounded = _check_word(exact, row["rounded_dot_bits"])
        results = []
        for order, trace in zip(row["orders"], row["sum_bits"], strict=True):
            if sorted(order) != list(range(n)):
                raise ValueError("expected a permutation of the columns")
            acc = Fraction(0)
            for i, word in zip(order, trace, strict=True):
                acc = _check_word(acc + products[i], word)
            results.append(acc)
        if len(results) != 2 or row["orders"][0] == row["orders"][1]:
            raise ValueError("two distinct orders required")
        if name == "scale_underflow":
            if scale != Fraction(1, 1 << 150) or results != [0, 0] or not rounded:
                raise ValueError("scale loss was not demonstrated")
        elif results[0] == results[1] or results[1] != rounded:
            raise ValueError("order dependence was not demonstrated")


def mutations(claims):
    for name in COUNTEREXAMPLES:
        for field in ("weight_bits", "product_bits", "sum_bits", "rounded_dot_bits"):
            bad = deepcopy(claims)
            target = bad[name][field] if field != "rounded_dot_bits" else bad[name]
            if field == "sum_bits":
                target = target[0]
            key = field if field == "rounded_dot_bits" else -1
            target[key] = f"0x{int(target[key], 16) ^ 1:08x}"
            yield f"{name} {field}", bad
        bad = deepcopy(claims)
        bad[name]["integer_totals"][1] += 1
        yield f"{name} integer total", bad
