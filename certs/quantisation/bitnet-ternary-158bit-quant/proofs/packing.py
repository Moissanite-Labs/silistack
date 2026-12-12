"""Five balanced trits per byte and exact additive lookup tables."""

from copy import deepcopy
from fractions import Fraction
from itertools import product


THEOREMS = ("base_three_bijection", "storage_bound", "additive_tables")
COUNTEREXAMPLES = ()


def pack(trits):
    if len(trits) != 5 or any(type(t) is not int or abs(t) > 1 for t in trits):
        raise ValueError("expected five trits")
    code = 0
    for t in reversed(trits):
        code = 3 * code + t + 1
    return code


def unpack(code):
    if type(code) is not int or not 0 <= code < 243:
        raise ValueError("invalid packed byte")
    row = []
    for _ in range(5):
        code, digit = divmod(code, 3)
        row.append(digit - 1)
    return row


def table(x):
    """Append one high digit at a time, using only addition and negation."""
    values = [0]
    for a in x:
        values = [v + shift for shift in (-a, 0, a) for v in values]
    return values


def _inputs(width):
    for i in range(width):
        yield [int(j == i) for j in range(width)]
    yield [-127, 86, 0, 127, -42][:width]


def generate():
    codes = [pack(row) for row in product((-1, 0, 1), repeat=5)]
    return {
        "base_three_bijection": {
            "codes_in_lexicographic_order": codes,
            "unused": sorted(set(range(256)) - set(codes)),
        },
        "storage_bound": {
            "bits_per_trit": [8, 5], "two_bit_cost": [2, 1], "saving": [1, 5],
            "exponents": [1584, 1000, 1585],
            "powers": [2**1584, 3**1000, 2**1585],
        },
        "additive_tables": {
            str(w): [{"x": x, "sums": table(x)} for x in _inputs(w)]
            for w in (4, 5)
        },
    }


def _require(test, message):
    if not test:
        raise ValueError(message)


def verify(claims):
    packing = claims["base_three_bijection"]
    codes = packing["codes_in_lexicographic_order"]
    rows = list(product(range(-1, 2), repeat=5))
    for code, row in zip(codes, rows, strict=True):
        decoded = unpack(code)
        expected = sum((t + 1) * 3**i for i, t in enumerate(row))
        _require(code == expected == pack(row) and decoded == list(row),
                 "incorrect positional expansion")
    _require(sorted(codes) == list(range(243)), "missing code or collision")
    _require(packing["unused"] == list(range(243, 256)), "wrong unused range")
    for byte in packing["unused"]:
        try:
            unpack(byte)
        except ValueError:
            continue
        raise ValueError("decoder accepted an unused byte")

    storage = claims["storage_bound"]
    _require(3**5 <= 2**8 < 3**6 and 2 < 3 <= 2**2, "incorrect capacity")
    cost = Fraction(8, 5)
    for name, value in (("bits_per_trit", cost), ("two_bit_cost", Fraction(2)),
                        ("saving", 1 - cost * Fraction(1, 2))):
        _require(storage[name] == [value.numerator, value.denominator], name)
    low, n, high = storage["exponents"]
    _require([low, n, high] == [1584, 1000, 1585], "wrong exponents")
    a, b, c = storage["powers"]
    _require(a == 1 << low and b == 3**n and c == 1 << high and a < b < c,
             "invalid bound on log base two of three")

    for width in (4, 5):
        entries = claims["additive_tables"][str(width)]
        for entry, x in zip(entries, _inputs(width), strict=True):
            # Closed form, independent of the table's additive recurrence.
            sums = entry["sums"]
            _require(entry["x"] == x and len(sums) == 3**width, "table shape")
            for code, actual in enumerate(sums):
                direct = sum((code // (3**i) % 3 - 1) * a for i, a in enumerate(x))
                _require(actual == direct, "lookup disagrees with direct dot")
            _require(table(x) == sums, "lookup construction mismatch")

    # The four-trit kernel splits a five-trit byte at radix 81.
    for four, five in zip(claims["additive_tables"]["4"][:4],
                          claims["additive_tables"]["5"][:4], strict=True):
        _require(four["sums"] * 3 == five["sums"], "incorrect low digits")
    four = claims["additive_tables"]["4"][-1]
    five = claims["additive_tables"]["5"][-1]
    for code, total in enumerate(five["sums"]):
        fifth = (code // 81 - 1) * five["x"][4]
        _require(four["sums"][code % 81] + fifth == total, "incorrect split")


def mutations(claims):
    for code in range(243, 256):
        bad = deepcopy(claims)
        bad["base_three_bijection"]["codes_in_lexicographic_order"][-1] = code
        yield f"illegal byte {code}", bad
    for name, field, index in (
        ("base_three_bijection", "codes_in_lexicographic_order", 0),
        ("base_three_bijection", "unused", 1),
        ("storage_bound", "bits_per_trit", 0),
        ("storage_bound", "two_bit_cost", 0),
        ("storage_bound", "saving", 1),
        ("storage_bound", "exponents", 0),
        ("storage_bound", "powers", 1),
    ):
        bad = deepcopy(claims)
        bad[name][field][index] += 1
        yield field, bad
    for width in (4, 5):
        for i in range(width + 1):
            bad = deepcopy(claims)
            bad["additive_tables"][str(width)][i]["sums"][3**width // 2] = 1
            yield f"table width {width} input {i}", bad
