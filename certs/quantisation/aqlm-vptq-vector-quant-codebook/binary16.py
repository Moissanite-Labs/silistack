"""Exact binary16 table storage and addition, with rational reference scores."""

from fractions import Fraction


def encode(value):
    """Round an integer or rational to a finite binary16 bit pattern, ties to even."""
    if type(value) not in (int, Fraction):
        raise TypeError("expected an integer or Fraction")
    sign = 0x8000 if value < 0 else 0
    magnitude = abs(value)
    if magnitude >= 65520:
        raise OverflowError("binary16 overflow")
    if not magnitude:
        return 0

    # Determine the binade exactly. Subnormals share the smallest normal step.
    n, d = magnitude.numerator, magnitude.denominator
    exponent = n.bit_length() - d.bit_length()
    if magnitude < Fraction(2) ** exponent:
        exponent -= 1
    exponent = max(-14, exponent)
    units = magnitude * Fraction(2) ** (10 - exponent)
    count, remainder = divmod(units.numerator, units.denominator)
    if 2 * remainder > units.denominator or (
        2 * remainder == units.denominator and count % 2
    ):
        count += 1
    # The implicit leading bit and any carry advance the exponent field.
    return sign | ((exponent + 14) * 1024 + count)


def decode(bits):
    """Decode a finite pattern. Both signs of zero represent rational zero."""
    if type(bits) is not int or not 0 <= bits < 65536:
        raise ValueError("invalid bit pattern")
    exponent, fraction = divmod(bits & 0x7FFF, 1024)
    if exponent == 31:
        raise ValueError("non-finite binary16")
    significand = fraction + (1024 if exponent else 0)
    signed = -significand if bits & 0x8000 else significand
    return Fraction(signed, 1 << 24) * (1 << max(exponent - 1, 0))


def _bracket(value):
    """Alternative rounding by binary search on ordered non-negative patterns."""
    lo, hi = 0, 0x7C00
    while hi > lo + 1:
        mid = (hi + lo) // 2
        if decode(mid) <= abs(value):
            lo = mid
        else:
            hi = mid
    # Continue the last binade by one step solely to test for overflow.
    upper = decode(hi) if hi < 0x7C00 else 65536
    gap = 2 * abs(value) - decode(lo) - upper
    closest = hi if gap > 0 or (gap == 0 and lo % 2) else lo
    if closest == 0x7C00:
        raise OverflowError("binary16 overflow")
    return closest | (0x8000 if value < 0 else 0)


def _check_boundaries():
    half_step = Fraction(1, 1 << 25)
    for value, expected in (
        (0, 0), (half_step, 0), (2 * half_step, 1), (3 * half_step, 2),
        (2046 * half_step, 1023), (2047 * half_step, 1024),
        (2048 * half_step, 1024), (Fraction(2049, 2048), 0x3C00),
        (Fraction(2051, 2048), 0x3C02), (Fraction(4095, 2048), 0x4000),
        (65504, 0x7BFF), (65519, 0x7BFF),
    ):
        for signed in (value, -value):
            pattern = expected | (0x8000 if signed < 0 else 0)
            if encode(signed) != pattern or _bracket(signed) != pattern:
                raise ValueError("incorrect binary16 rounding")
    for rounding in (encode, _bracket):
        for value in (-65520, 65520):
            try:
                rounding(value)
            except OverflowError:
                continue
            raise ValueError("missed binary16 overflow")


def _dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


def _minimum(matrix):
    ranked = sorted((v, i, j) for i, row in enumerate(matrix) for j, v in enumerate(row))
    if ranked[0][0] == ranked[1][0]:
        raise ValueError("expected a unique minimiser")
    return list(ranked[0][1:])


def _strings(matrix):
    return [list(map(str, row)) for row in matrix]


def generate():
    """Round each dot once for storage and each sum once for accumulation."""
    h = Fraction(1, 2048)
    x = (1, 1)
    books = (
        ((1, h), (1, 0), (-1, 0), (0, -1)),
        ((0, h), (0, 0), (0, -2), (0, -4)),
    )
    tables = [[_dot(x, word) for word in book] for book in books]
    bits = [[encode(entry) for entry in table] for table in tables]
    exact, scores = [], []
    for i, u in enumerate(books[0]):
        exact.append([])
        scores.append([])
        for j, v in enumerate(books[1]):
            w = (u[0] + v[0], u[1] + v[1])
            dot = decode(encode(decode(bits[0][i]) + decode(bits[1][j])))
            exact[i].append(sum((a - b) ** 2 for a, b in zip(x, w, strict=True)))
            scores[i].append(_dot(x, x) + _dot(w, w) - 2 * dot)

    stored_sum = sum(decode(row[0]) for row in bits)
    return {
        "lut_drift": {
            "activation": list(map(str, x)),
            "codebooks": [_strings(book) for book in books],
            "exact_tables": _strings(tables),
            "stored_bits": bits,
            "pair": [0, 0],
            "exact_dot": str(sum(row[0] for row in tables)),
            "stored_sum": str(stored_sum),
            "accumulated_dot": str(decode(encode(stored_sum))),
        },
        "argmin_reversal": {
            "exact_squared_errors": _strings(exact),
            "rounded_scores": _strings(scores),
            "exact_pair": _minimum(exact),
            "rounded_pair": _minimum(scores),
        },
    }


def _equal(actual, expected):
    """Require matching JSON types as well as values, including integer fields."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _equal(actual[key], value) for key, value in expected.items()
        )
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def verify(records):
    """Rebuild in integer units of 1/2048 and score via the dot product error."""
    _check_boundaries()
    s = 2048
    left = ((s, 1), (s, 0), (-s, 0), (0, -s))
    right = ((0, 1), (0, 0), (0, -2 * s), (0, -4 * s))
    books = [
        [[Fraction(a, s), Fraction(b, s)] for a, b in book]
        for book in (left, right)
    ]
    for book in books:
        for word in book:
            for q in word:
                if decode(_bracket(q)) != q:
                    raise ValueError("input rounding would confound the witness")
    tables = [[Fraction(a + b, s) for a, b in book] for book in (left, right)]
    bits = [[_bracket(q) for q in row] for row in tables]
    exact, scores = [], []
    for i, (a, b) in enumerate(left):
        exact.append([])
        scores.append([])
        for j, (c, d) in enumerate(right):
            dist = Fraction((s - a - c) ** 2 + (s - b - d) ** 2, s * s)
            direct = Fraction(a + b + c + d, s)
            stored = decode(bits[0][i]) + decode(bits[1][j])
            rounded = decode(_bracket(stored))
            if i == j == 0 and (direct, stored, rounded) != (
                Fraction(1025, 1024), Fraction(2049, 2048), 1
            ):
                raise ValueError("expected two consecutive downward ties")
            exact[i].append(dist)
            scores[i].append(dist + 2 * (direct - rounded))

    for matrix, winner in ((exact, 0), (scores, 1)):
        if any(matrix[i][j] <= matrix[winner][winner]
               for i in range(4) for j in range(4) if (i, j) != (winner, winner)):
            raise ValueError("expected a strict reversal of the nearest pair")
    expected = {
        "lut_drift": {
            "activation": ["1", "1"],
            "codebooks": [_strings(book) for book in books],
            "exact_tables": _strings(tables),
            "stored_bits": bits,
            "pair": [0, 0],
            "exact_dot": "1025/1024",
            "stored_sum": "2049/2048",
            "accumulated_dot": "1",
        },
        "argmin_reversal": {
            "exact_squared_errors": _strings(exact),
            "rounded_scores": _strings(scores),
            "exact_pair": [0, 0],
            "rounded_pair": [1, 1],
        },
    }
    if not _equal(records, expected):
        raise ValueError("incorrect binary16 certificates")
