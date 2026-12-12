"""Exact replay of repeated right multiplication by a stored plane rotation.

Only zero and numbers in the common normal range [2**-14, 1] in magnitude
are needed before rounding. Both implementations check this restriction.
Products and additions are rounded separately. Gram matrices are exact.
"""

from fractions import Fraction as F
import json


LAYERS = (1, 16, 32, 64, 128)
FORMATS = (("binary16", 11), ("binary32", 24))


def _round(x, precision):
    if not x:
        return F(0)
    if not F(1, 16384) <= abs(x) <= 1:
        raise ValueError("drift witness outside the common normal range")
    lower = F(1)
    while abs(x) < lower:
        lower /= 2
    spacing = lower / (1 << (precision - 1))
    # Fraction.__round__ breaks exact ties towards the even integer.
    return round(x / spacing) * spacing


def _rounded_trace(precision):
    def rn(x):
        return _round(x, precision)

    a, b = rn(F(3, 5)), rn(F(4, 5))
    # Negation commutes with rounding, so [[u,-v],[v,u]] retains its form.
    u, v = F(1), F(0)
    trace = []
    for layer in range(1, LAYERS[-1] + 1):
        u, v = rn(rn(u * a) - rn(v * b)), rn(rn(u * b) + rn(v * a))
        if layer in LAYERS:
            trace.append({"layer": layer, "first_row": [str(u), str(-v)],
                          "defect2": str(2 * (u * u + v * v - 1) ** 2)})
    return trace


def _fwht16(row):
    y = row.copy()
    for stride in (1, 2, 4, 8):
        for start in range(0, 16, 2 * stride):
            for i in range(start, start + stride):
                j = i + stride
                y[i], y[j] = y[i] + y[j], y[i] - y[j]
    return y


def _identity(d):
    return [[int(i == j) for j in range(d)] for i in range(d)]


def _defect2(matrix, scale=1):
    """Squared Frobenius norm of the column Gram defect after rescaling."""
    columns = list(zip(*matrix))
    total = 0
    for i, x in enumerate(columns):
        for j, y in enumerate(columns):
            dot = sum(a * b for a, b in zip(x, y))
            total += (dot - (scale ** 2 if i == j else 0)) ** 2
    return F(total, scale ** 4)


def _integer_trace():
    u, v = 1, 0
    rows = _identity(16)
    trace = []
    for layer in range(1, LAYERS[-1] + 1):
        u, v = 3 * u - 4 * v, 4 * u + 3 * v
        rows = [_fwht16(row) for row in rows]
        if layer in LAYERS:
            cayley = [[u, -v], [v, u]]
            trace.append({
                "layer": layer,
                "cayley_row": cayley[0],
                "cayley_scale": 5 ** layer,
                "cayley_defect2": str(_defect2(cayley, 5 ** layer)),
                "fwht_row": rows[0],
                "fwht_scale": 4 ** layer,
                "fwht_defect2": str(_defect2(rows, 4 ** layer)),
            })
    return trace


def generate():
    return {"exact": _integer_trace(),
            **{name: _rounded_trace(p) for name, p in FORMATS}}


def _round_ratio(x, precision):
    """Independent integer quotient and remainder check of nearest-even."""
    n, d = abs(x.numerator), x.denominator
    if n == 0:
        return F(0)
    if n > d or n << 14 < d:
        raise ValueError("unexpected exponent in drift replay")
    shift = precision - 1 + d.bit_length() - n.bit_length()
    if n << shift < d << (precision - 1):
        shift += 1
    q, r = divmod(n << shift, d)
    if 2 * r > d or (2 * r == d and q % 2):
        q += 1
    return F(-q if x < 0 else q, 1 << shift)


def _replay(precision):
    def rn(x):
        return _round_ratio(x, precision)

    q = [[rn(F(x, 5)) for x in row] for row in ((3, -4), (4, 3))]
    matrix = _identity(2)
    previous = 0
    trace = []
    for layer in range(1, LAYERS[-1] + 1):
        matrix = [[rn(rn(u * a) + rn(v * b)) for a, b in zip(*q)]
                  for u, v in matrix]
        if layer in LAYERS:
            defect = _defect2(matrix)
            if defect <= previous:
                raise ValueError("expected increasing defect at the sampled layers")
            previous = defect
            trace.append({"layer": layer, "first_row": list(map(str, matrix[0])),
                          "defect2": str(defect)})
    return trace


def _replay_exact():
    # H is symmetric and H^2 = 16 I. Its normalised powers alternate.
    h = [[(-1) ** (i & j).bit_count() for j in range(16)] for i in range(16)]
    if _defect2(h, 4):
        raise ValueError("Hadamard Gram defect")
    matrix = _identity(2)
    trace = []
    for layer in range(1, LAYERS[-1] + 1):
        matrix = [[3 * x + 4 * y, 3 * y - 4 * x] for x, y in matrix]
        if _defect2(matrix, 5 ** layer):
            raise ValueError("exact Cayley Gram defect")
        if layer in LAYERS:
            row = [4 ** (layer - 1)] * 16 if layer % 2 else [4 ** layer] + [0] * 15
            trace.append({
                "layer": layer,
                "cayley_row": matrix[0],
                "cayley_scale": 5 ** layer,
                "cayley_defect2": "0",
                "fwht_row": row,
                "fwht_scale": 4 ** layer,
                "fwht_defect2": "0",
            })
    return trace


def verify(record):
    expected = {"exact": _replay_exact(),
                **{name: _replay(p) for name, p in FORMATS}}
    # Compare JSON types too. For example, true must not stand in for layer 1.
    if json.dumps(record, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("incorrect rotation drift witness")
