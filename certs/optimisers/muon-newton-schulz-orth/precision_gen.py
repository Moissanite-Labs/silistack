"""Generate two rounded cubic iterations and an exact rational comparison."""

from fractions import Fraction as F
from math import ceil, floor


def _round_to(value, bits):
    """Round a normal rational to the nearest p-bit significand, ties to even."""
    if bits is None or not value:
        return value
    e = value.numerator.bit_length() - value.denominator.bit_length()
    if abs(value) < F(2) ** e:
        e -= 1
    unit = F(2) ** (e + 1 - bits)
    result = round(value / unit) * unit
    if not (F(2) ** -126 <= abs(value) and abs(result) < 2**128):
        raise ValueError("outside normal range")
    return result


def _transpose(matrix):
    return list(zip(*matrix))


def _multiply(left, right, bits=None):
    def dot(u, v):
        return _round_to(sum(_round_to(x * y, bits) for x, y in zip(u, v)), bits)

    return [[dot(row, col) for col in _transpose(right)] for row in left]


def _rotation(c, s):
    return [[c, -s], [s, c]]


def _encode(matrix):
    return [[str(x) for x in row] for row in matrix]


def _det(matrix):
    (a, b), (c, d) = matrix
    return str(a * d - b * c)


def _enclosure():
    # Cubic p is increasing on [0,1]. Round endpoints outward after each step.
    scale = 2**80
    lo = hi = F(1, 10000)
    for _ in range(28):
        lo = F(floor(scale * (3 * lo - lo**3) / 2), scale)
        hi = F(ceil(scale * (3 * hi - hi**3) / 2), scale)
    return {
        "format": "exact_bounds", "k": 28,
        "small": [str(lo), str(hi)],
        "defect2": [str((1 - hi**2)**2), str((1 - lo**2)**2)],
    }


def rows():
    """All diagnostics use exact arithmetic on the stored matrix entries."""
    u = _rotation(F(4, 5), F(3, 5))
    v = _rotation(F(1023, 1025), F(64, 1025))
    g = _multiply(_multiply(u, [[1, 0], [0, F(1, 10000)]]), _transpose(v))

    for name, bits, count in (("exact", None, 4), ("bf16", 8, 3), ("binary32", 24, 30)):
        def rnd(x):
            return _round_to(x, bits)

        x = [[rnd(a) for a in row] for row in g]
        for k in range(count):
            a = _multiply(x, _transpose(x), bits)
            square = _multiply(a, a, bits)
            gram = _multiply(x, _transpose(x))
            rotated = _multiply(_multiply(_transpose(u), x), v)
            defect = sum((gram[i][j] - int(i == j))**2 for i in range(2) for j in range(2))
            yield {
                "format": name, "k": k, "x": _encode(x), "gram": _encode(a),
                "gram_square": _encode(square), "det_x": _det(x), "det_gram": _det(a),
                "det_square": _det(square), "defect2": str(defect),
                "leakage2": str(rotated[0][1]**2 + rotated[1][0]**2),
            }
            ax = _multiply(a, x, bits)
            x = [[rnd(rnd(3 * z / 2) - rnd(t / 2)) for z, t in zip(row, prod)]
                 for row, prod in zip(x, ax)]
    yield _enclosure()
