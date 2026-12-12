"""Check projection drift with rational arithmetic and binary32 midpoint tests."""

from fractions import Fraction
from math import isqrt


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exponent(x):
    """Floor of log2 for a positive rational."""
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e - (x < Fraction(2) ** e)


def rounded(x, *, root=False):
    """Round x or sqrt(x) to nearest, ties to even. Only zero and normals occur."""
    if not x:
        return Fraction(0)
    if x < 0:
        require(not root, "negative radicand")
        return -rounded(-x)
    e = exponent(x) // (2 if root else 1)
    require(-126 <= e <= 127, "outside normal range")
    step = Fraction(2) ** (e - 23)
    # Compare the square of the target in ulps to the squared midpoint.
    square = (x if root else x * x) / (step * step)
    lower = isqrt(square.numerator // square.denominator)
    test = 4 * square - (2 * lower + 1) ** 2
    upper = test > 0 or (test == 0 and lower % 2 == 1)
    out = (lower + upper) * step
    require(out < 2**128, "overflow")
    return out


def word(x):
    if not x:
        return "00000000"
    e = exponent(abs(x))
    significand = abs(x) * Fraction(2) ** (23 - e)
    require(significand.denominator == 1, "inexact significand")
    raw = (int(x < 0) << 31) | ((e + 127) << 23) | (int(significand) - 2**23)
    return f"{raw:08x}"


def inner(x, y, rnd):
    s = Fraction(0)
    for a, b in zip(x, y, strict=True):
        s = rnd(s + rnd(a * b))
    return s


def orthogonalize(x, y, rnd):
    def normalize(col):
        length = rnd(inner(col, col, rnd), root=True)
        require(length > 0, "dependent columns")
        return [rnd(a / length) for a in col]

    p = normalize(x)
    scale = inner(p, y, rnd)
    return p, normalize([rnd(a - rnd(scale * b)) for a, b in zip(y, p)])


def exact(x, *, root=False):
    if not root:
        return x
    num, den = isqrt(x.numerator), isqrt(x.denominator)
    require(num * num == x.numerator and den * den == x.denominator, "irrational norm")
    return Fraction(num, den)


def verify(row):
    """Replay X = [u, k u + v], G = [u, v, u - v] for orthogonal u and v."""
    keys = {"k", "X", "G", "energy", "P_bits", "gram_bits", "R_bits",
            "reconstruction_bits", "energy_bits"}
    require(type(row) is dict and row.keys() == keys, "drift schema")
    k = row["k"]
    require(type(k) is int and k >= 0 and type(row["energy"]) is int, "drift scalars")
    for name, width in (("X", 2), ("G", 3)):
        a = row[name]
        require(type(a) is list and len(a) == 3 and
                all(type(r) is list and len(r) == width and
                    all(type(v) is int and abs(v) < 2**24 for v in r) for r in a),
                "expected exactly representable integer matrix")
    x, y = zip(*row["X"])
    v = [b - k * a for a, b in zip(x, y)]
    require(row["G"] == [[a, b, a - b] for a, b in zip(x, v)], "shear")
    require(inner(x, y, exact) == k * inner(x, x, exact), "shear coefficient")

    def replay(pt, rnd):
        gram = [[inner(p, q, rnd) for q in pt] for p in pt]
        r = [[inner(p, col, rnd) for col in zip(*row["G"])] for p in pt]
        w = [[inner(pair, col, rnd) for col in zip(*r)] for pair in zip(*pt)]
        return gram, r, w

    def norm2(matrix, rnd):
        values = [x for line in matrix for x in line]
        return inner(values, values, rnd)

    rational = orthogonalize(x, y, exact)
    identity, _, original = replay(rational, exact)
    require(identity == [[1, 0], [0, 1]] and original == row["G"], "exact projection")
    energy = norm2(original, exact)
    require(energy == row["energy"], "exact energy")
    direct = [[rounded(entry) for entry in col] for col in rational]
    basis = orthogonalize(x, y, rounded) if k else direct
    # Isolate the defect of the stored basis from dot-product roundoff.
    stored, _, lift = replay(basis, exact)
    require(stored[0][1] != 0 and norm2(lift, exact) > energy, "stored basis")
    if k:
        require(abs(stored[0][1]) > abs(inner(*direct, exact)), "orthogonality loss")

    gram, r, w = replay(basis, rounded)
    before, after = norm2(row["G"], rounded), norm2(w, rounded)
    require(gram[0][1] != 0 and after > before == energy, "binary32 inflation")
    require(norm2(w, exact) > energy, "inflation only in final sum")
    for key, matrix in (("P_bits", zip(*basis)), ("gram_bits", gram),
                        ("R_bits", r), ("reconstruction_bits", w)):
        require(row[key] == [[word(entry) for entry in line] for line in matrix], key)
    require(row["energy_bits"] == [word(before), word(after)], "energy_bits")
