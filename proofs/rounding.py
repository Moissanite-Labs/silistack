"""Finite binary arithmetic by rational rounding after every operation."""

from fractions import Fraction

from winograd import factors


def _power(exponent):
    return Fraction(2) ** exponent


def _round(value, precision, emin, emax):
    """Round to nearest with ties to even, including gradual underflow."""
    x = abs(Fraction(value))
    if not x:
        return x
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < _power(exponent):
        exponent -= 1
    step = _power(max(emin, exponent) - precision + 1)
    whole, remainder = divmod(x, step)
    if 2 * remainder > step or (2 * remainder == step and whole % 2):
        whole += 1
    result = whole * step
    if result >= _power(emax + 1):
        raise OverflowError("non-finite result in rounding witness")
    return -result if value < 0 else result


def binary16(x):
    return _round(x, 11, -14, 15)


def binary32(x):
    return _round(x, 24, -126, 127)


def _store(matrix, q):
    return [[q(x) for x in row] for row in matrix]


def _dot(a, b, q):
    total = 0
    for x, y in zip(a, b, strict=True):
        total = q(total + q(x * y))
    return total


def _multiply(a, b, q):
    columns = list(zip(*b, strict=True))
    return [[_dot(row, column, q) for column in columns] for row in a]


def _both_axes(t, x, q):
    """Round t once on storage, then evaluate (t x) tᵀ in that order."""
    t = _store(t, q)
    return _multiply(_multiply(t, x, q), list(zip(*t)), q)


def _filter(d, g, q, trace=None):
    at, transform, bt = factors(len(d) - 2)
    data = _both_axes(bt, _store(d, q), q)
    kernel = _both_axes(transform, _store(g, q), q)
    products = [[q(x * y) for x, y in zip(u, v)] for u, v in zip(data, kernel)]
    if trace is not None:
        # Final row against the leading-coefficient column, first inverse axis.
        row = [q(x) for x in at[-1]]
        column = [p[-1] for p in products]
        trace.extend(_dot(row[:i], column[:i], q) for i in range(1, len(row) + 1))
    return _both_axes(at, products, q)


def _slice(a, i, j, size):
    return [row[j:j + size] for row in a[i:i + size]]


def _join(a, b, c, d):
    return [u + v for u, v in zip(a + c, b + d)]


def _tiled(d, g, q):
    return _join(*(_filter(_slice(d, i, j, 4), g, q)
                   for i in (0, 2) for j in (0, 2)))


def _direct(d, g, q):
    data, kernel = _store(d, q), sum(_store(g, q), [])
    return [[_dot(sum(_slice(data, i, j, 3), []), kernel, q)
             for j in range(4)] for i in range(4)]


def _strassen(a, b, q):
    def add(x, y, sign=1):
        return [[q(s + sign * t) for s, t in zip(u, v)] for u, v in zip(x, y)]

    def mul(x, y):
        return _multiply(x, y, q)

    def blocks(matrix):
        stored = _store(matrix, q)
        return [_slice(stored, i, j, 2) for i in (0, 2) for j in (0, 2)]

    a11, a12, a21, a22 = blocks(a)
    b11, b12, b21, b22 = blocks(b)
    left, right = add(a11, a22), add(b11, b22)
    m1 = mul(left, right)
    m2 = mul(add(a21, a22), b11)
    m3 = mul(a11, add(b12, b22, -1))
    m4 = mul(a22, add(b21, b11, -1))
    m5 = mul(add(a11, a12), b22)
    m6 = mul(add(a21, a11, -1), add(b11, b12))
    m7 = mul(add(a12, a22, -1), add(b21, b22))
    c11 = add(add(add(m1, m4), m5, -1), m7)
    c22 = add(add(add(m1, m2, -1), m3), m6)
    return _join(c11, add(m3, m5), add(m2, m4), c22), left, right, m1


def generate():
    """Store all sixteen entries of each output, even when they agree."""
    # The impulse selects a region that excludes the large sample. In the
    # first inverse transform, 40380 − 40380 becomes 40352 − 40384.
    d = [[1] * 6 for _ in range(6)]
    d[1][3] = 2020
    g = [[0] * 3 for _ in range(3)]
    g[2][2] = 1
    # A = diag(tP, P), B = diag(tQ, Q). In binary32 t + 1 rounds to t.
    t = 1 << 26
    a = [[t, t, 0, 0], [0, t, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
    b = [[t, 0, 0, 0], [-t, t, 0, 0], [0, 0, 1, 0], [0, 0, -1, 1]]
    result, left, right, m1 = _strassen(a, b, binary32)
    exact_trace, rounded_trace = [], []
    _filter(d, g, Fraction, exact_trace)
    f4 = _filter(d, g, binary16, rounded_trace)
    return {
        "binary16": {
            "tile": d, "kernel": g,
            "exact": _direct(d, g, Fraction),
            "direct": _direct(d, g, binary16),
            "f2": _tiled(d, g, binary16),
            "f4": f4,
            "exact_partial_sums": exact_trace,
            "rounded_partial_sums": rounded_trace,
        },
        "binary32": {
            "a": a, "b": b,
            "exact": _multiply(a, b, Fraction),
            "direct": _multiply(_store(a, binary32), _store(b, binary32), binary32),
            "m1_left": left, "m1_right": right, "m1": m1,
            "strassen": result,
        },
    }


def _check_format(q, precision, emin, emax):
    # Probe both tie directions, the subnormal grid, and the overflow boundary.
    half = _power(-precision)
    tiny = _power(emin - precision)
    largest = _power(emax + 1) - _power(emax - precision + 1)
    cases = [(1 + half, 1), (-1 - 3 * half, -1 - 4 * half),
             (tiny, 0), (3 * tiny, 4 * tiny), (largest, largest)]
    if any(q(x) != y for x, y in cases):
        raise ValueError("incorrect binary rounding")
    try:
        q(largest + _power(emax - precision))
    except OverflowError:
        return
    raise ValueError("incorrect overflow threshold")


def verify(cert):
    _check_format(binary16, 11, -14, 15)
    _check_format(binary32, 24, -126, 127)
    w = cert["binary16"]
    d, g, exact = w["tile"], w["kernel"], w["exact"]
    if d != _store(d, binary16) or g != _store(g, binary16):
        raise ValueError("binary16 input conversion changed a value")
    if not (exact == [[1] * 4] * 4 == _direct(d, g, Fraction)
            == _tiled(d, g, Fraction) == _filter(d, g, Fraction)):
        raise ValueError("rational filtering failed")
    if not (exact == w["direct"] == _direct(d, g, binary16)
            == w["f2"] == _tiled(d, g, binary16)):
        raise ValueError("direct or small-tile result lost precision")
    f4 = w["f4"]
    exact_trace, rounded_trace = [], []
    _filter(d, g, Fraction, exact_trace)
    if f4 != _filter(d, g, binary16, rounded_trace) or f4[3] != [0, 0, 0, -32]:
        raise ValueError("binary16 sign reversal did not reproduce")
    if (w["exact_partial_sums"] != exact_trace or exact_trace[-2:] != [40380, 0]
            or w["rounded_partial_sums"] != rounded_trace or rounded_trace[-2:] != [40352, -32]):
        raise ValueError("binary16 cancellation trace mismatch")
    if max(abs(x - 1) for row in f4 for x in row) != 33:
        raise ValueError("incorrect binary16 error")

    s = cert["binary32"]
    a, b, exact = s["a"], s["b"], s["exact"]
    if a != _store(a, binary32) or b != _store(b, binary32):
        raise ValueError("binary32 input conversion changed a value")
    rational, _, _, exact_m1 = _strassen(a, b, Fraction)
    if not (exact == rational == _multiply(a, b, Fraction)
            == s["direct"] == _multiply(a, b, binary32)):
        raise ValueError("rational or direct block product failed")
    result, left, right, m1 = _strassen(a, b, binary32)
    if not (left == s["m1_left"] == _slice(a, 0, 0, 2)
            and right == s["m1_right"] == _slice(b, 0, 0, 2)
            and m1 == s["m1"] != exact_m1):
        raise ValueError("first Strassen product did not lose both small blocks")
    if (result != s["strassen"] or _slice(result, 2, 2, 2) != [[0, 0], [0, 0]]
            or _slice(exact, 2, 2, 2) != [[0, 1], [-1, 1]]):
        raise ValueError("binary32 lower-right block loss did not reproduce")
