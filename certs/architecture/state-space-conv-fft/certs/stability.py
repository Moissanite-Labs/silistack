"""Cayley and Euler stability over Q, with exact real blocks for conjugate pairs."""

from fractions import Fraction as F


HALF = F(1, 2)
SPECTRA = (
    (F(-1), F(0)), (F(-3, 7), F(0)), (F(-2), F(1)),
    (F(-1, 17), F(9, 4)), (F(-11, 3), F(1, 8)),
)


def _norm_polynomial(scale):
    """Expand |1 + scale*h*(x + iy)|², indexed by powers of (x, y, h)."""
    real = {(0, 0, 0): F(1), (1, 0, 1): scale}
    imag = {(0, 1, 1): scale}
    result = {}
    for part in (real, imag):
        for (i, j, k), a in part.items():
            for (l, m, n), b in part.items():
                key = (i + l, j + m, k + n)
                result[key] = result.get(key, 0) + a * b
    return result


def _difference(left, right):
    return {key: left.get(key, 0) - right.get(key, 0)
            for key in left.keys() | right.keys() if left.get(key, 0) != right.get(key, 0)}


def _check_polynomials(den, num, euler):
    # For h > 0 and x < 0, the first difference is positive, so den > num >= 0.
    if _difference(den, num) != {(1, 0, 1): -2}:
        raise ValueError("incorrect Cayley gap")
    # The second difference factors as h*(x²+y²)*(h-h_critical).
    if _difference(euler, {(0, 0, 0): 1}) != {(1, 0, 1): 2, (2, 0, 2): 1, (0, 2, 2): 1}:
        raise ValueError("incorrect Euler gap")


def _cases():
    for x, y in SPECTRA:
        limit = -2 * x / (x*x + y*y)
        for ratio in (HALF, 1, 2):
            yield x, y, limit * ratio, limit


def _det(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def _matrices(x, y, h):
    # Apply both methods directly to A = [[x, -y], [y, x]].
    def shift(s):
        return [[1 + s*x, -s*y], [s*y, 1 + s*x]]

    minus, plus = shift(-h/2), shift(h/2)
    (a, b), (c, d) = minus
    det = _det(minus)
    inv = [[d/det, -b/det], [-c/det, a/det]]
    tustin = [[sum(u*v for u, v in zip(row, col)) for col in zip(*plus)] for row in inv]
    return tustin, shift(h)


def _strings(matrix):
    return [[str(v) for v in row] for row in matrix]


def generate():
    rows = []
    for x, y, h, limit in _cases():
        t, e = _matrices(x, y, h)
        rows.append({
            "real": str(x), "imag": str(y), "h": str(h), "limit": str(limit),
            "tustin": _strings(t), "euler": _strings(e),
            "tustin_norm2": str(_det(t)), "euler_norm2": str(_det(e)),
        })
    return {"stability.jsonl": rows}


def _check_block(row, x, y, h, limit):
    # Independent scalar evaluation by multiplying by the conjugate denominator.
    u, v = h*x, h*y
    den = (1 - u/2)**2 + (v/2)**2
    real, imag = (1 - (u*u + v*v)/4) / den, v / den
    t2 = real**2 + imag**2
    e2 = (1 + u)**2 + v**2
    if not (x < 0 and h > 0 and den > 0 and t2 < 1 and den*(1 - t2) == -2*u):
        raise ValueError("Cayley stability failed")
    if e2 - 1 != h*(x*x + y*y)*(h - limit) or (e2 < 1, e2 == 1) != (h < limit, h == limit):
        raise ValueError("Euler threshold failed")
    if row != {
        "real": str(x), "imag": str(y), "h": str(h), "limit": str(limit),
        "tustin": _strings([[real, -imag], [imag, real]]),
        "euler": _strings([[1 + u, -v], [v, 1 + u]]),
        "tustin_norm2": str(t2), "euler_norm2": str(e2),
    }:
        raise ValueError("discretization disagrees with scalar eigenvalue map")


def verify(datasets):
    _check_polynomials(_norm_polynomial(-HALF), _norm_polynomial(HALF), _norm_polynomial(F(1)))
    rows = datasets["stability.jsonl"]
    for row, case in zip(rows, _cases(), strict=True):
        _check_block(row, *case)
    return {"stability_blocks": len(rows), "stability_identities": 2}


def mutations():
    # Swap the Cayley signs and drop the imaginary square from the Euler norm.
    den, num, euler = map(_norm_polynomial, (-HALF, HALF, F(1)))
    damaged = euler.copy()
    del damaged[0, 2, 2]
    caught = 0
    for args in ((num, den, euler), (den, num, damaged)):
        try:
            _check_polynomials(*args)
        except ValueError:
            caught += 1
        else:
            raise ValueError("missed polynomial mutation")

    # Perturb every field of a complex, unstable Euler witness independently.
    row = generate()["stability.jsonl"][-1]
    case = list(_cases())[-1]
    _check_block(row, *case)
    for key, value in row.items():
        if isinstance(value, list):
            change = [line[::-1] for line in value]
        else:
            change = str(F(value) + 1)
        try:
            _check_block({**row, key: change}, *case)
        except ValueError:
            caught += 1
        else:
            raise ValueError(f"missed mutation of {key}")
    return caught
