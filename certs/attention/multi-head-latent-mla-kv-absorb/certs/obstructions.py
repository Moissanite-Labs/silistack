"""Exact obstructions to swapping a rotation and reassociating rounded products."""

from fractions import Fraction as Q
from itertools import product
from struct import pack, unpack


def records():
    # Each grid uses a sign-symmetric alphabet. Two independent entries
    # determine every commuting block when the sine is nonzero.
    alphabet = ["-1", "-1/2", "0", "1/2", "1"]
    n = len(alphabet)
    for cosine, sine in (("3/5", "4/5"), ("3/5", "-4/5"), ("-5/13", "12/13"),
                         ("7/25", "24/25"), ("0", "1"), ("0", "-1"),
                         ("1", "0"), ("-1", "0")):
        # Summing both squares cancels the cross terms.
        total = 8 * Q(sine)**2 * n**3 * sum(Q(x)**2 for x in alphabet)
        yield dict(kind="commutator", rotation=[cosine, sine], alphabet=alphabet,
                   blocks=n**4, commuting=n**2 if Q(sine) else n**4,
                   norm2_sum=str(total))

    # Positions are [query, key]. The last block commutes but dropping the
    # position still changes its score.
    identity = [[1, 0], [0, 1]]
    yield dict(kind="coupled", rotation=["3/5", "4/5"], positions=[2, 1],
               h=[1, 0], wq=identity, w=[[1, 0], [0, 2]], latent=[1, 1],
               rotated="11/5", position_free="1", swapped="7/5", commutes=False)
    yield dict(kind="coupled", rotation=["3/5", "4/5"], positions=[1, 3],
               h=["1/2", 1], wq=[[1, 2], [-1, 1]], w=[[1, "1/2"], [2, -1]],
               latent=[2, -1], rotated="-1303/100", position_free="25/4",
               swapped="61/20", commutes=False)
    yield dict(kind="coupled", rotation=["3/5", "4/5"], positions=[2, 1],
               h=[1, 0], wq=identity, w=[[1, 1], [-1, 1]], latent=[1, 1],
               rotated="6/5", position_free="2", swapped="6/5", commutes=True)

    # Two heads share a 3D latent. A left null vector separates the
    # rotated image from the original image, even for unrestricted S.
    yield dict(kind="rectangular", rotation=["3/5", "4/5"],
               up=[[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]],
               annihilator=[0, 1, -1, 0], residual=["4/5", "0", "4/5"])

    # Both winners are strict. In the first case a rounded sum changes
    # the materialized winner. In the second a product changes the absorbed one.
    m, bias = 2**26, 2**22
    yield dict(kind="binary32", q=[1, 1], w=[[m, 5, -m], [-m, -4, m + bias]],
               latents=[[1, 1, 1], [0, 4, 1]], exact=[4194305, 4194308],
               absorbed=[4194305, 4194308], materialized=[4194312, 4194308],
               ulp_distance=[14, 0])
    yield dict(kind="binary32", q=[4098, 4097], w=[[-4096, 2, 1], [4097, 1, -1]],
               latents=[[2, 1, 0], [0, 1, 1]], exact=[12295, 12294],
               absorbed=[12293, 12294], materialized=[12296, 12294],
               ulp_distance=[3072, 0])


def _equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} mismatch, got {actual}, expected {expected}")


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _mv(matrix, vector):
    return tuple(_dot(row, vector) for row in matrix)


def _transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def _mm(left, right):
    columns = _transpose(right)
    return tuple(_mv(columns, row) for row in left)


def _rotation(record):
    c, s = map(Q, record["rotation"])
    _equal(c * c + s * s, 1, "unit circle")
    return ((c, -s), (s, c))


def _commutator(record, cross_sign=1):
    rotation = _rotation(record)
    s = rotation[1][0]
    values = tuple(map(Q, record["alphabet"]))
    count = commuting = total = 0
    for a, b, c, d in product(values, repeat=4):
        block = ((a, b), (c, d))
        left = _mm(rotation, block)
        right = _mm(block, rotation)
        norm2 = sum((x - y)**2 for u, v in zip(left, right, strict=True)
                    for x, y in zip(u, v, strict=True))
        formula = 2 * s**2 * ((a - d)**2 + (b + cross_sign * c)**2)
        _equal(norm2, formula, "commutator norm")
        _equal(left == right, s == 0 or (a == d and b == -c), "centralizer")
        count += 1
        commuting += left == right
        total += norm2
    _equal((count, commuting, str(total)),
           (record["blocks"], record["commuting"], record["norm2_sum"]), "grid")


def _power(rotation, index):
    result = ((1, 0), (0, 1))
    step = rotation if index >= 0 else _transpose(rotation)
    for _ in range(abs(index)):
        result = _mm(result, step)
    return result


def _coupled(record, offset_sign=1):
    rotation = _rotation(record)
    tq, tk = record["positions"]
    h = tuple(map(Q, record["h"]))
    latent = tuple(map(Q, record["latent"]))
    wq = tuple(tuple(map(Q, row)) for row in record["wq"])
    w = tuple(tuple(map(Q, row)) for row in record["w"])
    q = _mv(wq, h)
    rq, rk = _power(rotation, tq), _power(rotation, tk)
    query = _mv(rq, q)
    key = _mv(rk, _mv(w, latent))
    rotated = _dot(query, key)

    # Moving the relative rotation onto the query reverses its sign.
    delta = _power(rotation, offset_sign * (tq - tk))
    effective = _mm(_transpose(w), _mm(delta, wq))
    fixed = _mm(_transpose(w), wq)
    _equal(effective, _mm(_transpose(_mm(rk, w)), _mm(rq, wq)), "relative map")
    _equal(_dot(_mv(effective, h), latent), rotated, "relative query")
    free = _dot(_mv(fixed, h), latent)
    swapped = _dot(_mv(fixed, h), _mv(_transpose(delta), latent))
    commutes = _mm(delta, w) == _mm(w, delta)
    _equal((str(rotated), str(free), str(swapped), commutes),
           (record["rotated"], record["position_free"], record["swapped"],
            record["commutes"]), "coupled scores")
    if effective == fixed or free == rotated or (swapped == rotated) != commutes:
        raise ValueError("selected vectors no longer witness the stated obstruction")


def _rectangular(record):
    rotation = _rotation(record)
    up = tuple(tuple(map(Q, row)) for row in record["up"])
    u = tuple(map(Q, record["annihilator"]))
    _equal(_mv(_transpose(up), u), (0, 0, 0), "left null vector")
    rotated = _mm(rotation, up[:2]) + _mm(rotation, up[2:])
    residual = _mv(_transpose(rotated), u)
    _equal(list(map(str, residual)), record["residual"], "rotated image")
    if not any(residual):
        raise ValueError("no obstruction to a shared latent action")


def _rn(n):
    """Round integral intermediates to 24 significant bits, ties to even."""
    if type(n) is not int or abs(n) > 2**53:
        raise ValueError("outside the exact integer domain of the cross-check")
    unit = 1 << max(0, abs(n).bit_length() - 24)
    high, low = divmod(abs(n), unit)
    if 2 * low > unit or (2 * low == unit and high % 2):
        high += 1
    result = (-unit if n < 0 else unit) * high
    # The unrounded integer fits exactly in binary64 before packing.
    _equal(result, unpack(">f", pack(">f", n))[0], "binary32 rounding")
    return result


def _binary32(record, round_sum=_rn, round_product=_rn):
    def dot32(x, y):
        acc = 0
        for a, b in zip(x, y, strict=True):
            acc = round_sum(acc + round_product(a * b))
        return acc

    q, w, latents = record["q"], record["w"], record["latents"]
    for vector in [q, *w, *latents]:
        for x in vector:
            _equal(_rn(x), x, "input representability")

    wt = _transpose(w)
    exact = [_dot(q, _mv(w, c)) for c in latents]
    _equal([_dot(_mv(wt, q), c) for c in latents], exact, "integer association")
    _equal(exact, record["exact"], "exact scores")

    projected = [dot32(q, column) for column in wt]
    absorbed = [dot32(projected, c) for c in latents]
    full = [dot32(q, [dot32(row, c) for row in w]) for c in latents]
    _equal(absorbed, record["absorbed"], "absorbed scores")
    _equal(full, record["materialized"], "materialized scores")

    # Positive IEEE binary32 encodings are monotone unsigned integers.
    if min(absorbed + full) <= 0:
        raise ValueError("ULP witness requires positive scores")
    bits = [int.from_bytes(pack(">f", x), "big") for x in absorbed + full]
    a, b, x, y = bits
    distances = [abs(a - x), abs(b - y)]
    _equal(distances, record["ulp_distance"], "ULP distances")
    if (a - b) * (x - y) >= 0 or max(distances) < 2:
        raise ValueError("missing strict top-1 reversal or multi-ULP drift")


def verify(record):
    check = {"commutator": _commutator, "coupled": _coupled,
             "rectangular": _rectangular, "binary32": _binary32}.get(record["kind"])
    if check is None:
        raise ValueError("unknown obstruction")
    check(record)


def _faults(row):
    if row["kind"] == "commutator":
        yield verify, dict(row, rotation=["2/5", "4/5"]), {}
        yield verify, dict(row, commuting=row["commuting"] + 1), {}
        yield verify, dict(row, norm2_sum=str(Q(row["norm2_sum"]) + 1)), {}
        if Q(row["rotation"][1]):
            yield _commutator, row, {"cross_sign": -1}
    elif row["kind"] == "coupled":
        yield _coupled, row, {"offset_sign": -1}
        yield verify, dict(row, commutes=not row["commutes"]), {}
        yield verify, dict(row, rotated=row["position_free"]), {}
        if not row["commutes"]:
            yield verify, dict(row, rotated=row["swapped"]), {}
    elif row["kind"] == "rectangular":
        yield verify, dict(row, annihilator=[0, 1, 1, 0]), {}
        yield verify, dict(row, residual=["0", "0", "0"]), {}
        yield verify, dict(row, rotation=["1", "0"], residual=["0", "0", "0"]), {}
    else:
        for field in ("absorbed", "materialized", "exact", "ulp_distance"):
            a, b = row[field]
            yield verify, {**row, field: [a + 1, b]}, {}
        if row["absorbed"] == row["exact"]:
            yield _binary32, row, {"round_sum": int}
        else:
            yield _binary32, row, {"round_product": int}


def mutations():
    count = 0
    for row in records():
        verify(row)
        for check, bad, options in _faults(row):
            try:
                check(bad, **options)
            except ValueError:
                count += 1
            else:
                raise ValueError(f"surviving {row['kind']} mutation")
    return count
