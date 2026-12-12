"""Exact frozen-base identity and a failure of merge followed by re-encoding.

For any compatible matrices, coefficient i,j of the merged map is
W[i,j] + (alpha/r) sum_k B[i,k] A[k,j], where W is the decoded base.
Multiplication by x[j] and summation over j commute with the finite sum
over k by distributivity. This gives W x + (alpha/r) B (A x) for every x.
A fresh block maximum and nearest-level selection need not commute with
either operation. Here each output row occupies one complete block.
"""

from bisect import bisect_left
from fractions import Fraction as F


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _inputs():
    scales = [F(3, 4), F(5, 4), F(7, 8)]
    codes = [[(5 * j + 3 * (j // 16) + 7 * i) % 16 for j in range(64)]
             for i in range(3)]
    a = [[F((5 * j + 2) % 11 - 5, 64) for j in range(64)],
         [F((3 * j + 4) % 13 - 6, 96) for j in range(64)]]
    b = [[1, -2], [2, 1], [-1, 3]]
    x = [F(2 * ((7 * j) % 19) - 19, 16) for j in range(64)]
    return scales, codes, a, b, x


def _mv(matrix, vector):
    _require(matrix and vector and all(len(row) == len(vector) for row in matrix),
             "incompatible matrix and vector")
    return [sum(a * x for a, x in zip(row, vector, strict=True)) for row in matrix]


def _pack(rows):
    return [bytes(lo | (hi << 4) for lo, hi in zip(row[::2], row[1::2], strict=True)).hex()
            for row in rows]


def _decode(levels, scales, codes):
    return [[scale * levels[q] for q in row]
            for scale, row in zip(scales, codes, strict=True)]


def generate(levels):
    scales, codes, a, b, x = _inputs()
    base = _decode(levels, scales, codes)
    gain = F(3, len(a))
    columns = list(zip(*a, strict=True))
    merged = [[w + gain * d for w, d in zip(row, _mv(columns, factors), strict=True)]
              for row, factors in zip(base, b, strict=True)]
    cuts = [(l + r) / 2 for l, r in zip(levels, levels[1:])]
    maxima = [max(map(abs, row)) for row in merged]
    fresh = [[bisect_left(cuts, v / m) for v in row]
             for row, m in zip(merged, maxima, strict=True)]
    decoded = _decode(levels, maxima, fresh)
    i, j = next((i, j) for i in range(3) for j in range(64)
                if merged[i][j] != decoded[i][j])
    return {
        "adapter_equivalence": {
            "alpha": 3, "rank": len(a), "basis_count": len(x),
            "packed": _pack(codes), "scales": list(map(str, scales)),
            "dense": list(map(str, _mv(merged, x))),
        },
        "merge_drift": {
            "packed": _pack(fresh), "scales": list(map(str, maxima)),
            "dense": list(map(str, _mv(decoded, x))), "row": i, "column": j,
            "exact": str(merged[i][j]), "rounded": str(decoded[i][j]),
        },
    }


def _unpack(rows):
    _require(type(rows) is list and len(rows) == 3, "expected three blocks")
    result = []
    for row in rows:
        _require(type(row) is str and len(row) == 64 and bytes.fromhex(row).hex() == row,
                 "expected a canonical packed block")
        result.append([q for byte in bytes.fromhex(row) for q in (byte & 15, byte >> 4)])
    return result


def _nonzero_minor(matrix):
    return matrix[0][0] * matrix[1][1] != matrix[0][1] * matrix[1][0]


def verify(evidence, levels):
    """Check columns by applying the split map to the coordinate vectors."""
    _require(type(evidence) is dict and evidence.keys() == {"adapter_equivalence", "merge_drift"},
             "adapter claims")
    frozen, drift = evidence["adapter_equivalence"], evidence["merge_drift"]
    common = {"packed", "scales", "dense"}
    _require(type(frozen) is dict and frozen.keys() == common | {"alpha", "rank", "basis_count"},
             "frozen map fields")
    _require(type(drift) is dict and drift.keys() == common | {"row", "column", "exact", "rounded"},
             "drift fields")
    for key, value in (("alpha", 3), ("rank", 2), ("basis_count", 64)):
        _require(type(frozen[key]) is int and frozen[key] == value, key)

    scales, codes, a, b, x = _inputs()
    _require(_nonzero_minor(a) and _nonzero_minor(b), "rank deficient factors")
    _require(frozen["scales"] == list(map(str, scales)) and _unpack(frozen["packed"]) == codes,
             "base changed")
    base = _decode(levels, scales, codes)
    gain = F(frozen["alpha"], frozen["rank"])

    def split(wx, ax):
        return [w + gain * u for w, u in zip(wx, _mv(b, ax), strict=True)]

    # W e_j and A e_j are precisely columns j of W and A.
    merged = [[w + gain * (b[i][0] * a[0][j] + b[i][1] * a[1][j])
               for j, w in enumerate(row)] for i, row in enumerate(base)]
    for w, u, column in zip(zip(*base, strict=True), zip(*a, strict=True),
                            zip(*merged, strict=True), strict=True):
        _require(split(w, u) == list(column), "basis vector mismatch")
    dense = split(_mv(base, x), _mv(a, x))
    _require(len(x) == frozen["basis_count"] and _mv(merged, x) == dense
             and frozen["dense"] == list(map(str, dense)), "frozen map mismatch")

    maxima = [max(map(abs, row)) for row in merged]
    _require(drift["scales"] == list(map(str, maxima)), "incorrect new block maxima")
    fresh = _unpack(drift["packed"])
    for row, scale, indices in zip(merged, maxima, fresh, strict=True):
        grid = [scale * q for q in levels]
        for value, index in zip(row, indices, strict=True):
            # min keeps the first index at a tie.
            nearest = min(range(16), key=lambda k: abs(value - grid[k]))
            _require(index == nearest, "incorrect re-encoding")
    decoded = _decode(levels, maxima, fresh)
    output = _mv(decoded, x)
    _require(output != dense and drift["dense"] == list(map(str, output)), "no output drift")
    i, j = drift["row"], drift["column"]
    _require(type(i) is int and type(j) is int and 0 <= i < 3 and 0 <= j < 64,
             "invalid drift coordinate")
    _require(merged[i][j] != decoded[i][j] and drift["exact"] == str(merged[i][j])
             and drift["rounded"] == str(decoded[i][j]), "invalid coefficient witness")
