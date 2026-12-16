"""Construct exact witnesses or verify supplied witnesses against their inputs."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import absorption
from src.exact import (add, diag, dot, inner, matrix, mul, norm2, rank_witness,
                       rational, require, rref, scale, shape, sqrt_q, sub, transpose)


def encode(obj):
    if isinstance(obj, Q):
        return int(obj) if obj.denominator == 1 else str(obj)
    if type(obj) is dict:
        return {k: encode(v) for k, v in obj.items()}
    if type(obj) is list:
        return [encode(v) for v in obj]
    return obj


def dump(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "unexpected fields")


def vector(values):
    return matrix([values])[0]


def column(values):
    return transpose([vector(values)])


def witness(claims, name, computed):
    if claims is None:
        return computed
    require(name in claims, "missing witness")
    # Derived entries may exceed the input bit limit. Exact encodings can be
    # compared directly. Decode alternatives to diagnose false witnesses.
    if dump(claims[name]) == dump(encode(computed)):
        return computed
    return matrix(claims[name])


def lora(inputs, claims):
    fields(inputs, "w a b x")
    w, a, b = (matrix(inputs[k]) for k in ("w", "a", "b"))
    x = column(inputs["x"])
    m, n = shape(w)
    r = len(a)
    product = mul(b, a)
    delta = witness(claims, "delta", product)
    rank = rank_witness(delta)
    require(rank["rank"] <= r, "claimed update exceeds factor rank")
    require(delta == product, "incorrect factorization")
    merged = mul(add(w, delta), x)
    fused = add(mul(w, x), mul(b, mul(a, x)))
    residual = sub(merged, fused)
    require(norm2(residual) == 0, "associativity failure")
    dense = m * n
    factored = r * (m + n)
    # One multiply-accumulate per coefficient for a matrix-vector product.
    return dict(delta=delta, rank=rank, frobenius2=norm2(delta), merged=merged,
                fused=fused, residual=residual, dense_macs=dense,
                factor_macs=factored, saved_parameters=dense - factored,
                largest_cheaper_rank=(dense - 1) // (m + n),
                cheaper=int(factored < dense))


def merge(inputs, claims):
    fields(inputs, "b1 a1 b2 a2 case")
    b1, a1, b2, a2 = (matrix(inputs[k]) for k in ("b1", "a1", "b2", "a2"))
    half = Q(1, 2)
    d1, d2 = mul(b1, a1), mul(b2, a2)
    target = scale(half, add(d1, d2))
    naive = mul(scale(half, add(b1, b2)), scale(half, add(a1, a2)))
    defect = witness(claims, "defect", sub(naive, target))
    interference = scale(Q(-1, 4), mul(sub(b1, b2), sub(a1, a2)))
    require(defect == interference == sub(naive, target), "wrong averaging defect")
    block_b = scale(half, [u + v for u, v in zip(b1, b2, strict=True)])
    block_a = a1 + a2
    block_residual = sub(mul(block_b, block_a), target)
    require(norm2(block_residual) == 0, "block concatenation failed")
    left, right = mul(transpose(b1), b2), mul(a1, transpose(a2))
    overlap = inner(d1, d2)
    case = inputs["case"]
    require(case in ("obstruction", "orthogonal", "shared"), "unknown merge case")
    require(norm2(d1) > 0 and norm2(d2) > 0, "empty adapter")
    if case == "orthogonal":
        require(norm2(left) == norm2(right) == 0, "non-orthogonal factors")
        require(overlap == 0 and 4 * norm2(target) == norm2(d1) + norm2(d2),
                "interfering updates")
        require(norm2(defect) > 0, "expected averaging obstruction")
    elif case == "obstruction":
        require(norm2(defect) > 0, "no averaging obstruction")
    else:
        require((a1 == a2 or b1 == b2) and norm2(defect) == 0, "no shared factor")
    return dict(target=target, naive=naive, defect=defect, defect2=norm2(defect),
                block_b=block_b, block_a=block_a, block_residual=block_residual,
                left_gram=left, right_gram=right, overlap=overlap)


def scaling(inputs, claims):
    fields(inputs, "alpha")
    alpha = rational(inputs["alpha"])
    require(alpha > 0, "nonpositive scale")
    rows = []
    previous = None
    for r in (1, 4, 16, 64, 256):
        standard = alpha / r
        stable = alpha / sqrt_q(r)
        variance = stable * stable * r
        collapse = standard * standard * r
        require(variance == alpha ** 2 and collapse == alpha ** 2 / r,
                "incorrect variance multiplier")
        if previous is not None:
            require(collapse < previous, "variance did not decrease")
        rows.append(dict(r=r, standard=standard, stable=stable,
                         standard_variance=collapse, stable_variance=variance))
        previous = collapse
    return dict(rows=rows)


def pissa(inputs, claims):
    fields(inputs, "w u sigma v k x")
    w, u, v = (matrix(inputs[k]) for k in ("w", "u", "v"))
    x = column(inputs["x"])
    s, k = vector(inputs["sigma"]), inputs["k"]
    require(type(k) is int and 0 < k <= len(s), "invalid truncation rank")
    require(s == sorted(s, reverse=True) and s[-1] >= 0, "invalid singular values")
    ident = diag([Q(1)] * len(s))
    ut, vt = transpose(u), transpose(v)
    require(mul(ut, u) == ident and mul(vt, v) == ident, "non-orthonormal SVD")
    require(mul(mul(u, diag(s)), vt) == w, "incorrect SVD reconstruction")
    b = mul(transpose(ut[:k]), diag(s[:k]))
    a = vt[:k]
    update = mul(b, a)
    res = witness(claims, "residual", sub(w, update))
    overlap = inner(res, update)
    require(overlap == 0, "non-orthogonal residual")
    require(add(res, update) == w, "initial weight mismatch")
    forward = sub(add(mul(res, x), mul(b, mul(a, x))), mul(w, x))
    require(norm2(forward) == 0, "initial forward mismatch")
    total, retained, error = norm2(w), norm2(update), norm2(res)
    require(total == retained + error, "energy split failed")
    # Any rank-k column space captures at most the k largest squared singular values.
    cap = sum(q * q for q in s[:k])
    lower_bound = total - cap
    tail = sum((q * q for q in s[k:]), Q(0))
    rank = len(rref(update)[1])
    require(rank <= k and error == lower_bound == tail, "residual is not optimal")
    return dict(a=a, b=b, rank=rank, residual=res, forward_residual=forward,
                overlap=overlap, total2=total, retained2=retained, residual2=error,
                capture_bound=cap, error_lower_bound=lower_bound, tail2=tail)


def dora(inputs, claims):
    fields(inputs, "w a b m")
    w, a, b = (matrix(inputs[k]) for k in ("w", "a", "b"))
    v = add(w, mul(b, a))
    cols = transpose(v)
    mags = vector(inputs["m"])
    require(len(mags) == len(cols) and min(mags) > 0, "invalid magnitudes")
    lengths = [sqrt_q(dot(c, c)) for c in cols]
    require(min(lengths) > 0, "zero direction")
    unit = transpose([[z / length for z in c] for c, length in zip(cols, lengths)])
    direction = witness(claims, "direction", unit)
    require(all(dot(c, c) == 1 for c in transpose(direction)), "non-unit direction")
    require(direction == unit, "incorrect direction")
    weight = mul(direction, diag(mags))
    squares, cosines = [], []
    for c, y, length, mag in zip(cols, transpose(weight), lengths, mags, strict=True):
        square = dot(y, y)
        require(square == mag ** 2, "wrong column magnitude")
        cosine = dot(y, c) / (sqrt_q(square) * length)
        require(cosine == 1, "changed column direction")
        squares.append(square)
        cosines.append(cosine)
    return dict(v=v, lengths=lengths, direction=direction, weight=weight,
                magnitude2=squares, cosine=cosines)


PROVERS = dict(lora=lora, merge=merge, scaling=scaling, pissa=pissa, dora=dora)


def certify(kind, **inputs):
    inputs = encode(inputs)
    return dict(kind=kind, inputs=inputs, claims=encode(PROVERS[kind](inputs, None)))


def verify(record):
    require(type(record) is dict, "expected an object")
    kind = record.get("kind")
    if kind == "absorption":
        absorption.verify(record)
        return
    fields(record, "kind inputs claims")
    require(type(kind) is str and kind in PROVERS, "unknown certificate")
    claims = record["claims"]
    require(type(claims) is dict, "expected claim object")
    computed = PROVERS[kind](record["inputs"], claims)
    require(dump(claims) == dump(encode(computed)), "claim mismatch")
