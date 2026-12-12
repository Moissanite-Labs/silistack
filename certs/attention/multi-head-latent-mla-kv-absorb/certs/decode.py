"""Exact multi-head decode, with separate materialized and latent implementations."""

from copy import deepcopy
from fractions import Fraction as Q
from itertools import product


def _equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"decode mismatch in {label}")


# The grid varies every entry of both heads independently. Hidden, value and
# latent dimensions are one. Each key and query has two components.
_ALPHABET = (Q(-1, 2), Q(2, 3))


def _grid_record(length):
    # One query, one down-projection, L input tokens. Each head has six
    # projection entries and L-1 independent attention coefficients.
    return {"kind": "grid", "length": length, "alphabet": list(map(str, _ALPHABET)),
            "decodes": 2 ** (2 + length + 2 * (6 + length - 1))}


def _grid_heads(length):
    for p in product(_ALPHABET, repeat=6 + length - 1):
        yield (*p[:6], (*p[6:], 1 - sum(p[6:])))


def _scaled(x):
    # Each score and each output is homogeneous of degree five, with all
    # factors in (1/6) Z. Check divisibility before joining pairs as integers.
    numerator, remainder = divmod(x.numerator * 6**5, x.denominator)
    _equal(remainder, 0, "denominator")
    return numerator


def _grid_paths(h, down, tokens, head):
    q0, q1, k0, k1, v, o, weights = head
    query = q0 * h, q1 * h
    keys = [(k0 * (down * x), k1 * (down * x)) for x in tokens]
    values = [v * (down * x) for x in tokens]
    scores = tuple(_scaled(query[0] * a + query[1] * b) for a, b in keys)
    out = _scaled(o * sum(a * y for a, y in zip(weights, values, strict=True)))

    cache = [down * x for x in tokens]
    query_latent = (k0 * q0 + k1 * q1) * h
    absorbed = tuple(_scaled(query_latent * c) for c in cache)
    context = sum(weights[t] * cache[t] for t in range(len(tokens)))
    result = _scaled((o * v) * context)
    _equal((absorbed, result), (scores, out), "single grid head")
    return scores, out, absorbed, result


def _check_grid(length):
    count = 0
    for h, down, *tokens in product(_ALPHABET, repeat=length + 2):
        # Reuse each per-head computation across all its possible partners.
        paths = [_grid_paths(h, down, tokens, head) for head in _grid_heads(length)]
        for left, right in product(paths, repeat=2):
            s0, y0, latent_s0, latent_y0 = left
            s1, y1, latent_s1, latent_y1 = right
            if (s0, s1, y0 + y1) != (latent_s0, latent_s1, latent_y0 + latent_y1):
                raise ValueError("paired grid decode mismatch")
            count += 1
    return count


# (heads, hidden, key, value, latent, rotary, sequence length)
_SHAPES = (
    (2, 3, 2, 3, 1, 2, 1),
    (3, 4, 2, 2, 2, 4, 2),
    (4, 7, 3, 2, 2, 4, 3),
    (2, 5, 2, 3, 1, 2, 5),
    (6, 6, 3, 2, 3, 6, 7),
    (8, 8, 4, 3, 2, 4, 11),
    (4, 9, 3, 2, 4, 6, 16),
)
# Cosine numerator, sine numerator, hypotenuse for each successive plane.
_PLANES = ((3, 4, 5), (5, 12, 13), (8, -15, 17))


def _inputs(index):
    n, d, k, v, c, r, length = _SHAPES[index]
    state = index + 1

    def sample():
        nonlocal state
        state = (1664525 * state + 1013904223) % 2**32
        return Q(state % 17 - 8, 2 + (state >> 16) % 6)

    def matrix(m, width):
        return [[sample() for _ in range(width)] for _ in range(m)]

    heads = []
    for _ in range(n):
        weights = [sample() for _ in range(length - 1)]
        heads.append({"Q": matrix(k, d), "QR": matrix(r, d), "UK": matrix(k, c),
                      "UV": matrix(v, c), "O": matrix(d, v),
                      "weights": weights + [1 - sum(weights, Q())]})
    return {"query": matrix(1, d)[0], "tokens": matrix(length, d), "D": matrix(c, d),
            "KR": matrix(r, d), "heads": heads, "tq": length - 1,
            "times": list(range(length))}


def _literal(x):
    """Expand per-head keys and values. Rotate one time step at a time."""
    def dot(u, v):
        return sum(a * b for a, b in zip(u, v, strict=True))

    def apply(matrix, vector):
        return [dot(row, vector) for row in matrix]

    def rotate(vector, time):
        result = []
        for j in range(0, len(vector), 2):
            u, v = vector[j:j + 2]
            a, b, d = _PLANES[j // 2]
            if time < 0:
                b = -b
            for _ in range(abs(time)):
                u, v = (a*u - b*v) / d, (b*u + a*v) / d
            result.extend((u, v))
        return result

    latents = [apply(x["D"], token) for token in x["tokens"]]
    keys_r = [rotate(apply(x["KR"], h), t)
              for h, t in zip(x["tokens"], x["times"], strict=True)]
    heads = []
    for p in x["heads"]:
        _equal(sum(p["weights"]), 1, "normalization")
        q = apply(p["Q"], x["query"])
        qr = rotate(apply(p["QR"], x["query"]), x["tq"])
        keys = [apply(p["UK"], c) for c in latents]
        values = [apply(p["UV"], c) for c in latents]
        context = [dot(p["weights"], column) for column in zip(*values, strict=True)]
        heads.append({"content": [dot(q, k) for k in keys],
                      "position": [dot(qr, kr) for kr in keys_r],
                      "scores": [dot(q + qr, k + kr) for k, kr in zip(keys, keys_r, strict=True)],
                      "output": apply(p["O"], context)})
    output = list(map(sum, zip(*(head["output"] for head in heads), strict=True)))
    return {"heads": heads, "output": output}


def _compose(left, right):
    """Product of two rotations represented by their first columns."""
    a, b = left
    c, d = right
    return a*c - b*d, b*c + a*d


def _power(plane, time):
    a, b, d = _PLANES[plane]
    base = Q(a, d), Q(b if time >= 0 else -b, d)
    pair = Q(1), Q()
    n = abs(time)
    while n:
        if n & 1:
            pair = _compose(pair, base)
        base = _compose(base, base)
        n >>= 1
    return pair


def _rotate(vector, time):
    result = []
    for j in range(0, len(vector), 2):
        result.extend(_compose(_power(j // 2, time), vector[j:j + 2]))
    return result


def _project(matrix, vector):
    result = [Q()] * len(matrix)
    for j, element in enumerate(vector):
        for i, row in enumerate(matrix):
            result[i] += element * row[j]
    return result


def _multiply(left, right):
    columns = [_project(left, col) for col in zip(*right, strict=True)]
    return [list(row) for row in zip(*columns, strict=True)]


def _absorbed(x):
    """One shared cache. No key or value expansion in this decoder."""
    cache = [(_project(x["D"], h), _rotate(_project(x["KR"], h), t))
             for h, t in zip(x["tokens"], x["times"], strict=True)]
    width = len(x["D"]) + len(x["KR"])
    for c, kr in cache:
        _equal(len(c) + len(kr), width, "cache width")

    heads = []
    total = [Q()] * len(x["query"])
    for p in x["heads"]:
        key_map = _multiply(list(zip(*p["UK"], strict=True)), p["Q"])
        value_map = _multiply(p["O"], p["UV"])
        q = _project(key_map, x["query"])
        qr = _rotate(_project(p["QR"], x["query"]), x["tq"])
        context = [Q()] * len(q)
        content, position = [], []
        for (c, kr), weight in zip(cache, p["weights"], strict=True):
            content.append(sum(q[i] * z for i, z in enumerate(c)))
            position.append(sum(qr[i] * z for i, z in enumerate(kr)))
            for i, z in enumerate(c):
                context[i] += weight * z
        scores = [content[t] + position[t] for t in range(len(cache))]
        output = _project(value_map, context)
        for i, value in enumerate(output):
            total[i] += value
        heads.append({"content": content, "position": position,
                      "scores": scores, "output": output})
    return {"heads": heads, "output": total}


def _relative(x, expected):
    for t, time in enumerate(x["times"]):
        delta = time - x["tq"]
        for plane in range(len(x["KR"]) // 2):
            c, s = _power(plane, x["tq"])
            _equal(c*c + s*s, 1, "orthogonality")
            _equal(_compose((c, -s), _power(plane, time)), _power(plane, delta),
                   "relative rotation")
        kr = _rotate(_project(x["KR"], x["tokens"][t]), delta)
        for p, head in zip(x["heads"], expected["heads"], strict=True):
            qr = _project(p["QR"], x["query"])
            score = sum(a*b for a, b in zip(qr, kr, strict=True))
            _equal(score, head["position"][t], "relative score")


def _isolation(x, expected):
    # A mixed bilinear term survives one of the two masks on its subspace.
    # Zero each side separately, keeping the other side live.
    def zero(matrix):
        return [[Q()] * len(row) for row in matrix]

    for key, query, remaining in (("KR", "QR", "content"), ("D", "Q", "position")):
        masked_keys = {**x, key: zero(x[key])}
        masked_queries = {**x, "heads": [{**p, query: zero(p[query])} for p in x["heads"]]}
        for case in (masked_keys, masked_queries):
            isolated = _absorbed(case)
            for result, head in zip(isolated["heads"], expected["heads"], strict=True):
                _equal(result["scores"], head[remaining], "subspace leakage")


def _text(obj):
    if isinstance(obj, Q):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _text(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_text(x) for x in obj]
    return obj


def records():
    for length in (1, 2, 3):
        yield _grid_record(length)
    for i, shape in enumerate(_SHAPES):
        x = _inputs(i)
        yield {"kind": "dense", "shape": list(shape), "inputs": _text(x),
               "expected": _text(_literal(x))}


def verify(record):
    if not isinstance(record, dict):
        raise ValueError("invalid decode record")
    if record.get("kind") == "grid":
        length = record.get("length")
        if type(length) is not int or length not in (1, 2, 3):
            raise ValueError("invalid grid length")
        _equal(record, _grid_record(length), "grid specification")
        _equal(_check_grid(length), record["decodes"], "grid coverage")
        return
    _equal(set(record), {"kind", "shape", "inputs", "expected"}, "dense fields")
    _equal(record["kind"], "dense", "record kind")
    shape = record["shape"]
    if not isinstance(shape, list) or any(type(n) is not int for n in shape):
        raise ValueError("invalid dense shape")
    x = _inputs(_SHAPES.index(tuple(shape)))
    _equal(record["inputs"], _text(x), "dense inputs")
    expected = _literal(x)
    _equal(record["expected"], _text(expected), "dense reference")
    _equal(_absorbed(x), expected, "absorbed decode")
    _relative(x, expected)
    _isolation(x, expected)
    for shift in (-9, 11):
        moved = {**x, "times": [t + shift for t in x["times"]], "tq": x["tq"] + shift}
        _equal(_absorbed(moved), expected, "joint translation")


def mutations():
    """Inject errors on the latent path only and run the usual comparisons."""
    x = _inputs(2)
    expected = _literal(x)
    _equal(_absorbed(x), expected, "mutation control")
    count = 0
    for name in ("UK", "Q", "UV", "O", "QR", "D", "KR", "time", "weights"):
        mutated = deepcopy(x)
        p = mutated["heads"][1]
        if name == "time":
            mutated["times"][0] += 1
        elif name == "weights":
            p["weights"].reverse()
        elif name in p:
            p[name][0][0] += 1
        else:
            mutated[name][0][0] += 1
        actual = _absorbed(mutated)
        try:
            _equal(actual, expected, "absorbed decode")
        except ValueError:
            count += 1
        else:
            raise ValueError(f"undetected decode fault in {name}")
    return count
