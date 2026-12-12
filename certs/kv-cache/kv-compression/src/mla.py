"""Exact multi-head attention with shared latent keys and values.

All projections multiply row vectors on the right. A head's wo is its row
block of the full output matrix. The supplied alpha rows are rational
attention distributions. No exponential or softmax evaluation is required.
"""

import re
from fractions import Fraction


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(obj, *names):
    _require(type(obj) is dict and set(obj) == set(names), "invalid fields")


def _number(value):
    if type(value) in (int, Fraction):
        return Fraction(value)
    # Restrict the syntax before conversion so a short exponent cannot
    # expand to an arbitrarily large numerator or denominator.
    if type(value) is str and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value):
        x = Fraction(value)
        if str(x) == value:
            return x
    raise ValueError("expected an integer or reduced rational")


def _array(items, size=None):
    _require(type(items) is list and items and (size is None or len(items) == size),
             "invalid array length")
    return items


def _vector(items, size=None):
    return [_number(x) for x in _array(items, size)]


def _matrix(items, rows=None, cols=None):
    _array(items, rows)
    width = cols if cols is not None else len(_array(items[0]))
    return [_vector(row, width) for row in items]


def _transpose(matrix):
    return list(zip(*matrix, strict=True))


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _project(x, matrix):
    return [_dot(x, col) for col in _transpose(matrix)]


def _multiply(left, right):
    return [_project(row, right) for row in left]


def _rotation(pair):
    c, s = _vector(pair, 2)
    _require(c * c + s * s == 1, "rotation must preserve length")
    return [[c, -s], [s, c]]


def _obstruction(q, key, latent, uk_t, absorbed, rq, rk, relative):
    """Evaluate both sides and independently contract their commutator."""
    coupled = _dot(_project(q, rq), _project(key, rk))
    naive = _dot(_project(absorbed, relative), latent)
    left = _multiply(relative, uk_t)
    right = _multiply(uk_t, relative)
    commutator = [[a - b for a, b in zip(x, y, strict=True)]
                  for x, y in zip(left, right, strict=True)]
    gap = _dot(_project(q, commutator), latent)
    _require(coupled - naive == gap, "commutator contraction failed")
    return coupled, naive, gap


def _encode(value):
    if type(value) is dict:
        return {k: _encode(v) for k, v in value.items()}
    if type(value) is list:
        return [_encode(x) for x in value]
    return str(value)


def certify(inputs):
    """Return exact claims for one query and any positive latent rank.

    The optional positional channel uses two shared key coordinates per token.
    Swapping the rotation with uk transpose is defined here only when both
    content dimensions equal two. In that case we also measure its error.
    """
    _require(type(inputs) is dict, "expected inputs")
    positional = "position" in inputs
    _fields(inputs, "hidden", "cache", "heads", *(["position"] if positional else []))
    hidden = _vector(inputs["hidden"])
    cache = _matrix(inputs["cache"])
    heads = _array(inputs["heads"])
    length, rank = len(cache), len(cache[0])
    count = len(heads)
    if positional:
        pos = inputs["position"]
        _fields(pos, "query_rotation", "key_rotations", "queries", "keys")
        rq = _rotation(pos["query_rotation"])
        rotations = [_rotation(p) for p in _array(pos["key_rotations"], length)]
        queries = _matrix(pos["queries"], count, 2)
        keys = _matrix(pos["keys"], length, 2)

    claims = {"logits": [], "absorbed_keys": [], "fused_values": []}
    if positional:
        claims["decoupled"] = []
    width = output_dim = None
    attended, stacked, contributions = [], [], []
    for i, head in enumerate(heads):
        _fields(head, "wq", "uk", "uv", "wo", "alpha")
        wq = _matrix(head["wq"], len(hidden), width)
        width = len(wq[0])
        uk = _matrix(head["uk"], rank, width)
        uv = _matrix(head["uv"], rank, width)
        wo = _matrix(head["wo"], width, output_dim)
        output_dim = len(wo[0])
        alpha = _vector(head["alpha"], length)
        _require(sum(alpha) == 1 and min(alpha) >= 0, "invalid attention distribution")

        q = _project(hidden, wq)
        expanded = _multiply(cache, uk)
        logits = [_dot(q, k) for k in expanded]
        uk_t = _transpose(uk)
        projection = _multiply(wq, uk_t)
        absorbed = _project(hidden, projection)
        scores = [_dot(absorbed, t) for t in cache]
        _require(logits == scores, "key absorption failed")
        claims["logits"].append(logits)
        claims["absorbed_keys"].append(projection)

        # The expanded path uses one output projection on concatenated heads.
        attended.extend(_project(alpha, _multiply(cache, uv)))
        stacked.extend(wo)
        fusion = _multiply(uv, wo)
        contributions.append(_project(_project(alpha, cache), fusion))
        claims["fused_values"].append(fusion)

        if positional:
            combined, boundary = [], []
            for t, rk in enumerate(rotations):
                direct = _dot(q + _project(queries[i], rq),
                              expanded[t] + _project(keys[t], rk))
                relative = _multiply(rq, _transpose(rk))
                separate = scores[t] + _dot(_project(queries[i], relative), keys[t])
                _require(direct == separate, "decoupled score failed")
                combined.append(direct)
                if width == rank == 2:
                    boundary.append(_obstruction(q, expanded[t], cache[t], uk_t,
                                                 absorbed, rq, rk, relative))
            claims["decoupled"].append(combined)
            if boundary:
                for name, row in zip(("coupled", "naive", "gaps"),
                                     _transpose(boundary), strict=True):
                    claims.setdefault(name, []).append(list(row))

    output = _project(attended, stacked)
    _require(output == [sum(col) for col in _transpose(contributions)], "value fusion failed")
    claims["output"] = output
    expanded_size = 2 * count * width
    extra = 2 if positional else 0
    claims["content_fraction"] = Fraction(rank, expanded_size)
    claims["total_fraction"] = Fraction(rank + extra, expanded_size + extra)
    return _encode(claims)


def verify(record):
    """Check a certificate, including a nonzero obstruction for RoPE witnesses."""
    _fields(record, "kind", "name", "inputs", "claims")
    _require(type(record["name"]) is str and record["name"], "invalid name")
    claims = certify(record["inputs"])
    kind = "rope" if "decoupled" in claims else "mla"
    _require(record["kind"] == kind, "wrong certificate kind")
    if kind == "rope":
        _require(any(x != "0" for row in claims.get("gaps", []) for x in row),
                 "missing coupled obstruction")
    _require(record["claims"] == claims, "invalid absorption claims")


def _sample(count, width, rank, length, hidden_dim, output_dim):
    """Small deterministic projections with per-head attention distributions."""
    def block(rows, cols, seed):
        return [[((seed + j + 3) * (i + 2) + seed + i * i + j * j) % 13 - 6
                 for j in range(cols)] for i in range(rows)]

    heads = []
    for i in range(count):
        weights = [1 + (j + i) % length for j in range(length)]
        heads.append({
            "wq": block(hidden_dim, width, 4 * i + 1),
            "uk": block(rank, width, 4 * i + 2),
            "uv": block(rank, width, 4 * i + 3),
            "wo": block(width, output_dim, 4 * i + 4),
            "alpha": [str(Fraction(w, sum(weights))) for w in weights],
        })
    return {"hidden": block(1, hidden_dim, 5)[0],
            "cache": block(length, rank, 6), "heads": heads}


def records():
    """Include ranks below and above head width and two positional examples."""
    examples = {
        "rank-one": _sample(4, 4, 1, 3, 2, 2),
        "four-head": _sample(4, 4, 2, 5, 3, 3),
        "rectangular": _sample(3, 5, 3, 4, 4, 2),
        "wide-latent": _sample(2, 2, 3, 3, 2, 3),
    }
    examples["rectangular"]["cache"][0][1] = "-3/7"
    examples["four-head"]["heads"][1]["wq"][2][0] = "1/3"
    simple = _sample(2, 2, 2, 2, 2, 2)
    simple["hidden"] = [1, 0]
    simple["cache"][0] = [0, 1]
    simple["heads"][0].update(wq=[[1, 0], [0, 1]], uk=[[1, 0], [0, 2]])
    simple["position"] = {
        "query_rotation": ["3/5", "4/5"],
        "key_rotations": [[1, 0], ["3/5", "4/5"]],
        "queries": [[2, 1], [-1, 3]],
        "keys": [[1, 1], [2, -1]],
    }
    examples["diagonal-obstruction"] = simple

    longer = _sample(3, 2, 2, 4, 3, 2)
    longer["position"] = {
        "query_rotation": ["-117/125", "44/125"],
        "key_rotations": [[1, 0], ["3/5", "4/5"], ["-7/25", "24/25"],
                          ["-117/125", "44/125"]],
        "queries": [[1, 2], [-2, 3], [3, "1/2"]],
        "keys": [[0, 1], [2, -1], [1, -3], ["1/3", 2]],
    }
    examples["relative-positions"] = longer
    return [{"kind": "rope" if "position" in x else "mla", "name": name,
             "inputs": x, "claims": certify(x)} for name, x in examples.items()]
