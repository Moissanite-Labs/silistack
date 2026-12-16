"""Grouped queries over affine, orthogonally rotated key and value rows."""

import re
from fractions import Fraction as F


def _require(ok):
    if not ok:
        raise ValueError("invalid quantization certificate")


def _number(x):
    _require(type(x) is int or (type(x) is str and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", x)))
    try:
        value = F(x)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc
    _require(str(value) == str(x))
    return value


def _vector(v, n):
    _require(type(v) is list and len(v) == n)
    return list(map(_number, v))


def _dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def _project(x, matrix):
    return [_dot(x, col) for col in zip(*matrix, strict=True)]


def _delta(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def _plus(x, y):
    return [a+b for a, b in zip(x, y, strict=True)]


def _norm(x):
    return _dot(x, x)


def _sse(rows, approx):
    return sum(_norm(_delta(x, y)) for x, y in zip(rows, approx, strict=True))


def _strings(x):
    if isinstance(x, list):
        return [_strings(v) for v in x]
    if isinstance(x, dict):
        return {k: _strings(v) for k, v in x.items()}
    return str(x)


def _channel(rows, rotation, step, zero, bits):
    length = len(rows)
    mean = [sum(c)/length for c in zip(*rows)]
    rt = list(zip(*rotation))
    lo, hi = -(1 << (bits-1)), (1 << (bits-1))-1
    residuals = [_delta(x, mean) for x in rows]

    def encode(x, scale):
        return [max(lo, min(hi, round(y/s) + z))
                for y, s, z in zip(_project(x, rotation), scale, zero)]

    def decode(code, scale):
        return [(a-z)*s for a, z, s in zip(code, zero, scale)]

    codes = [encode(x, step) for x in residuals]
    rotated = [decode(c, step) for c in codes]
    stripped = [_project(v, rt) for v in rotated]
    centered = [_plus(mean, v) for v in stripped]
    raw = [_project(decode(encode(x, step), step), rt) for x in rows]
    # Also fit the raw grid per channel so the outlier comparison needs no clipping.
    peaks = [max(map(abs, c)) for c in zip(*[_project(x, rotation) for x in rows])]
    fitted = [p / min(hi-z, z-lo) if p else F(1) for p, z in zip(peaks, zero)]
    calibrated = [_project(decode(encode(x, fitted), fitted), rt) for x in rows]

    cross = 2 * sum(_dot(mean, _delta(x, y)) for x, y in zip(residuals, stripped))
    offset = length * _norm(mean)
    omitted, corrected, uncentered = (_sse(rows, y) for y in (stripped, centered, raw))
    _require(omitted - corrected == offset + cross)
    errors = [_delta(_project(x, rotation), y) for x, y in zip(residuals, rotated)]
    _require(sum(map(_norm, errors)) == corrected)
    for x, y, e in zip(rows, centered, errors):
        _require(_project(_delta(x, y), rotation) == e)
    report = {"mean": mean, "codes": codes, "reconstruction": centered,
              "raw_codes": [encode(x, step) for x in rows],
              "sse": {"raw": uncentered, "omitted": omitted, "centered": corrected,
                      "calibrated": _sse(rows, calibrated)},
              "offset_energy": offset, "cross": cross,
              "mse_gain": (uncentered - corrected)/length,
              "code_change": uncentered - omitted, "fitted_step": fitted}
    return report, rotated, raw, calibrated


def _key_scores(q, keys, rotation, state):
    from src.drift import rounded

    claim, rotated, raw, calibrated = state
    mean = claim["mean"]
    exact = [_dot(q, x) for x in keys]
    rq = _project(q, rotation)
    fused = [_dot(q, mean) + _dot(rq, x) for x in rotated]
    _require(fused == [_dot(q, x) for x in claim["reconstruction"]])
    bf16 = [[rounded(v, 8) for v in x] for x in keys]
    restored = [_plus(mean, [rounded(v, 8) for v in _delta(x, mean)]) for x in keys]
    scores = {"centered": fused}
    for name, decoded in (("raw", raw), ("calibrated", calibrated),
                          ("bf16", bf16), ("centered_bf16", restored)):
        scores[name] = [_dot(q, x) for x in decoded]
    relative = {k: [abs((x-y)/x) if x else "undefined" for x, y in zip(exact, row)]
                for k, row in scores.items()}
    return {"exact": exact, "scores": scores, "relative": relative}


def certify(inputs):
    """Each group shares a cache, rotation, affine grid and attention row length."""
    _require(type(inputs) is dict and set(inputs) == {"groups", "heads", "bits"})
    groups, heads, bits = (inputs[k] for k in ("groups", "heads", "bits"))
    _require(type(bits) is int and bits in (2, 4, 8))
    _require(type(groups) is list and groups and type(heads) is list and heads)
    states, reports, results = [], [], []
    for group in groups:
        _require(type(group) is dict and set(group) == {"K", "V", "rotation", "step", "zero"})
        zero = group["zero"]
        _require(type(zero) is list and zero)
        # Keep a nonzero symmetric range about the zero point for calibration.
        _require(all(type(z) is int and -(1 << (bits-1)) < z < (1 << (bits-1))-1
                     for z in zero))
        width = len(zero)
        step = _vector(group["step"], width)
        _require(min(step) > 0)

        def matrix(name):
            rows = group[name]
            _require(type(rows) is list and rows)
            return [_vector(x, width) for x in rows]

        k, v, rotation = map(matrix, ("K", "V", "rotation"))
        _require(len(k) == len(v) and len(rotation) == width)
        for i, a in enumerate(rotation):
            for j, b in enumerate(rotation):
                _require(_dot(a, b) == int(i == j))
        ks, vs = [_channel(rows, rotation, step, zero, bits) for rows in (k, v)]
        states.append((k, v, rotation, ks, vs))
        reports.append({"K": ks[0], "V": vs[0]})

    for head in heads:
        _require(type(head) is dict and set(head) == {"group", "query", "alpha"})
        g = head["group"]
        _require(type(g) is int and 0 <= g < len(groups))
        k, v, rotation, ks, vs = states[g]
        q = _vector(head["query"], len(rotation))
        alpha = _vector(head["alpha"], len(k))
        _require(min(alpha) >= 0 and sum(alpha) == 1)
        result = _key_scores(q, k, rotation, ks)
        pooled = _project(alpha, vs[1])
        value = _plus(vs[0]["mean"], _project(pooled, list(zip(*rotation))))
        _require(value == _project(alpha, vs[0]["reconstruction"]))
        result["value"] = value
        result["value_error"] = _delta(_project(alpha, v), value)
        results.append(result)
    return _strings({"groups": reports, "heads": results})


def verify(record):
    _require(type(record) is dict and set(record) == {"kind", "name", "inputs", "claims"})
    _require(record["kind"] == "quant" and type(record["name"]) is str and record["name"])
    _require(certify(record["inputs"]) == record["claims"])


def records():
    identity = [[1, 0], [0, 1]]
    turn = [["3/5", "-4/5"], ["4/5", "3/5"]]
    offset = {"K": [[63, 1], [65, -1]], "V": [[1, 2], [-1, 3]],
              "rotation": identity, "step": [256, 1], "zero": [0, 0]}
    ties = {"K": [[0, 1], [1, 0]], "V": [[4, 1], [3, 1]],
            "rotation": identity, "step": [1, 1], "zero": [0, 0]}
    rotated = {"K": [[-7, 12], [5, 4], [4, "2/3"]], "V": [[9, 1], [0, 2], [-6, 3]],
               "rotation": turn, "step": ["1/2", "3/2"], "zero": [-1, 2]}
    other = {"K": [[6, 1], [6, -1], [7, 0]], "V": [[2, -7], [1, 3], [2, -4]],
             "rotation": identity, "step": ["1/4", 2], "zero": [1, 0]}
    big = {"K": [[65793, 65791, 1], [65791, 65793, 1]],
           "V": [[2, 6, -1], [4, 6, 1]], "step": [1, 1, 1], "zero": [0, 0, 0],
           "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    examples = []
    for name, groups in (("offset", [offset]), ("ties", [ties]),
                         ("rotated", [rotated, other]), ("outlier", [big])):
        heads = []
        for i, g in enumerate(groups):
            queries = ([[1, -1, "-2047/1024"], [1, -1, 0]] if g is big
                       else [[2, -1], ["1/3", 2]])
            for q in queries:
                alpha = ["1/3", "2/3"] if len(g["K"]) == 2 else ["1/2", "1/3", "1/6"]
                heads.append({"group": i, "query": q, "alpha": alpha})
        x = {"groups": groups, "heads": heads, "bits": 4}
        examples.append({"kind": "quant", "name": name, "inputs": x, "claims": certify(x)})
    return examples
