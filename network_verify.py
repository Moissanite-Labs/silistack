"""Check matrix identities, reconstruct Jacobians and verify analytic gap bounds."""

from copy import deepcopy
from fractions import Fraction


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _rational(text):
    _require(isinstance(text, str), "rational string required")
    q = Fraction(text)
    _require(text == str(q), "unreduced rational")
    return q


def _vector(raw, length):
    _require(isinstance(raw, list) and len(raw) == length, "invalid vector shape")
    return [_rational(v) for v in raw]


def _read(block, d, h, transformed=False):
    keys = {"gate", "up", "down", "value" if transformed else "x"}
    _require(isinstance(block, dict) and block.keys() == keys, "invalid matrix block")
    result = {}
    if not transformed:
        result["x"] = [_vector(block["x"], d)]
    for key, rows, cols in (("gate", d, h), ("up", d, h), ("down", h, d)):
        data = block[key]
        _require(isinstance(data, list) and len(data) == rows, "invalid matrix height")
        result[key] = [_vector(row, cols) for row in data]
    return result


def _mm(a, b):
    columns = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in columns] for row in a]


def _diagonal(vec):
    return [[v if j == k else 0 for k in range(len(vec))] for j, v in enumerate(vec)]


def _output(p, op):
    g = _mm(p["x"], p["gate"])[0]
    u = _mm(p["x"], p["up"])[0]
    if op in ("geglu", "swiglu"):
        # One row per distinct atom, one column per output component.
        grouped = [[b if a == z else 0 for a, b in zip(g, u)] for z in sorted(set(g))]
        coefficients = _mm(grouped, p["down"])
        return [[str(z), list(map(str, v))] for z, v in zip(sorted(set(g)), coefficients)]
    if op == "reglu":
        g = [max(0, a) for a in g]
    return _mm([[a * b for a, b in zip(g, u)]], p["down"])[0]


def _check_maps(row, p, d, h, op):
    lg, lu = _vector(row["gate_scale"], h), _vector(row["up_scale"], h)
    _require(min(lg + lu) > 0, "scales must be positive")
    smooth = op in ("geglu", "swiglu")
    if smooth:
        _require(lg == [1] * h, "invalid smooth gate scaling")
    inv = _diagonal([1 / (g * u) for g, u in zip(lg, lu)])

    perm = row["permutation"]
    _require(isinstance(perm, list) and len(perm) == h and
             all(type(i) is int and 0 <= i < h for i in perm), "invalid indices")
    matrix = [[int(i == j) for j in perm] for i in range(h)]
    transpose = list(zip(*matrix))
    _require(_mm(transpose, matrix) == _diagonal([1] * h), "nonorthogonal permutation")

    y = _output(p, op)
    _require(row["value"] == (y if smooth else list(map(str, y))), "incorrect output")
    for name, gate, up, down in (("scaled", _diagonal(lg), _diagonal(lu), inv),
                                 ("permuted", matrix, matrix, transpose)):
        transformed = _read(row[name], d, h, transformed=True)
        _require(transformed["gate"] == _mm(p["gate"], gate), "wrong gate transform")
        _require(transformed["up"] == _mm(p["up"], up), "wrong up transform")
        _require(transformed["down"] == _mm(down, p["down"]), "wrong down transform")
        transformed["x"] = p["x"]
        _require(_output(transformed, op) == y, "nonzero output residual")
        _require(row[name]["value"] == row["value"], "incorrect transformed output")


def _entries(matrix):
    for row in matrix:
        yield from row


def _derivative_check(row, p, d, h, op):
    direction = _read(row["direction"], d, h)
    gradient = _read(row["gradient"], d, h)
    adjoint = _vector(row["adjoint"], d)
    claimed = _vector(row["jvp"], d)
    # A single coordinate changes each gate argument by at most step * bound.
    margin = min(map(abs, _mm(p["x"], p["gate"])[0]))
    bound = max(map(abs, p["x"][0] + list(_entries(p["gate"]))))
    if op == "reglu":
        _require(margin > 0, "ReLU kink has no unique derivative")
    step = margin / (2 * (1 + bound)) if op == "reglu" else Fraction(1)

    jvp = [Fraction(0)] * d
    pairing = Fraction(0)
    for name, block in p.items():
        for i, values in enumerate(block):
            for j, base in enumerate(values):
                # Each one-coordinate restriction is at most quadratic here.
                values[j] = base + step
                plus = _output(p, op)
                values[j] = base - step
                minus = _output(p, op)
                values[j] = base
                column = [(a - b) / (2 * step) for a, b in zip(plus, minus)]
                pullback = sum(a * b for a, b in zip(column, adjoint))
                _require(pullback == gradient[name][i][j], "gradient mismatch")
                tangent = direction[name][i][j]
                pairing += tangent * gradient[name][i][j]
                for k in range(d):
                    jvp[k] += tangent * column[k]
    _require(claimed == jvp, "JVP mismatch")
    _require(sum(a * b for a, b in zip(claimed, adjoint)) == pairing, "adjoint mismatch")


def _gap(row, op):
    _require(row.keys() == {"operator", "z", "alpha", "argument", "slope_floor",
                            "gap_sign", "gap_floor"}, "invalid obstruction fields")
    z, alpha = _rational(row["z"]), _rational(row["alpha"])
    _require(z != 0 and alpha > 0 and alpha != 1, "degenerate obstruction")
    t = _rational(row["argument"])
    _require(t == alpha * z and max(abs(z), abs(t)) <= 2, "argument outside proof domain")
    # e <= 1 + 1 + (1/2) / (1 - 1/3) < 3 and sqrt(2*pi) < sqrt(8) < 3.
    cap = 3
    _require(2 + Fraction(1, 2) / (1 - Fraction(1, 3)) < cap and 8 < cap**2,
             "insufficient analytic upper bound")
    denominator = 2 + 2 * cap**2 if op == "swiglu_gap" else cap * cap**2
    _require(_rational(row["slope_floor"]) == Fraction(1, denominator), "slope bound")
    _require(row["gap_sign"] == ("+" if alpha > 1 else "-"), "wrong sign")
    floor = z**2 * abs(alpha - 1) / denominator
    _require(_rational(row["gap_floor"]) == floor and floor > 0, "wrong gap bound")


def verify(row):
    """Validate one complete certificate. Every failed check raises ValueError."""
    try:
        _require(isinstance(row, dict), "network record must be a dictionary")
        op = row["operator"]
        if op in ("swiglu_gap", "geglu_gap"):
            return _gap(row, op)
        _require(op in ("swiglu", "geglu", "bilinear", "reglu"), "unknown operator")
        fields = {"operator", "permutation", "parameters", "gate_scale", "up_scale",
                  "value", "scaled", "permuted"}
        if op in ("bilinear", "reglu"):
            fields.update(("direction", "adjoint", "jvp", "gradient"))
        _require(row.keys() == fields, "invalid network fields")
        d, h = len(row["parameters"]["x"]), len(row["permutation"])
        _require(d > 0 and h > 0, "empty dimension")
        p = _read(row["parameters"], d, h)
        _check_maps(row, p, d, h, op)
        if "jvp" in row:
            _derivative_check(row, p, d, h, op)
    except (TypeError, KeyError, IndexError, ZeroDivisionError) as exc:
        raise ValueError("malformed network record") from exc


def mutations(row):
    """Inject independent semantic errors, preserving the original record."""
    if row["operator"].endswith("_gap"):
        for field in ("slope_floor", "argument", "gap_floor"):
            yield {**row, field: str(_rational(row[field]) + 1)}
        yield {**row, "gap_sign": "-" if row["gap_sign"] == "+" else "+"}
        yield {**row, "alpha": "1"}
        return

    def change(*path, replacement=None):
        out = deepcopy(row)
        obj = out
        for key in path[:-1]:
            obj = obj[key]
        key = path[-1]
        obj[key] = str(_rational(obj[key]) + 1) if replacement is None else replacement
        return out

    yield change("permutation", 0, replacement=row["permutation"][1])
    yield change("gate_scale", 0, replacement="0")
    yield change("up_scale", 0, replacement="-1")
    for key in ("gate", "up", "down"):
        yield change("scaled", key, 0, 0)
        yield change("permuted", key, 0, 0)
    if "jvp" in row:
        yield change("value", 0)
        yield change("scaled", "value", 0)
        yield change("permuted", "value", 0)
        yield change("gradient", "x", 0)
        for key in ("gate", "up", "down"):
            yield change("gradient", key, 0, 0)
        yield change("jvp", 0)
    else:
        yield change("gate_scale", 0, replacement="2")
        yield change("value", 0, 0)
        yield change("value", 0, 1, 0)
        yield change("scaled", "value", 0, 1, 0)
        yield change("permuted", "value", 0, 1, 0)
