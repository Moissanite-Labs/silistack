"""Construct rational network witnesses by forward and reverse propagation."""

from fractions import Fraction as Q


def _write(value):
    if isinstance(value, dict):
        return {key: _write(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_write(v) for v in value]
    return str(value)


def _dot(a, b):
    return sum(s * t for s, t in zip(a, b))


def _project(x, matrix):
    return [_dot(x, col) for col in zip(*matrix)]


def _plus(v, w):
    return [a + b for a, b in zip(v, w)]


def _outer(a, b):
    return [[s * t for t in b] for s in a]


def _apply(op, x, gate, up, down):
    g, u = _project(x, gate), _project(x, up)
    if op in ("swiglu", "geglu"):
        # Collect coefficients of the same formal activation argument.
        terms = {}
        for z, b, row in zip(g, u, down):
            prev = terms.get(z, [Q(0)] * len(row))
            terms[z] = _plus(prev, [b * entry for entry in row])
        return [[z, terms[z]] for z in sorted(terms)]

    product = [(max(0, z) if op == "reglu" else z) * b for z, b in zip(g, u)]
    return _project(product, down)


def _derivatives(op, params, direction, adjoint):
    x, gate, up, down = (params[k] for k in ("x", "gate", "up", "down"))
    g, u = _project(x, gate), _project(x, up)
    active = [op == "bilinear" or z > 0 for z in g]
    a = [z if keep else Q(0) for z, keep in zip(g, active)]
    product = [s * t for s, t in zip(a, u)]

    # Pull the output covector back through the down projection and product.
    p_bar = [_dot(row, adjoint) for row in down]
    g_bar = [p * b if keep else Q(0) for p, b, keep in zip(p_bar, u, active)]
    u_bar = [p * b for p, b in zip(p_bar, a)]
    gradient = {
        "x": [_dot(g_bar, v) + _dot(u_bar, w) for v, w in zip(gate, up)],
        "gate": _outer(x, g_bar),
        "up": _outer(x, u_bar),
        "down": _outer(product, adjoint),
    }

    dg = _plus(_project(direction["x"], gate), _project(x, direction["gate"]))
    du = _plus(_project(direction["x"], up), _project(x, direction["up"]))
    dp = [dz * v + z * dv if keep else Q(0)
          for z, dz, v, dv, keep in zip(g, dg, u, du, active)]
    jvp = _plus(_project(dp, down), _project(product, direction["down"]))
    return _write(dict(direction=direction, adjoint=adjoint, gradient=gradient, jvp=jvp))


def _case(seed, d, targets, perm):
    h = len(perm)

    def vector(n):
        nonlocal seed
        values = []
        for _ in range(n):
            seed = 48271 * seed % 2147483647
            values.append(Q(seed % 17 - 8, 2 + seed // 17 % 7))
        return values

    def block():
        return dict(x=vector(d), gate=[vector(h) for _ in range(d)],
                    up=[vector(h) for _ in range(d)], down=[vector(d) for _ in range(h)])

    params, direction, adjoint = block(), block(), vector(d)
    x, gate, up, down = (params[k] for k in ("x", "gate", "up", "down"))
    # Prescribe signs, including repeated arguments for the formal gates.
    tail = _project(x[1:], gate[1:])
    gate[0] = [(Q(target) - s) / x[0] for target, s in zip(targets, tail)]
    lu = [Q(2 * j + 5, j + 3) for j in range(h)]
    permuted = dict(x=x, gate=[[v[j] for j in perm] for v in gate],
                    up=[[w[j] for j in perm] for w in up], down=[down[j] for j in perm])

    for op in ("bilinear", "reglu", "swiglu", "geglu"):
        homogeneous = op in ("bilinear", "reglu")
        lg = [Q(j + 2, 2 * j + 5) if homogeneous else Q(1) for j in range(h)]
        scaled = dict(
            x=x,
            gate=[[a * b for a, b in zip(v, lg)] for v in gate],
            up=[[a * b for a, b in zip(v, lu)] for v in up],
            down=[[entry / (a * b) for entry in v] for v, a, b in zip(down, lg, lu)],
        )
        row = dict(operator=op, parameters=_write(params), permutation=perm,
                   gate_scale=_write(lg), up_scale=_write(lu),
                   value=_write(_apply(op, **params)))
        for key, transformed in (("scaled", scaled), ("permuted", permuted)):
            row[key] = _write({k: transformed[k] for k in ("gate", "up", "down")})
            row[key]["value"] = _write(_apply(op, **transformed))
        if homogeneous:
            row.update(_derivatives(op, params, direction, adjoint))
        yield row


def rows():
    """Yield independent JSON-compatible matrices and analytic lower bounds."""
    yield from _case(5, 2, ["-1/2", "3/4", "3/4"], [1, 2, 0])
    yield from _case(2, 3, ["2", "-2/3", "1/5", "-1"], [2, 0, 3, 1])
    yield from _case(3, 2, ["-3", "-1", "-1", "2/7", "5/3"], [1, 4, 0, 2, 3])
    yield from _case(4, 4, ["1/2", "-7/3", "1"], [2, 0, 1])

    for op, bound in (("swiglu_gap", Q(1, 20)), ("geglu_gap", Q(1, 27))):
        for z in (Q(-1), Q(1)):
            for scale in (Q(2), Q(1, 2)):
                delta = scale * z - z
                yield dict(operator=op, z=str(z), alpha=str(scale),
                           argument=str(scale * z), slope_floor=str(bound),
                           gap_sign="+" if z * delta > 0 else "-",
                           gap_floor=str(abs(z * delta) * bound))
