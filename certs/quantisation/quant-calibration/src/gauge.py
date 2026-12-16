"""Diagonal calibration with a shared symmetric integer grid.

Columns of X are equally likely activation directions. An independent radial
factor R = 2**k has mass 7/8**(k+1) for k >= 0. Homogeneity lifts each squared
error to this distribution with multiplier E[R**2] = 7/4.
"""

from fractions import Fraction as Q
from itertools import product
import re


def _vector(v, convert, size=None):
    if type(v) is not list or not v or (size is not None and len(v) != size):
        raise ValueError("invalid vector length")
    return [convert(a) for a in v]


def _matrix(m, convert, rows=None, cols=None):
    result = _vector(m, lambda row: _vector(row, convert, cols), rows)
    if any(len(row) != len(result[0]) for row in result):
        raise ValueError("ragged matrix")
    return result


def _input(a):
    if type(a) not in (Q, int):
        raise ValueError("expected an integer or Fraction")
    return Q(a)


def _strings(m):
    return [list(map(str, row)) for row in m]


def _grid(w, x, scales, step, limit):
    codes, clip, rounding, losses = [], [], [], []
    for row in w:
        clipped = [min(limit * step, max(-limit * step, a*s)) for a, s in zip(row, scales)]
        q = [round(b / step) for b in clipped]
        dc = [b/s - a for b, s, a in zip(clipped, scales, row)]
        dr = [(z*step - b)/s for z, s, b in zip(q, scales, clipped)]
        losses.append([sum((u+v)*a for u, v, a in zip(dc, dr, col))**2 for col in zip(*x)])
        codes.append(q)
        clip.append(dc)
        rounding.append(dr)
    total = sum(map(sum, losses))
    return {"code": codes, "clip": _strings(clip), "rounding": _strings(rounding),
            "loss": _strings(losses), "sse": str(total),
            "expectation": str(total * Q(7, 4*len(x[0])))}, losses


def _bound(w, x, limit):
    # In two outputs a ternary column lies on an axis or on a diagonal.
    if len(w) != 2 or len(x) != 2 or limit != 1:
        return None
    a, b = w[0][0], w[1][0]
    distance = min(a*a, b*b, (a-b)**2/2, (a+b)**2/2)
    cross = sum(u*v for u, v in zip(*x))
    first, second = (sum(v*v for v in row) for row in x)
    schur = first - (cross*cross/second if second else 0)
    cosine2 = str(cross**2 / (first*second)) if first and second else None
    return {"cross": str(cross), "cosine2": cosine2, "schur": str(schur),
            "distance2": str(distance), "sse_floor": str(schur * distance)}


def certify(w, x, step=1, limit=1, scale=None):
    """Build a record for W[m,n] and X[n,t] as lists of integer or Fraction rows.

    The default divides each positive activation row L1 norm by the smallest
    positive norm. Inactive channels use scale one. The grid has codes from
    -limit through limit and a common spacing step in scaled coordinates.
    """
    w = _matrix(w, _input)
    n = len(w[0])
    x = _matrix(x, _input, n)
    step = _input(step)
    if step <= 0 or type(limit) is not int or limit <= 0:
        raise ValueError("expected a positive step and integer limit")
    magnitude = [sum(map(abs, row)) for row in x]
    divisor = min(filter(bool, magnitude), default=Q(1))
    suggested = [a/divisor if a else Q(1) for a in magnitude]
    s = suggested if scale is None else _vector(scale, _input, n)
    if min(s) <= 0:
        raise ValueError("scales must be strictly positive")
    target = [[sum(a*b for a, b in zip(row, col)) for col in zip(*x)] for row in w]
    uniform, base = _grid(w, x, [Q(1)] * n, step, limit)
    scaled, trial = _grid(w, x, s, step, limit)
    pairs = [(a, b) for u, v in zip(base, trial) for a, b in zip(u, v)]
    if base == trial:
        result = "equal"
    elif all(b <= a for a, b in pairs):
        result = "scaled"
    elif all(a <= b for a, b in pairs):
        result = "uniform"
    else:
        result = "tradeoff"
    return {"kind": "gauge", "w": _strings(w), "x": _strings(x),
            "step": str(step), "limit": limit, "scale": list(map(str, s)),
            "policy": "l1" if s == suggested else "fixed", "target": _strings(target),
            "uniform": uniform, "scaled": scaled, "pareto": result, "bound": _bound(w, x, limit)}


def _schema(d, keys):
    if type(d) is not dict or d.keys() != set(keys.split()):
        raise ValueError("bad gauge fields")


def _q(s):
    if type(s) is not str or len(s) > 1024 or not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", s):
        raise ValueError("invalid rational string")
    q = Q(s)
    if str(q) != s:
        raise ValueError("noncanonical fraction")
    return q


def _integer(a):
    if type(a) is not int:
        raise ValueError("invalid grid code")
    return a


def _check_grid(grid, w, x, target, scale, step, limit):
    _schema(grid, "code clip rounding loss sse expectation")
    m, n, t = len(w), len(x), len(x[0])
    codes = _matrix(grid["code"], _integer, m, n)
    clip = _matrix(grid["clip"], _q, m, n)
    rounding = _matrix(grid["rounding"], _q, m, n)
    loss = _matrix(grid["loss"], _q, m, t)
    total = Q(0)
    for i in range(m):
        for j in range(n):
            spacing = step / scale[j]
            z = codes[i][j]
            dc, dr = clip[i][j], rounding[i][j]
            b = w[i][j] + dc
            edge = spacing * limit
            # A nonzero correction must land on the boundary facing the input.
            if abs(b) > edge or (dc > 0 and b != -edge) or (dc < 0 and b != edge):
                raise ValueError("clipping witness")
            if abs(z) > limit or b + dr != spacing*z:
                raise ValueError("off-grid result")
            if 2*abs(dr) > spacing or (2*abs(dr) == spacing and z % 2):
                raise ValueError("nearest-even witness")
        for k in range(t):
            pred = sum(step * codes[i][j] * x[j][k] / scale[j] for j in range(n))
            if loss[i][k] != (pred - target[i][k])**2:
                raise ValueError("output error")
            total += loss[i][k]
    if _q(grid["sse"]) != total or 4*t*_q(grid["expectation"]) != 7*total:
        raise ValueError("loss summary")
    return loss


def _check_bound(bound, w, x, scale, limit, totals):
    if (len(w), len(x), limit) != (2, 2, 1):
        if bound is not None:
            raise ValueError("inapplicable lower bound")
        return
    _schema(bound, "cross cosine2 schur distance2 sse_floor")
    # Both sides scale by the same factor 1/(s[0]*s[1])**2.
    for s, t in ((Q(1), Q(1)), scale):
        u, v = [a/s for a in x[0]], [b/t for b in x[1]]
        denom = sum(a*a for a in u) * sum(b*b for b in v)
        if denom:
            if _q(bound["cosine2"]) * denom != sum(a*b for a, b in zip(u, v))**2:
                raise ValueError("channel angle")
        elif bound["cosine2"] is not None:
            raise ValueError("undefined channel angle")
    # Allow the second error column to vary freely. Its best possible
    # cancellation leaves the projection of x[0] orthogonal to x[1].
    cross = _q(bound["cross"])
    if cross != sum(a*b for a, b in zip(*x)):
        raise ValueError("channel coupling")
    norm = sum(b*b for b in x[1])
    coeff = cross/norm if norm else Q(0)
    schur = sum((a-coeff*b)**2 for a, b in zip(*x))
    if schur != _q(bound["schur"]):
        raise ValueError("residual activation energy")
    # Relax the shared dequantization amplitude to a free real scalar.
    # Enumerating the nine code directions gives an exact projection bound.
    a, b = w[0][0], w[1][0]
    distances = []
    for u, v in product((-1, 0, 1), repeat=2):
        alpha = (u*a + v*b)/(u*u + v*v) if u or v else Q(0)
        distances.append((a-u*alpha)**2 + (b-v*alpha)**2)
    floor = _q(bound["sse_floor"])
    if (_q(bound["distance2"]) != min(distances) or floor != schur*min(distances)
            or any(total < floor for total in totals)):
        raise ValueError("invalid lower bound")


def verify(record):
    """Check both predictions, the grid witnesses and all componentwise comparisons."""
    _schema(record, "kind w x step limit scale policy target uniform scaled pareto bound")
    if record["kind"] != "gauge":
        raise ValueError("wrong kind")
    w = _matrix(record["w"], _q)
    m, n = len(w), len(w[0])
    x = _matrix(record["x"], _q, n)
    t = len(x[0])
    s = _vector(record["scale"], _q, n)
    step, limit = _q(record["step"]), _integer(record["limit"])
    if min(s) <= 0 or step <= 0 or limit <= 0:
        raise ValueError("invalid grid")
    norms = [sum(abs(a) for a in row) for row in x]
    smallest = min((a for a in norms if a > 0), default=Q(1))
    salient = all(v*smallest == (a or smallest) for a, v in zip(norms, s))
    if record["policy"] != ("l1" if salient else "fixed"):
        raise ValueError("salience rule")
    target = _matrix(record["target"], _q, m, t)
    for i in range(m):
        for k in range(t):
            direct = sum(w[i][j]*x[j][k] for j in range(n))
            gauged = sum((w[i][j]*s[j])*(x[j][k]/s[j]) for j in range(n))
            if direct != gauged or target[i][k] != gauged:
                raise ValueError("gauge identity")
    base = _check_grid(record["uniform"], w, x, target, [Q(1)]*n, step, limit)
    trial = _check_grid(record["scaled"], w, x, target, s, step, limit)
    changes = [trial[i][k] - base[i][k] for i in range(m) for k in range(t)]
    outcomes = {(True, True): "tradeoff", (True, False): "scaled",
                (False, True): "uniform", (False, False): "equal"}
    if record["pareto"] != outcomes[min(changes) < 0, max(changes) > 0]:
        raise ValueError("incorrect Pareto relation")
    _check_bound(record["bound"], w, x, s, limit, [sum(map(sum, g)) for g in (base, trial)])


def records():
    x = [[13, -1, 1, -1, 1, -1, 1, -1], [1]*8]
    yield certify([[Q(2, 5), Q(7, 8)], [Q(-2, 5), Q(-9, 8)]], x)
    yield certify([[1, Q(13, 5)], [2, Q(-13, 5)]], [[16, 16], [16, 8]], step=2)
    yield certify([[1, -1]], x)
    yield certify([[Q(1, 7), Q(-2, 7)]], x)
    yield certify([[Q(2, 5), Q(-2, 5)]], x)
    yield certify([[Q(-3, 4), Q(7, 4)]], [[-2, 5], [1, -2]],
                  step=Q(1, 2), limit=2, scale=[2, Q(2, 3)])
