"""Exact normalisation on vectors and on contiguous channel groups."""

from fractions import Fraction as F
from math import isqrt


# Each spatial pair is one channel. Independent offsets of ±12, ±3 and ±4
# give standard deviations 13, 5 and 4 over eight, four and two entries.
_SAMPLE = (19, 11, 13, 5, -5, -13, -11, -19)
_SWAP = (0, 5, 6, 3, 4, 1, 2, 7)
_SCALES = (F(3, 7), F(5, 2))
_SHIFTS = (F(-1, 2), 17)
_A, _B = F(7, 3), F(9, 2)


def _require(condition, claim):
    if not condition:
        raise ValueError(claim)


def _normalise(xs, centre=True):
    mean = F(sum(xs), len(xs)) if centre else 0
    residual = [x - mean for x in xs]
    energy = F(sum(t * t for t in residual), len(xs))
    root = F(isqrt(energy.numerator), isqrt(energy.denominator))
    _require(root > 0 and root * root == energy, "positive rational square required")
    return [t / root for t in residual]


def _groups(xs, count):
    width = len(xs) // count
    return [z for i in range(0, len(xs), width) for z in _normalise(xs[i:i + width])]


def _batch_pair():
    before = [list(reversed(_SAMPLE)), list(_SAMPLE), [_SAMPLE[i] for i in _SWAP]]
    after = [[1, -1, 1, -1, 3, 9, 9, 3], list(_SAMPLE), [7, 8, 8, 7, 4, 4, 2, 2]]
    return before, after


def _multiply(q, x):
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in q]


def _rotation(u, v):
    # u and v are orthogonal with squared length four. Rotate in their plane
    # and fix the orthogonal complement. The cosine and sine are 3/5 and 4/5.
    return [[int(i == j) - F(1, 10) * (u[i] * u[j] + v[i] * v[j])
             + F(1, 5) * (v[i] * u[j] - u[i] * v[j])
             for j in range(4)] for i in range(4)]


def _fixtures():
    u = [1] * 4
    v = [F(k, 5) for k in (7, 1, -7, -1)]
    w = [F(k, 5) for k in (-1, 7, 1, -7)]
    x = [3 + 4 * t for t in v]
    reflection = [[int(i == j) - F(1, 2) for j in range(4)] for i in range(4)]
    return x, _rotation(v, w), reflection, _rotation(u, v)


def _commutation(x, q, centre):
    return {"matrix": [row[:] for row in q],
            "map_first": _normalise(_multiply(q, x), centre),
            "normalise_first": _multiply(q, _normalise(x, centre))}


def generate():
    x, preserve, reverse, rotate = _fixtures()
    scaled = [_A * t for t in x]
    shifted = [t + _B for t in x]
    ln = _normalise(x)
    sample = list(_SAMPLE)
    two_groups = _groups(sample, 2)
    affine = [_SCALES[i // 4] * t + _SHIFTS[i // 4] for i, t in enumerate(sample)]
    before, after = _batch_pair()
    return {
        "theorems": {
            "layernorm_affine_invariance": {
                "input": x, "scale": _A, "shift": _B, "output": ln,
                "scaled": _normalise(scaled), "shifted": _normalise(shifted),
                "combined": _normalise([t + _B for t in scaled])},
            "layernorm_projection": {
                "sum": sum(ln), "squared_norm": sum(t * t for t in ln),
                "twice": _normalise(ln)},
            "layernorm_orthogonal_criterion": {
                "preserve": _commutation(x, preserve, True),
                "reverse": _commutation(x, reverse, True)},
            "rmsnorm_scale_invariance": {
                "output": _normalise(x, False), "scaled": _normalise(scaled, False)},
            "rmsnorm_orthogonal_commutation": {
                "rotation": _commutation(x, rotate, False),
                "reflection": _commutation(x, reverse, False)},
            "groupnorm_layernorm": {
                "sample": sample, "one_group": _groups(sample, 1),
                "layernorm": _normalise(sample)},
            "groupnorm_instancenorm": {
                "four_groups": _groups(sample, 4),
                "instancenorm": [z for i in range(0, 8, 2)
                                 for z in _normalise(sample[i:i + 2])]},
            "groupnorm_affine_invariance": {
                "scales": list(_SCALES), "shifts": list(_SHIFTS),
                "two_groups": two_groups, "transformed": _groups(affine, 2)},
            "groupnorm_batch_independence": {
                "before": before, "after": after,
                "original": [_groups(row, 2) for row in before],
                "perturbed": [_groups(row, 2) for row in after]},
        },
        "counterexamples": {
            "layernorm_rotation": _commutation(x, rotate, True),
            "rmsnorm_shift": {"shifted": _normalise(shifted, False)},
            "groupnorm_group_mixing": {
                "permutation": list(_SWAP),
                "map_first": _groups([sample[i] for i in _SWAP], 2),
                "normalise_first": [two_groups[i] for i in _SWAP]},
        },
    }


def _fields(record, *names):
    _require(type(record) is dict and set(record) == set(names), "geometry fields")


def _check_output(xs, zs, centre=True):
    """Check signs and squared components independently, without square roots."""
    n = len(xs)
    s = sum(xs) if centre else 0
    d = n * sum(x * x for x in xs) - s * s
    _require(d > 0 and type(zs) is list and len(zs) == n, "normalisation domain")
    for x, z in zip(xs, zs):
        residual = n * x - s
        _require(type(z) in (F, int) and z * residual >= 0
                 and z * z * d == residual * residual, "component")
    _require(sum(z * z for z in zs) == n, "squared length")
    if centre:
        _require(sum(zs) == 0, "centred output")


def _det(q):
    if len(q) == 1:
        return q[0][0]
    return sum((-1)**i * a * _det([row[:i] + row[i + 1:] for row in q[1:]])
               for i, a in enumerate(q[0]))


def _check_map(record, q, x, z, centre, determinant):
    _fields(record, "matrix", "map_first", "normalise_first")
    _require(record["matrix"] == q and _det(q) == determinant, "orthogonal witness")
    for i, row in enumerate(q):
        _require(_multiply(q, row) == [int(i == j) for j in range(4)], "orthogonality")
    lhs, rhs = record["map_first"], record["normalise_first"]
    _check_output(_multiply(q, x), lhs, centre)
    _require(rhs == _multiply(q, z), "mapped output")
    # Preserving the constant line is necessary for LN as a map identity:
    # its image spans the centred hyperplane. For these particular probes the
    # obstructing rotation also moves z out of that hyperplane.
    preserves_line = _multiply(q, [1] * 4) in ([1] * 4, [-1] * 4)
    # d(PQ - QP) has entries row_sum(i) - column_sum(j).
    commutes = all(sum(row) == sum(col) for row in q for col in zip(*q))
    _require(commutes == preserves_line, "centring projector")
    _require((lhs == rhs) == (not centre or preserves_line), "commutation")


def _verify_groups(t, c):
    whole = t["groupnorm_layernorm"]
    channels = t["groupnorm_instancenorm"]
    groups = t["groupnorm_affine_invariance"]
    _fields(whole, "sample", "one_group", "layernorm")
    _fields(channels, "four_groups", "instancenorm")
    _fields(groups, "scales", "shifts", "two_groups", "transformed")
    sample = whole["sample"]
    _require(sample == list(_SAMPLE), "channel layout")
    _check_output(sample, whole["one_group"])
    _require(whole["one_group"] == whole["layernorm"], "single group")
    _require(len(channels["four_groups"]) == 8
             and channels["four_groups"] == channels["instancenorm"], "one group per channel")
    for i in range(0, 8, 2):
        _check_output(sample[i:i + 2], channels["four_groups"][i:i + 2])
    z = groups["two_groups"]
    _require(z != whole["one_group"] and z != channels["four_groups"], "distinct partitions")
    _require(groups["scales"] == list(_SCALES) and groups["shifts"] == list(_SHIFTS),
             "group parameters")
    _require(len(z) == 8 and z == groups["transformed"], "group affine invariance")
    for g, (a, b) in enumerate(zip(_SCALES, _SHIFTS)):
        part = slice(4 * g, 4 * g + 4)
        _require(a > 0, "positive group scale")
        _check_output(sample[part], z[part])
        _check_output([a * x + b for x in sample[part]], z[part])

    batch = t["groupnorm_batch_independence"]
    _fields(batch, "before", "after", "original", "perturbed")
    _require((batch["before"], batch["after"]) == _batch_pair(), "batch perturbation")
    for inputs, outputs in (("before", "original"), ("after", "perturbed")):
        rows = batch[outputs]
        _require(len(rows) == 3, "batch size")
        for xs, zs in zip(batch[inputs], rows):
            _check_output(xs[:4], zs[:4])
            _check_output(xs[4:], zs[4:])
    for i in range(3):
        _require((batch["original"][i] == batch["perturbed"][i]) == (i == 1),
                 "only the unchanged sample retains its output")

    mix = c["groupnorm_group_mixing"]
    _fields(mix, "permutation", "map_first", "normalise_first")
    p = mix["permutation"]
    _require(p == list(_SWAP) and sorted(p) == list(range(8)), "coordinate permutation")
    mapped = [sample[i] for i in p]
    lhs, rhs = mix["map_first"], mix["normalise_first"]
    _check_output(mapped[:4], lhs[:4])
    _check_output(mapped[4:], lhs[4:])
    _require(rhs == [z[i] for i in p] and lhs != rhs, "mixing across group boundaries")


def _verify(data):
    _fields(data, "theorems", "counterexamples")
    t, c = data["theorems"], data["counterexamples"]
    _fields(t, "layernorm_affine_invariance", "layernorm_projection",
            "layernorm_orthogonal_criterion", "rmsnorm_scale_invariance",
            "rmsnorm_orthogonal_commutation", "groupnorm_layernorm",
            "groupnorm_instancenorm", "groupnorm_affine_invariance",
            "groupnorm_batch_independence")
    _fields(c, "layernorm_rotation", "rmsnorm_shift", "groupnorm_group_mixing")
    x, preserve, reverse, rotate = _fixtures()
    ln = t["layernorm_affine_invariance"]
    _fields(ln, "input", "scale", "shift", "output", "scaled", "shifted", "combined")
    z = ln["output"]
    _require(ln["input"] == x and ln["scale"] == _A > 0 and ln["shift"] == _B != 0,
             "affine parameters")
    _check_output(x, z)
    for key, a, b in (("scaled", _A, 0), ("shifted", 1, _B), ("combined", _A, _B)):
        _check_output([a * v + b for v in x], ln[key])
        _require(ln[key] == z, "affine invariance")
    _require(t["layernorm_projection"] == {"sum": 0, "squared_norm": len(x), "twice": z},
             "projection")
    _check_output(z, z)
    criterion = t["layernorm_orthogonal_criterion"]
    _fields(criterion, "preserve", "reverse")
    _check_map(criterion["preserve"], preserve, x, z, True, 1)
    _check_map(criterion["reverse"], reverse, x, z, True, -1)
    obstruction = c["layernorm_rotation"]
    _check_map(obstruction, rotate, x, z, True, 1)
    _require(sum(obstruction["normalise_first"]) != 0, "rotation obstruction")

    rms = t["rmsnorm_scale_invariance"]
    _fields(rms, "output", "scaled")
    r = rms["output"]
    _check_output(x, r, False)
    _check_output([_A * v for v in x], rms["scaled"], False)
    _require(rms["scaled"] == r, "RMS scale invariance")
    maps = t["rmsnorm_orthogonal_commutation"]
    _fields(maps, "rotation", "reflection")
    _check_map(maps["rotation"], rotate, x, r, False, 1)
    _check_map(maps["reflection"], reverse, x, r, False, -1)
    _fields(c["rmsnorm_shift"], "shifted")
    shifted = c["rmsnorm_shift"]["shifted"]
    _check_output([v + _B for v in x], shifted, False)
    _require(shifted != r, "RMS shift sensitivity")
    _verify_groups(t, c)


def verify(data):
    try:
        _verify(data)
    except (TypeError, IndexError, KeyError) as error:
        raise ValueError("malformed geometry certificate") from error
