"""Construct finite certificates and check their algebra before serialization."""

from fractions import Fraction as Q
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cancellation
import exact as e
from exact import require


def sample(d, t):
    # Each block of z has mean zero and RMS five.
    z = e.vector([-7, -1, 1, 7] * (d // 4))
    return e.affine(z, Q(4, 5) * t, 3 * t)


def invariance(x, alpha, beta, eps):
    require(alpha > 0 and eps > 0, "expected positive scale and epsilon")
    result = dict(x=x, alpha=alpha, beta=beta, epsilon=eps)
    for name, centered in (("rms", False), ("layer", True)):
        shifted = e.affine(x, alpha, beta if centered else 0)
        y, scale = e.normalize(x, centered=centered)
        transformed, scaled = e.normalize(shifted, centered=centered)
        damped, damp_scale = e.normalize(x, centered=centered, epsilon=eps)
        shrink = scale / damp_scale
        energy = e.dot(damped, damped)
        require(transformed == y and scaled == alpha * scale, "scale or shift identity")
        require(e.dot(y, y) == len(x), "unit mean square")
        require(not centered or sum(y) == 0, "nonzero LayerNorm mean")
        require(0 < shrink < 1 and damped == e.affine(y, shrink), "epsilon damping")
        require(energy == len(x) * scale**2 / (scale**2 + eps), "damped energy")
        # The rescaled vector's damped denominator need not itself be rational.
        rescaled = scaled**2 / (scaled**2 + eps)
        require(0 < rescaled < 1, "damped mean square")
        if alpha == 1:
            require(rescaled == shrink**2, "unit scaling")
        else:
            require((rescaled - shrink**2) * (alpha - 1) > 0, "fixed epsilon scale effect")
        result[name] = dict(scale=scale, transformed_scale=scaled, normalized=y,
                            damped_scale=damp_scale, shrink=shrink, damped=damped,
                            damped_energy=energy, rescaled_power=rescaled)
    return result


def folds(x, gamma):
    """Build a witness using a nonzero-mean input and nonsingular gains."""
    x, gamma = e.vector(x), e.vector(gamma)
    require(len(x) == len(gamma) and sum(x), "expected nonzero mean and matching gains")
    d = len(x)
    ones = (Q(1),) * d
    zeros = (Q(0),) * d
    w = tuple(tuple(Q(2 + i) if i == j else Q(1, d) for j in range(d)) for i in range(d))
    p = tuple(tuple(Q(i == j) - Q(1, d) for j in range(d)) for i in range(d))
    g = e.diagonal(gamma)
    require(e.rank(w) == d and all(gamma), "noninjective gain or weight")
    require(e.transpose(p) == p and e.product(p, p) == p, "not an orthogonal projector")
    require(e.apply(p, ones) == zeros and e.apply(p, x) == e.center(x), "centering")
    wd = e.product(w, g)
    wdp = e.product(wd, p)
    wpd = e.product(e.product(w, p), g)
    ranks = [e.rank(matrix) for matrix in (p, wdp, wpd)]
    require(ranks == [d - 1] * 3, "rank loss")
    inverse = tuple(1 / v for v in gamma)
    require(e.apply(wdp, ones) == zeros and e.apply(wpd, inverse) == zeros, "wrong kernel")
    require((e.apply(wpd, ones) == zeros) == (len(set(gamma)) == 1), "order of gains")

    def gain(xs):
        return tuple(a * b for a, b in zip(gamma, xs, strict=True))

    rms, _ = e.normalize(x)
    ln, sigma = e.normalize(x, centered=True)
    residuals = []
    for direct, folded in (
        (e.apply(w, gain(rms)), e.apply(wd, rms)),
        (e.apply(w, gain(ln)), e.apply(wdp, e.affine(x, 1 / sigma))),
        (e.apply(w, e.center(gain(x))), e.apply(wpd, x)),
    ):
        residual = tuple(a - b for a, b in zip(direct, folded, strict=True))
        require(residual == zeros, "folding residual")
        residuals.append(residual)
    gap = e.add(e.apply(wdp, x), e.affine(e.apply(wpd, x), -1))
    require((gap == zeros) == (len(set(gamma)) == 1), "expected order witness")
    return dict(x=x, gamma=gamma, w=w, wd=wd, wdp=wdp, wpd=wpd, ranks=ranks,
                wdp_null=ones, wpd_null=inverse, residuals=residuals, order_gap=gap)


def attention(q, k):
    d = len(q)
    a, qr = e.normalize(q)
    b, kr = e.normalize(k)
    aa, bb, ab = e.dot(a, a), e.dot(b, b), e.dot(a, b)
    slack = aa * bb - ab**2
    logit2 = ab**2 / d
    require(aa == bb == d, "head energy")
    require(slack >= 0 and logit2 <= d, "logit bound")
    # A second certificate of nonnegativity, valid even for nonsquare d.
    squares = sum((a[i] * b[j] - a[j] * b[i])**2
                  for i in range(d) for j in range(i))
    require(slack == squares, "Gram determinant")
    return dict(q=q, k=k, q_rms=qr, k_rms=kr, q_energy=aa, k_energy=bb,
                dot=ab, gram_slack=slack, logit_squared=logit2, cap_squared=d)


def character(index, width):
    """Nonconstant rows of a Walsh matrix of power-of-two order."""
    return tuple(Q((-1) ** (index & j).bit_count()) for j in range(width))


def prenorm():
    """Evaluate four fixed rank-one branches on the normalized stream."""
    gains = (Q(4, 3), Q(25, 12), Q(125, 54), Q(119, 54))
    seed = stream = character(1, 8)
    total = e.variance(seed)
    history = []
    for index, gain in enumerate(gains, 2):
        z, r = e.normalize(stream)
        direction = character(index, 8)
        coefficient = gain * e.dot(seed, z) / 8
        delta = e.affine(direction, coefficient)
        branch, _ = e.normalize(delta)
        require(e.dot(branch, branch) == 8, "post-normalized branch")
        require(sum(delta) == 0 and e.dot(stream, delta) == 0, "orthogonality")
        total += e.variance(delta)
        stream = e.add(stream, delta)
        require(total == e.variance(stream), "pre-normalized update law")
        history.append(dict(input_rms=r, coefficient=coefficient, variance=total))
    return dict(gains=gains, trajectory=history, final_rms=e.root(total), stream=stream)


def residual(depth, amplitude):
    factor = 1 / e.root(depth)
    width = 1 << (depth + 1).bit_length()
    initial = character(1, width)
    pre = scaled = post = branch_only = initial
    history = []
    total = Q(0)
    for level in range(1, depth + 1):
        direction = character(level + 1, width)
        branch, _ = e.normalize(e.affine(direction, level + 1))
        delta = e.affine(branch, amplitude)
        var = e.variance(delta)
        require(sum(delta) == 0 and var == amplitude**2, "update statistics")
        for state in (pre, scaled, post, branch_only):
            require(e.dot(state, delta) == 0, "nonorthogonal residual update")
        total += var
        pre = e.add(pre, delta)
        scaled = e.add(scaled, e.affine(delta, factor))
        branch_only = e.add(branch_only, branch)
        post, divisor = e.normalize(e.add(post, delta))
        vp, vs, vb, vn = map(e.variance, (pre, scaled, branch_only, post))
        require(vp == 1 + total and vs == 1 + total / depth, "variance growth")
        require(vb == 1 + level, "branch normalization alone")
        require(vn == 1 and e.dot(post, post) == width, "post-normalized stream")
        require(e.dot(branch, branch) == width, "sandwich branch energy")
        history.append(dict(pre=vp, scaled=vs, branch_only=vb, post=vn, post_rms=divisor))
    return dict(depth=depth, width=width, amplitude=amplitude, multiplier=factor,
                update_variance=amplitude**2, trajectory=history)


def maxima(matrix):
    return tuple(max(map(abs, column)) for column in e.transpose(matrix))


def smooth(scales):
    scales = e.vector(scales)
    d = len(scales)
    # The first channel attains both half-step errors. Other channels land
    # on the migrated grid, so even the error in original units improves.
    coarse_tie = (-max(scales) / 254,) + tuple(-v for v in scales[1:])
    fine_tie = (Q(1, 2),) + tuple(v * Q(i + 1, 127) for i, v in enumerate(scales[1:]))
    x = (scales, coarse_tie, fine_tie)
    w = tuple((Q(i + 1, d), Q((-1)**i)) for i in range(d))
    s = maxima(x)
    require(s == scales and min(s) == 1, "input ranges")
    xm = e.product(x, e.diagonal(tuple(1 / v for v in s)))
    wm = e.product(e.diagonal(s), w)
    y = e.product(x, w)
    require(y == e.product(xm, wm), "migration residual")
    require(maxima(xm) == (1,) * d, "unequal migrated ranges")
    raw, step = e.quantize(x)
    moved, step_m = e.quantize(xm)
    before, after = e.channel_errors(x, raw), e.channel_errors(xm, moved)
    require(max(before) == step / 2 and max(after) == step_m / 2, "unattained bound")
    ratio = max(before) / max(after)
    require(ratio == step / step_m == max(s) > 1, "worst error ratio")
    restored = e.channel_errors(x, e.product(moved, e.diagonal(s)))
    require(max(before) == ratio * max(restored), "worst error in original units")
    return dict(x=x, w=w, scales=s, migrated_x=xm, migrated_w=wm, output=y,
                before=before, after=after, restored=restored, ratio=ratio)


def outlier(d, index):
    x, _ = e.normalize([(-1)**i for i in range(d)])
    gamma = tuple(Q(100 if j == index else 1) for j in range(d))
    gained = e.apply(e.diagonal(gamma), x)
    w = (x, tuple(Q(i + 1, d) for i in range(d)))
    folded = e.product(w, e.diagonal(gamma))
    y = e.apply(w, gained)
    require(y == e.apply(folded, x), "outlier fold")
    before, step = e.quantize((gained,))
    after, folded_step = e.quantize((x,))
    error = max(e.channel_errors((gained,), before))
    folded_error = max(e.channel_errors((x,), after))
    require(step == 100 * folded_step and error == Q(27, 127), "outlier error")
    require(folded_error == 0 and e.apply(folded, after[0]) == y, "folded grid")
    degraded = e.apply(w, before[0])
    require(degraded != y, "outlier must change projection")
    return dict(x=x, gamma=gamma, w=w, folded=folded, steps=[step, folded_step],
                activation_errors=[error, folded_error], output=y, unfolded_int8=degraded)


def offset(n):
    x = e.vector([-1, 1, -1, 1])
    c = Q(n**2 - 1, 2 * n)
    shifted = e.affine(x, 1, c)
    y, r = e.normalize(shifted)
    ln, _ = e.normalize(shifted, centered=True)
    contrast = max(y) - min(y)
    distance = max(abs(v - 1) for v in y)
    require(y != x and ln == x, "shift sensitivity")
    require(r == Q(n**2 + 1, 2 * n) and contrast == 2 / r, "contrast")
    require(distance == Q(2 * (n + 1), n**2 + 1), "distance to ones")
    return dict(n=n, offset=c, rms=r, normalized=y, contrast=contrast, distance=distance)


def singular(centered):
    x = e.vector([7 if centered else 0] * 4)
    try:
        e.normalize(x, centered=centered)
    except ZeroDivisionError:
        pass
    else:
        raise ValueError("zero denominator accepted")
    y, r = e.normalize(x, centered=centered, epsilon=Q(1, 64))
    require(r == Q(1, 8) and not any(y), "regularized zero numerator")
    return dict(x=x, denominator=0, error="0/0", epsilon=Q(1, 64), regularized=y)


def wire(value):
    """Rationals are reduced strings. Structural counts remain JSON integers."""
    if type(value) is Q:
        return str(value)
    if type(value) in (str, int):
        return value
    if type(value) is dict:
        return {k: wire(v) for k, v in value.items()}
    if type(value) in (tuple, list):
        return [wire(v) for v in value]
    raise TypeError(type(value))


def case(kind, label, fields):
    return wire({"id": f"{kind}-{label}", "kind": kind, **fields})


def records():
    for d in (4, 8, 12, 32):
        for i, t in enumerate((Q(1), Q(2, 7), Q(11, 3))):
            yield case("invariance", f"{d}-{i}", invariance(
                sample(d, t), (Q(5, 3), Q(2, 5), Q(1))[i], Q(-19 + 15 * i, 2), Q(969, 16) * t**2))
    for d in (4, 8):
        for i in range(2):
            gamma = tuple(Q((-1)**j * (j + 1), 3) if i else Q(3, 4) for j in range(d))
            yield case("fold", f"{d}-{i}", folds(sample(d, Q(2, 3)), gamma))
    for d in (2, 3, 4, 7, 9, 16, 31, 64):
        q = e.vector([(-1)**j * Q(7, 3) for j in range(d)])
        for flips in sorted({0, 1, d // 2, d}):
            k = tuple(v * (-5 if j < flips else 5) for j, v in enumerate(q))
            yield case("attention", f"{d}-{flips}", attention(q, k))
    yield case("prenorm", 4, prenorm())
    for depth in (1, 4, 9, 16):
        for amp in (Q(3, 4), Q(5, 12)):
            yield case("residual", f"{depth}-{amp.numerator}", residual(depth, amp))
    for scales in ((1, 2), (1, 3, 10), (1, 4, 16, 100), (1, 5, 25, 125, 250)):
        yield case("smooth", scales[-1], smooth(scales))
    for d in (4, 17, 64):
        for index in (0, d - 1):
            yield case("outlier", f"{d}-{index}", outlier(d, index))
    for n in (3, 10, 100, 1000, 10**6):
        yield case("offset", n, offset(n))
    yield case("singular", "rms", singular(False))
    yield case("singular", "layer", singular(True))
    yield from cancellation.records()
