"""Exact finite traces and the affine pieces of the PPO surrogate."""

from fractions import Fraction as Q


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _exact(*numbers):
    if any(type(x) not in (int, Q) for x in numbers):
        raise ValueError("expected integers or fractions")


def td(rewards, values, gamma):
    """One residual per reward. The last value is the terminal bootstrap."""
    _exact(gamma, *rewards, *values)
    _require(len(values) == len(rewards) + 1 and 0 <= gamma <= 1, "invalid TD inputs")
    return [r + gamma * values[t + 1] - values[t] for t, r in enumerate(rewards)]


def gae(deltas, gamma, lam):
    """Backward scan with a zero trace beyond the last transition."""
    _exact(gamma, lam, *deltas)
    _require(0 <= gamma <= 1 and 0 <= lam <= 1, "invalid trace weights")
    out = [0] * len(deltas)
    tail = 0
    for t in reversed(range(len(deltas))):
        tail = deltas[t] + gamma * lam * tail
        out[t] = tail
    return out


def ppo(ratio, advantage, epsilon):
    """Clipped surrogate to maximise, for one sampled action."""
    _exact(ratio, advantage, epsilon)
    _require(ratio >= 0 and 0 <= epsilon <= 1, "invalid clipping inputs")
    clipped = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped * advantage)


def dual_clip(ratio, advantage, epsilon, c):
    _exact(c)
    _require(c > 1, "dual clipping requires c > 1")
    value = ppo(ratio, advantage, epsilon)
    return max(value, c * advantage) if advantage < 0 else value


NAMES = (
    "Finite trace expansion",
    "One-step residual at zero trace parameter",
    "Bootstrapped return at unit trace parameter",
    "Intermediate critic coefficients",
    "Action-independent baseline in the score gradient",
    "Batch normalisation can reverse a positive advantage",
    "One-sided clipping by advantage sign",
    "Concavity across the clipping boundaries",
    "Non-zero advantage can have zero ratio derivative",
    "Dual floor for negative advantages",
)


def _trajectory(rewards, values, gamma, lam):
    delta = td(rewards, values, gamma)
    return dict(rewards=rewards, values=values, gamma=gamma, lam=lam,
                delta=delta, trace=gae(delta, gamma, lam))


def _critic_columns(n):
    """Each column multiplies one V_j. Terms are [weight, power of γ, power of λ]."""
    columns = [[]]
    for _ in range(n):
        # Prepending a transition multiplies the tail by γλ and adds γV' − V.
        columns = [[[w, g + 1, l + 1] for w, g, l in col] for col in columns]
        columns[0].insert(0, [1, 1, 0])
        columns.insert(0, [[-1, 0, 0]])
    return columns


def _baseline():
    p = [Q(1, 7), Q(1, 3), Q(11, 21)]
    returns = [Q(-7, 2), 2, Q(19, 5)]
    b = Q(4, 3)
    # Each direction transfers probability from the last action to action i.
    scores = [[Q(int(i == j) - int(j == len(p) - 1), pj)
               for j, pj in enumerate(p)] for i in range(len(p) - 1)]

    def gradient(shift):
        return [sum(pi * si * (ri - shift) for pi, si, ri in zip(p, row, returns))
                for row in scores]

    return dict(probabilities=p, returns=returns, baseline=b, scores=scores,
                before=gradient(0), after=gradient(b))


def _pieces(sign):
    # Coefficients of r, 1 and ε per unit |A| on the three ratio intervals.
    raw = [sign, 0, 0]
    lower = [0, sign, -sign]
    upper = [0, sign, sign]
    return [lower if sign < 0 else raw, raw, upper if sign > 0 else raw]


def _pair(a, b, advantage, eps):
    return dict(ratios=[a, b], advantage=advantage, epsilon=eps,
                outputs=[ppo(r, advantage, eps) for r in (a, b)])


def generate():
    trajectories = [
        _trajectory([Q(1, 3), -2, 0, 5, Q(-1, 11), 1],
                    [Q(1, 2), 1, -1, Q(5, 3), 0, 7, Q(-3, 5)], Q(9, 10), Q(4, 5)),
        _trajectory([2, Q(3, 7), -1], [-1, Q(4, 3), 8, 0], 1, Q(2, 3)),
        _trajectory([Q(-4, 9)], [2, -3], 0, 1),
    ]
    eps = Q(1, 5)
    inputs = [1, 5]
    mean = Q(sum(inputs), len(inputs))
    sd = 2
    pieces = [_pieces(s) for s in (-1, 0, 1)]
    caps = [Q(11, 10), 3]
    huge = 10**12
    neg = Q(-5, 2)
    witnesses = [
        dict(trajectories=trajectories),
        dict(traces=[gae(t["delta"], t["gamma"], 0) for t in trajectories]),
        dict(traces=[gae(t["delta"], t["gamma"], 1) for t in trajectories]),
        dict(columns=_critic_columns(len(trajectories[0]["rewards"]))),
        _baseline(),
        dict(raw=inputs, mean=mean, deviation=sd,
             normalised=[Q(x - mean, sd) for x in inputs]),
        dict(pieces=pieces),
        dict(slopes=[[line[0] for line in row] for row in pieces]),
        dict(pairs=[_pair(Q(3, 2), 9, Q(7, 3), eps),
                    _pair(Q(1, 4), Q(1, 2), neg, eps)]),
        dict(ratio=huge, advantage=neg, epsilon=eps, caps=caps,
             ordinary=ppo(huge, neg, eps),
             floored=[dual_clip(huge, neg, eps, c) for c in caps]),
    ]
    return [dict(name=name, kind="counterexample" if i in (5, 8) else "theorem",
                 witness=witnesses[i]) for i, name in enumerate(NAMES)]


def _discount(seq, weight):
    return sum(weight**i * value for i, value in enumerate(seq))


def _verify_traces(expansion, zero, unit, critic):
    trajectories = expansion["trajectories"]
    _require(len(trajectories) == len(zero["traces"]) == len(unit["traces"]) == 3,
             "trajectory coverage")
    for i, tr in enumerate(trajectories):
        r, v, g, lam = tr["rewards"], tr["values"], tr["gamma"], tr["lam"]
        n = len(r)
        _require(n > 0 and len(v) == n + 1, "missing bootstrap")
        delta = [r[t] - v[t] + g * v[t + 1] for t in range(n)]
        _require(tr["delta"] == delta == td(r, v, g), "TD residual")
        # A forward dot product per suffix is independent of the reverse scan.
        for weight in (0, lam, 1):
            expected = [_discount(delta[t:], g * weight) for t in range(n)]
            _require(gae(delta, g, weight) == expected, "finite trace expansion")
            if weight == lam:
                _require(tr["trace"] == expected, "stored trace")
        _require(zero["traces"][i] == delta, "one-step endpoint")
        returns = [_discount(r[t:] + [v[-1]], g) - v[t] for t in range(n)]
        _require(unit["traces"][i] == gae(delta, g, 1) == returns, "telescoping")

    n = len(trajectories[0]["rewards"])
    cols = critic["columns"]
    _require(n >= 2 and len(cols) == n + 1 and cols[0] == [[-1, 0, 0]],
             "initial critic")
    # Only residuals j−1 and j contain V_j. Their coefficients group as
    # γ^j λ^(j−1) (1−λ), vanishing identically at λ=1 for every interior j.
    for j in range(1, n):
        _require(cols[j] == [[1, j, j - 1], [-1, j, j]], "critic cancellation")
    _require(cols[n] == [[1, n, n - 1]], "terminal critic")


def _verify_baseline(w, normalisation):
    p, ret, b = w["probabilities"], w["returns"], w["baseline"]
    n = len(p)
    _require(n >= 2 and len(ret) == n and b != 0 and min(p) > 0 and sum(p) == 1,
             "policy distribution")
    _require(len(w["scores"]) == n - 1, "missing score directions")
    for i, score in enumerate(w["scores"]):
        # These n−1 vectors span every zero-sum policy differential.
        direction = [pi * si for pi, si in zip(p, score)]
        basis = [int(i == j) for j in range(n - 1)] + [-1]
        _require(len(score) == n and direction == basis and b * sum(direction) == 0,
                 "baseline contribution")
    expected = [x - ret[-1] for x in ret[:-1]]
    _require(w["before"] == w["after"] == expected, "expected gradient")

    x, y = normalisation["raw"], normalisation["normalised"]
    m, sd = normalisation["mean"], normalisation["deviation"]
    _require(len(x) == len(y) > 1 and sd > 0 and 0 < x[0] < m and y[0] < 0,
             "normalisation sign change")
    _require(sum(x) == len(x) * m and sum((a - m)**2 for a in x) == len(x) * sd**2,
             "population moments")
    _require(all(a == m + sd * z for a, z in zip(x, y)), "normalised values")


def _verify_geometry(geometry, concavity, plateaux, floor):
    pieces, slopes = geometry["pieces"], concavity["slopes"]
    _require(len(pieces) == len(slopes) == 3, "advantage signs")
    for i, sign in enumerate((-1, 0, 1)):
        row = pieces[i]
        raw = [sign, 0, 0]
        _require(len(row) == 3 and row[1] == raw, "interior line")
        for side, line in ((-1, row[0]), (1, row[2])):
            # Substitute r = 1 + side*(ε + d), d >= 0. The two candidates
            # agree at d=0. Their slopes in d are sign*side and zero.
            m, b, e = line
            _require(m + b == sign and m * side + e == sign * side,
                     "continuity at boundary")
            _require(m * side == min(sign * side, 0), "one-sided clipping")
        derivative = [line[0] for line in row]
        _require(slopes[i] == derivative and derivative[0] >= derivative[1] >= derivative[2],
                 "concavity requires non-increasing slopes")

    pairs = plateaux["pairs"]
    _require(len(pairs) == 2, "both plateaux")
    for side, pair in zip((1, -1), pairs):
        a, eps = pair["advantage"], pair["epsilon"]
        x, y = pair["ratios"]
        edge = 1 + side * eps
        _require(0 <= eps <= 1 and 0 <= x < y and side * a > 0 and
                 min(side * (x - edge), side * (y - edge)) > 0, "strict plateau")
        _require(pair["outputs"] == [a * edge, a * edge] and
                 slopes[1 + side][1 + side] == 0, "flat surrogate")

    r, eps, a, caps = floor["ratio"], floor["epsilon"], floor["advantage"], floor["caps"]
    _require(a < 0 and 0 < eps <= 1 and len(caps) == 2 and
             1 < caps[0] < 1 + eps < caps[1] < r, "dual cap coverage")
    _require(floor["ordinary"] == r * a and floor["floored"] == [a * c for c in caps],
             "negative tail floor")


def _verify_boundaries():
    # Independently evaluate the sign-reduced forms, including exact ties,
    # zero advantages and dual caps on both sides of the upper boundary.
    step = Q(1, 2**30)
    for eps in (0, Q(1, 5), Q(3, 4), 1):
        lo, hi = 1 - eps, 1 + eps
        for c in (Q(11, 10), Q(6, 5), 3):
            ratios = {0, 1, 10**12}
            for knot in (lo, hi, c):
                ratios.update((max(0, knot - step), knot, knot + step))
            for a in (Q(-7, 3), 0, Q(5, 4)):
                for r in sorted(ratios):
                    effective = min(r, hi) if a > 0 else max(r, lo)
                    _require(ppo(r, a, eps) == a * effective, "clipped branch")
                    capped = min(effective, c) if a < 0 else effective
                    _require(dual_clip(r, a, eps, c) == a * capped, "dual branch")


def verify(records):
    _require(len(records) == len(NAMES), "record count")
    for i, record in enumerate(records):
        kind = "counterexample" if i in (5, 8) else "theorem"
        _require(record["name"] == NAMES[i] and record["kind"] == kind, "record identity")
    witnesses = [r["witness"] for r in records]
    _verify_traces(*witnesses[:4])
    _verify_baseline(*witnesses[4:6])
    _verify_geometry(*witnesses[6:])
    _verify_boundaries()
