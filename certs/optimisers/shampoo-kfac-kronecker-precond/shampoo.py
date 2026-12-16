"""Exact two-sided fourth roots, conditioning and failure witnesses."""

from exact import (Q, add, det, diag, dot, eye, inv, kron, mm, mv, outer, power,
                   require, scale, spd, sub, tr, vec)

KINDS = {
    "shampoo_statistics": "theorem",
    "shampoo_fourth_roots": "theorem",
    "kronecker_contraction": "theorem",
    "undamped_rank_one": "counterexample",
    "coupled_instability": "counterexample",
}


def _rotation(a, b, c):
    return scale(Q(1, c), [[a, -b], [b, a]])


def _projection(v):
    return scale(Q(1, dot(v, v)), outer(v, v))


def _rank_one():
    g = outer([3, 4], [5, 12])
    u, v = [-4, 3], [-12, 5]
    return {
        "gradient": g, "left": mm(g, tr(g)), "right": mm(tr(g), g),
        "left_null": u, "right_null": v, "next_gradient": outer(u, v),
        "kernel_inverse_roots": [
            [k, Q(1, k**4), scale(k, _projection(u)), scale(k, _projection(v))]
            for k in (1, 2, 16, 256, 4096)
        ],
    }


def _coupled(y, z, values):
    states = [[y, z, values]]
    for _ in range(3):
        t = scale(Q(1, 2), sub(scale(3, eye(2)), mm(z, y)))
        y, z = mm(y, t), mm(t, z)
        values = [Q(x * (3 - x)**2, 4) for x in values]
        states.append([y, z, values])
    return states


def generate():
    u, v = _rotation(3, 4, 5), _rotation(5, 12, 13)
    # The final orthogonal sample and the damping each contribute one.
    samples = [diag([16383, 1]), diag([146, 2]), diag([107, 3]), _rotation(7, 24, 25)]
    gradients = [mm(u, d, tr(v)) for d in samples]
    left = right = eye(2)
    history = []
    for g in gradients:
        left = add(left, mm(g, tr(g)))
        right = add(right, mm(tr(g), g))
        history.append([left, right])

    roots = [128, 2]
    m, n = (mm(w, diag(roots), tr(w)) for w in (u, v))
    a, b = inv(m), inv(n)
    h = mm(m, u, tr(v), n)
    y, z = [[2, 1], [1, 1]], [[7, -7], [-7, 8]]
    return {
        "shampoo_statistics": {"epsilon": 1, "gradients": gradients, "prefixes": history},
        "shampoo_fourth_roots": {
            "bases": [u, v], "spectrum": roots, "roots": [m, n],
            "inverse_roots": [a, b], "update": mm(a, gradients[-1], b),
        },
        "kronecker_contraction": {
            "hessian": kron(n, m), "action": h, "preconditioned": mm(a, h, b),
            "condition_before": Q(roots[0]**2, roots[1]**2), "condition_after": 1,
        },
        "undamped_rank_one": _rank_one(),
        "coupled_instability": {
            "eigenbasis": [[1, 0], [-1, 1]],
            "unscaled": _coupled(y, z, [7, 1]),
            "scaled": _coupled(scale(Q(1, 4), y), z, [Q(7, 4), Q(1, 4)]),
        },
    }


def _verify_statistics(s):
    require(set(s) == {"epsilon", "gradients", "prefixes"}, "statistics fields")
    eps, gs, history = s["epsilon"], s["gradients"], s["prefixes"]
    require(eps == 1 and len(gs) == len(history) == 4, "damping or history length")
    require(all(len(g) == 2 and all(len(row) == 2 for row in g) for g in gs), "gradient shape")
    for t, (left, right) in enumerate(history, start=1):
        # Recompute each prefix entry from raw row or column inner products.
        for stat, samples in ((left, gs[:t]), (right, [tr(g) for g in gs[:t]])):
            require(spd(stat) and len(stat) == 2, "invalid damped statistic")
            for i in range(2):
                for j in range(2):
                    total = sum(dot(g[i], g[j]) for g in samples)
                    require(stat[i][j] == total + eps * (i == j), "incorrect Gram sum")


def _verify_roots(s, r):
    require(set(r) == {"bases", "spectrum", "roots", "inverse_roots", "update"}, "root fields")
    require(all(len(r[k]) == 2 for k in ("bases", "roots", "inverse_roots")), "root count")
    require(r["spectrum"] == [128, 2], "fourth-root eigenvalues")
    require(r["bases"][0] != r["bases"][1], "distinct left and right bases")
    for stat, w, root, a in zip(s["prefixes"][-1], r["bases"], r["roots"], r["inverse_roots"]):
        require(mm(tr(w), w) == eye(2) and det(w) == 1, "rotation")
        require(mm(root, w) == mm(w, diag(r["spectrum"])), "eigenvectors")
        require(spd(root) and power(root, 4) == stat, "principal fourth root")
        require(spd(a) and mm(root, a) == mm(a, root) == eye(2), "inverse fourth root")
    m, n = r["roots"]
    require(mm(m, r["update"], n) == s["gradients"][-1], "two-sided update")


def _verify_contraction(r, c):
    require(set(c) == {"hessian", "action", "preconditioned", "condition_before",
                       "condition_after"}, "conditioning fields")
    m, n = r["roots"]
    a, b = r["inverse_roots"]
    u, v = r["bases"]
    k, h, result = c["hessian"], c["action"], c["preconditioned"]
    # The Hessian of tr(X^T M X N)/2 acts on X = U V^T.
    x = mm(u, tr(v))
    require(spd(k) and k == kron(n, m) and mv(k, vec(x)) == vec(h), "quadratic action")
    basis = kron(v, u)
    spectrum = [p*q for p in r["spectrum"] for q in r["spectrum"]]
    require(mm(tr(basis), k, basis) == diag(spectrum), "Hessian spectrum")
    require(mm(kron(b, a), k) == eye(4), "preconditioned Hessian")
    # H need not be symmetric. Its singular values are the two extreme
    # eigenvalues of the Hessian, as witnessed by the orthogonal bases.
    hi, lo = max(spectrum), min(spectrum)
    require(mm(tr(u), h, v) == diag([hi, lo]), "matrix singular values")
    require(mm(a, h, b) == result == x and mm(tr(result), result) == eye(2), "isometry")
    require(c["condition_before"] == Q(hi, lo) == 4096 and c["condition_after"] == 1,
            "condition numbers")


def _verify_rank_one(r):
    require(set(r) == {"gradient", "left", "right", "left_null", "right_null",
                       "next_gradient", "kernel_inverse_roots"}, "rank-one fields")
    g, extra = r["gradient"], r["next_gradient"]
    require(det(g) == det(extra) == 0 and any(vec(g)) and any(vec(extra)), "rank one")
    samples = r["kernel_inverse_roots"]
    require([row[0] for row in samples] == [1, 2, 16, 256, 4096], "gain sequence")
    for side, stat, v, rows, more in (
        (2, r["left"], r["left_null"], g, extra),
        (3, r["right"], r["right_null"], tr(g), tr(extra)),
    ):
        require(stat == mm(rows, tr(rows)) and det(stat) == 0, "singular statistic")
        require(any(v) and mv(stat, v) == [0, 0], "missing null direction")
        require(spd(add(stat, mm(more, tr(more)))), "complementary history")
        p = _projection(v)
        require(mm(p, p) == p and mm(stat, p) == scale(0, p), "kernel projection")
        # For every k > 0, (k P)^4 (stat + k^-4 I) = P since P^2=P and stat P=0.
        # This only claims the inverse root on the kernel of the undamped statistic.
        for row in samples:
            k, eps, root = row[0], row[1], row[side]
            require(eps * k**4 == 1 and root == scale(k, p), "nullspace gain")
            require(mm(power(root, 4), add(stat, scale(eps, eye(2)))) == p, "restricted root")

    # Apply the restricted inverse roots to a probe in both null directions.
    # The statistics here still contain just the first gradient.
    for k, _, left, right in samples:
        require(mm(left, extra, right) == scale(k*k, extra), "two-sided gain")


def _verify_coupled(c):
    require(set(c) == {"eigenbasis", "unscaled", "scaled"}, "iteration fields")
    w, bad, good = c["eigenbasis"], c["unscaled"], c["scaled"]
    require(det(w) == 1 and len(bad) == len(good) == 4, "unit determinant and iteration lengths")
    y, z, values = bad[0]
    require(spd(y) and spd(z) and mm(y, z) != mm(z, y), "non-commuting SPD initial pair")
    require(values == [7, 1] and good[0] == [scale(Q(1, 4), y), z, [Q(7, 4), Q(1, 4)]],
            "initial scaling")
    for states in (bad, good):
        for i, (y, z, values) in enumerate(states):
            require(mm(z, y, w) == mm(w, diag(values)), "product spectrum")
            if i == 0:
                continue
            a, b, prev = states[i-1]
            require(scale(2, y) == sub(scale(3, a), mm(a, b, a)), "coupled Y step")
            require(scale(2, z) == sub(scale(3, b), mm(b, a, b)), "coupled Z step")
            for old, new in zip(prev, values):
                require(4*new == old * (3-old)**2, "spectral recurrence")
                if states is good:
                    require(0 < new <= 1 and abs(1-new) <= (1-old)**2, "scaled residual")
            if states is bad:
                # For every x >= 7 the recurrence factor (x-3)^2/4 is at
                # least four, so the first product eigenvalue grows without bound.
                require(values[0] >= 4*prev[0] and values[1] == 1, "unstable mode")


def verify(records):
    require(records.keys() == KINDS.keys(), "Shampoo record names")
    s, r = records["shampoo_statistics"], records["shampoo_fourth_roots"]
    _verify_statistics(s)
    _verify_roots(s, r)
    _verify_contraction(r, records["kronecker_contraction"])
    _verify_rank_one(records["undamped_rank_one"])
    _verify_coupled(records["coupled_instability"])


def mutations():
    return [
        ("shampoo_statistics", ("epsilon",)),
        ("shampoo_statistics", ("gradients", 2, 0, 1)),
        ("shampoo_statistics", ("prefixes", 1, 1, 0, 0)),
        ("shampoo_fourth_roots", ("roots", 0, 1, 1)),
        ("shampoo_fourth_roots", ("inverse_roots", 1, 0, 0)),
        ("shampoo_fourth_roots", ("update", 1, 0)),
        ("kronecker_contraction", ("hessian", 3, 3)),
        ("kronecker_contraction", ("action", 0, 0)),
        ("kronecker_contraction", ("condition_after",)),
        ("undamped_rank_one", ("gradient", 1, 0)),
        ("undamped_rank_one", ("left_null", 0)),
        ("undamped_rank_one", ("kernel_inverse_roots", 4, 3, 0, 1)),
        ("coupled_instability", ("unscaled", 2, 0, 1, 1)),
        ("coupled_instability", ("unscaled", 3, 2, 0)),
        ("coupled_instability", ("scaled", 1, 1, 1, 0)),
    ]
