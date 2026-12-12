"""Two centred laws with the same marginals and different Fisher spectra."""

from exact import (Q, add, diag, eye, kron, mm, outer, require, scale, spd,
                   tr, zeros)

KINDS = {"independent_fisher": "theorem", "correlated_fisher": "counterexample"}
ACTIVATIONS = [[3, 4], [-3, -4], [-8, 6], [8, -6]]
GRADIENTS = [[5, 12], [-5, -12], [-36, 15], [36, -15]]


def generate():
    result = {}
    for name, weight in zip(KINDS, (2, 3)):
        law = [[Q(weight if i//2 == j//2 else 4-weight, 32)
                for j in range(4)] for i in range(4)]
        a, s, f = zeros(2, 2), zeros(2, 2), zeros(4, 4)
        for i, g in enumerate(GRADIENTS):
            for j, x in enumerate(ACTIVATIONS):
                p = law[i][j]
                a = add(a, scale(p, outer(x, x)))
                s = add(s, scale(p, outer(g, g)))
                gradient = [u*v for u in g for v in x]
                f = add(f, scale(p, outer(gradient, gradient)))
        result[name] = {
            "law": law, "activation": a, "backprop": s, "fisher": f,
            "separable": kron(s, a),
            "spectrum": [4225 * q * law[i][j] * 4
                         for i, j, q in ((0, 0, 1), (0, 2, 4), (2, 0, 9), (2, 2, 36))],
            "predicted": [Q(4225 * q, 4) for q in (1, 4, 9, 36)],
        }
    return result


def covariance(samples):
    columns = tr(samples)
    require(all(sum(col) == 0 for col in columns), "uncentred samples")
    return scale(Q(1, 4), mm(columns, samples))


def gauss_newton(law):
    """Average Jᵀ Cov(g | a) J for the linear map X ↦ Xᵀa."""
    result = zeros(4, 4)
    for j, a in enumerate(ACTIVATIONS):
        conditional = [4 * row[j] for row in law]
        mean = mm([conditional], GRADIENTS)
        require(mean == [[0, 0]], "non-zero conditional score")
        cov = mm(tr(GRADIENTS), diag(conditional), GRADIENTS)
        jac = [[*a, 0, 0], [0, 0, *a]]
        result = add(result, scale(Q(1, 4), mm(tr(jac), cov, jac)))
    return result


def verify(records):
    require(records.keys() == KINDS.keys(), "Fisher inventory")
    a, s = covariance(ACTIVATIONS), covariance(GRADIENTS)
    # Unit directions of g and a, ordered to match g ⊗ a.
    basis = kron(scale(Q(1, 13), [[5, -12], [12, 5]]),
                 scale(Q(1, 5), [[3, -4], [4, 3]]))
    require(mm(tr(basis), basis) == eye(4), "non-orthonormal eigenvectors")
    for name, r in records.items():
        independent = name == "independent_fisher"
        p = r["law"]
        require(len(p) == len(tr(p)) == 4 and all(x > 0 for row in p for x in row),
                "invalid probability table")
        require(all(sum(row) == Q(1, 4) for row in p + tr(p)), "changed marginal")
        require(all(x == Q(1, 16) for row in p for x in row) == independent,
                "incorrect independence claim")
        require(a == r["activation"] and s == r["backprop"], "second moments")
        f, k = r["fisher"], r["separable"]
        require(f == gauss_newton(p) and k == kron(s, a) and spd(f) and spd(k), "curvature")
        require((f == k) == independent, "factorisation")
        for matrix, key in ((f, "spectrum"), (k, "predicted")):
            require(mm(tr(basis), matrix, basis) == diag(r[key]), "curvature eigenpairs")
        if not independent:
            # Every Kronecker product of two 2 by 2 matrices must pass this test.
            require(f[0][0]*f[3][3] != f[1][1]*f[2][2], "separable diagonal")
            require(set(r["spectrum"]).isdisjoint(r["predicted"]) and
                    2 * max(r["spectrum"]) == 3 * max(r["predicted"]),
                    "eigenvalue obstruction")


def mutations():
    for name in KINDS:
        for key in ("law", "activation", "backprop", "fisher", "separable"):
            yield name, (key, 0, 1)
        for key in ("spectrum", "predicted"):
            for index in range(4):
                yield name, (key, index)
