"""Kronecker identities on nine ordered pairs of rational SPD blocks."""

from itertools import product

from exact import (Q, add, clear, det, diag, dot, eye, inv, kron, mm, mv,
                   require, scale, spd, tr, vec)

PAIRS = tuple(product((2, 3, 4), repeat=2))
KINDS = dict.fromkeys(("mixed_product", "inverse", "trace", "determinant",
                       "column_vectorisation"), "theorem")


def dense(m, n, offset):
    return [[((3*i + 5*j + i*j + offset) % 11) - 5
             for j in range(n)] for i in range(m)]


def block(n, offset):
    g = dense(n, n, offset)
    return add(mm(g, tr(g)), diag([Q(i+1, offset+1) for i in range(n)]))


def inputs(n, m):
    a, b = block(n, 1), block(m, 4)
    c, d = dense(n, n+1, 3), dense(m, m+1, 6)
    return a, b, c, d


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def generate():
    result = {key: {"cases": []} for key in KINDS}
    for n, m in PAIRS:
        a, b, c, d = inputs(n, m)
        k = kron(a, b)
        x = dense(n+1, m, 2)
        denominator, numerator = clear(kron(inv(a), inv(b)))
        cases = {
            "mixed_product": {"value": mm(k, kron(c, d))},
            "inverse": {"denominator": denominator, "numerator": numerator},
            "trace": {"value": trace(k)},
            "determinant": {"value": det(k)},
            # Both factors are rectangular, so the transpose matters.
            "column_vectorisation": {"value": mv(kron(tr(d), c), vec(x))},
        }
        for name, values in cases.items():
            result[name]["cases"].append({"orders": [n, m], **values})
    return result


def check_inverse(k, a, b, case):
    d, z = case["denominator"], case["numerator"]
    require(type(d) is int and d > 0 and
            all(type(x) is int for row in z for x in row), "integer inverse scale")
    h, w = clear(k)
    unit = scale(h*d, eye(len(k)))
    require(mm(z, w) == unit == mm(w, z), "two-sided cleared inverse")
    require((d, z) == clear(kron(inv(a), inv(b))), "factorised inverse")


def check_products(a, b, c, d, k, case):
    value = case["value"]
    require(value == kron(mm(a, c), mm(b, d)), "mixed-product right side")
    # Construct columns independently of the Kronecker product routine.
    cols = [[x*y for x in u for y in v] for u in tr(c) for v in tr(d)]
    require(value == [[dot(row, col) for col in cols] for row in k],
            "mixed-product left side")


def verify(records):
    require(records.keys() == KINDS.keys(), "algebra inventory")
    for r in records.values():
        require([c["orders"] for c in r["cases"]] == [list(p) for p in PAIRS],
                "missing or disordered block pair")
    for index, (n, m) in enumerate(PAIRS):
        a, b, c, d = inputs(n, m)
        require(spd(a) and spd(b), "Sylvester test on factors")
        k = kron(a, b)
        require(k == [[a[i//m][j//m]*b[i%m][j%m] for j in range(n*m)]
                      for i in range(n*m)], "Kronecker indexing")
        case = {name: r["cases"][index] for name, r in records.items()}
        check_products(a, b, c, d, k, case["mixed_product"])
        check_inverse(k, a, b, case["inverse"])
        require(trace(k) == case["trace"]["value"] == trace(a)*trace(b),
                "trace factorisation")
        require(det(k) == case["determinant"]["value"] == det(a)**m * det(b)**n,
                "determinant powers")
        x = dense(n+1, m, 2)
        v = case["column_vectorisation"]["value"]
        require(v == mv(kron(tr(d), c), vec(x)) == vec(mm(c, x, d)),
                "column order or missing transpose")


def mutations():
    for index in range(len(PAIRS)):
        base = ("cases", index)
        for key in KINDS:
            yield key, base + ("orders", 0)
        yield "mixed_product", base + ("value", 0, 1)
        yield "inverse", base + ("numerator", 1, 0)
        yield "inverse", base + ("denominator",)
        for key in ("trace", "determinant"):
            yield key, base + ("value",)
        yield "column_vectorisation", base + ("value", 1)
