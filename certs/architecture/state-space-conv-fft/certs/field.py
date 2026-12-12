"""Prime field implementation. Inputs are serialized coefficients, never Fractions."""

from math import isqrt

P = 998244353
G = 3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def residue(value):
    num, _, den = str(value).partition("/")
    return int(num) * pow(int(den or "1"), -1, P) % P


def valid_length(n):
    return n > 0 and n & (n - 1) == 0 and n <= 1 << 23


def transform(values, inverse=False):
    """Split by parity. At each level the children use the square of the root."""
    n = len(values)
    check(valid_length(n), "unsupported transform length")
    root = pow(G, (P - 1) // n, P)

    def split(xs, w):
        if len(xs) == 1:
            return xs[:]
        even = split(xs[::2], w * w % P)
        odd = split(xs[1::2], w * w % P)
        lo, hi = [], []
        r = 1
        for a, b in zip(even, odd, strict=True):
            lo.append((a + r * b) % P)
            hi.append((a - r * b) % P)
            r = r * w % P
        return lo + hi

    if inverse:
        scale = pow(n, -1, P)
        return [x * scale % P for x in split(values, pow(root, -1, P))]
    return split(values, root)


def convolve(u, v, n):
    check(0 < len(u) <= n and 0 < len(v) <= n, "truncated input")
    left = transform(u + [0] * (n - len(u)))
    right = transform(v + [0] * (n - len(v)))
    return transform([a * b % P for a, b in zip(left, right, strict=True)], True)


def direct(u, v):
    out = [0] * (len(u) + len(v) - 1)
    for i, x in enumerate(u):
        for j, y in enumerate(v):
            out[i + j] = (out[i + j] + x * y) % P
    return out


def evaluate(system, samples):
    """Advance the input state and the free response to B in parallel."""
    a = [[residue(q) for q in row] for row in system["A"]]
    b = [residue(q) for q in system["B"]]
    c = [residue(q) for q in system["C"]]
    d = residue(system["D"])
    n = len(b)
    h, free = [0] * n, b.copy()
    k, y = [], []
    for x in samples:
        k.append(sum(c[i] * free[i] for i in range(n)) % P)
        state = [x * bi for bi in b]
        impulse = [0] * n
        for j in range(n):
            for i in range(n):
                state[i] += a[i][j] * h[j]
                impulse[i] += a[i][j] * free[j]
        h = [s % P for s in state]
        free = [s % P for s in impulse]
        y.append((d * x + sum(c[i] * h[i] for i in range(n))) % P)
    return k, y


def verify_lti(row):
    s = row["system"]
    x = [residue(q) for q in row["x"]]
    k, y = evaluate(s, x)
    check(k == [residue(q) for q in row["kernel"]], "field kernel")
    check(y == [residue(q) for q in row["y"]], "field recurrence")
    check(y == row["y_mod"], "stored field output")
    full = direct(k, x)
    n = row["padded"]
    check(n == 1 << (len(full) - 1).bit_length(), "padding rule")
    padded = convolve(k, x, n)
    check(padded == full + [0] * (n - len(full)), "linear convolution")
    d = residue(s["D"])
    check(y == [(d * xi + padded[i]) % P for i, xi in enumerate(x)], "field duality")
    return k, x, full


def verify_wrap(row):
    length, n = row["length"], row["circular"]
    r = residue(row["ratio"])
    x = [pow(r, t, P) for t in range(length)]
    k, y = evaluate({"A": [[r]], "B": [1], "C": [1], "D": 0}, x)
    check(k == x, "geometric impulse")
    circular = convolve(k, x, n)
    full = direct(k, x)
    padded = convolve(k, x, row["padded"])
    check(padded == full + [0] * (len(padded) - len(full)), "padded tail")
    check(padded[:length] == y, "padded geometric response")
    residual = [(u - v) % P for u, v in zip(circular, padded[:n], strict=True)]
    excess = 2 * length - 1 - n
    expected = [(excess - i) * pow(r, i + n, P) % P for i in range(excess)]
    check(excess > 0 and all(expected), "vanishing alias")
    check(residual == expected + [0] * (n - excess), "field alias formula")
    check(residual == row["residual_mod"] == list(map(residue, row["residual"])),
          "alias reduction")


def verify_transform():
    check(all(P % i for i in range(2, isqrt(P) + 1)), "composite modulus")
    check(P - 1 == (1 << 23) * 7 * 17 and pow(G, P - 1, P) == 1
          and all(pow(G, (P - 1) // q, P) != 1 for q in (2, 7, 17)), "root order")
    for power in range(24):
        n = 1 << power
        w = pow(G, (P - 1) // n, P)
        check(pow(w, n, P) == 1 and (n == 1 or pow(w, n // 2, P) == P - 1),
              "radix root")
        if n <= 128:
            x = [(i**3 - i - 1) % P for i in range(n)]
            spectrum = [sum(x[j] * pow(w, i * j, P) for j in range(n)) % P
                        for i in range(n)]
            check(transform(x) == spectrum and transform(spectrum, True) == x,
                  "direct transform")


def det(rows):
    """Prime-field elimination on a copy, with a zero result for singular points."""
    m = [row[:] for row in rows]
    result = 1
    for j in range(len(m)):
        pivot = next((i for i in range(j, len(m)) if m[i][j]), None)
        if pivot is None:
            return 0
        if pivot != j:
            result = -result
            m[pivot], m[j] = m[j], m[pivot]
        result = result * m[j][j] % P
        inv = pow(m[j][j], -1, P)
        for i in range(j + 1, len(m)):
            factor = inv * m[i][j] % P
            for k in range(j, len(m)):
                m[i][k] = (m[i][k] - factor * m[j][k]) % P
    return result


def verify_similarity(row):
    basis = [list(map(residue, line)) for line in row["basis"]]
    check(det(basis) != 0, "singular field change")
    d = len(basis)
    # Check the supplied change of coordinates itself, not just the response.
    s, t = row["modal"], row["target"]
    check(residue(s["D"]) == residue(t["D"]), "field feedthrough")
    for i in range(d):
        pb = sum(basis[i][k] * residue(t["B"][k]) for k in range(d))
        cp = sum(residue(s["C"][k]) * basis[k][i] for k in range(d))
        check(pb % P == residue(s["B"][i]) and cp % P == residue(t["C"][i]),
              "field transformed vectors")
        for j in range(d):
            ap = sum(residue(s["A"][i][k]) * basis[k][j] for k in range(d))
            pt = sum(basis[i][k] * residue(t["A"][k][j]) for k in range(d))
            check((ap - pt) % P == 0, "field transformed transition")
    k = list(map(residue, row["kernel"]))
    for name in ("modal", "target"):
        s = row[name]
        check(evaluate(s, [0] * len(k))[0] == k, "field similarity")
        # At d+1 arguments, compare determinants of degree at most d.
        # There is no division by the characteristic polynomial, even at poles.
        for z in range(d + 1):
            base = [[((i == j) * z - residue(q)) % P for j, q in enumerate(line)]
                    for i, line in enumerate(s["A"])]
            block = [line + [-residue(b) % P]
                     for line, b in zip(base, s["B"], strict=True)]
            block.append(list(map(residue, s["C"])) + [residue(s["D"])])
            for key, m in (("num", block), ("den", base)):
                coeffs = row[key]
                check(len(coeffs) == d + 1, "transfer degree")
                value = sum(residue(c) * pow(z, i, P) for i, c in enumerate(coeffs)) % P
                check(det(m) == value, "field transfer polynomial")
