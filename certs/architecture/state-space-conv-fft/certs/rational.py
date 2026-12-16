"""Rational state, impulse, transfer polynomial, and folded-tail certificates."""

from fractions import Fraction as F
from functools import cache
from typing import NamedTuple


class System(NamedTuple):
    A: list
    B: list
    C: list
    D: F


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dot(row, col):
    return sum(a * b for a, b in zip(row, col, strict=True))


def mv(a, x):
    return [dot(row, x) for row in a]


def vm(x, a):
    return [dot(x, col) for col in zip(*a, strict=True)]


def mm(a, b):
    return [vm(row, b) for row in a]


def eye(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def inverse(a):
    n = len(a)
    identity = eye(n)
    aug = [row + unit for row, unit in zip(a, identity, strict=True)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if aug[i][j]), None)
        check(pivot is not None, "singular basis")
        aug[j], aug[pivot] = aug[pivot], aug[j]
        aug[j] = [x / aug[j][j] for x in aug[j]]
        for i in range(n):
            if i != j:
                aug[i] = [x - aug[i][j] * y for x, y in zip(aug[i], aug[j], strict=True)]
    inv = [row[n:] for row in aug]
    check(mm(a, inv) == mm(inv, a) == identity, "basis inverse")
    return inv


def change(s, p):
    pinv = inverse(p)
    return System(mm(pinv, mm(s.A, p)), mv(pinv, s.B), vm(s.C, p), s.D)


def impulse(s, length):
    row, k = s.C, []
    for _ in range(length):
        k.append(dot(row, s.B))
        row = vm(row, s.A)
    return k


def recurrence(s, x):
    state = [F(0)] * len(s.B)
    y = []
    for sample in x:
        state = [dot(row, state) + b * sample for row, b in zip(s.A, s.B, strict=True)]
        y.append(dot(s.C, state) + s.D * sample)
    return y


def determinant(constant, degree):
    """Coefficients of det(constant + z diag(I_degree, 0)), low power first."""
    n = len(constant)

    @cache
    def expand(columns):
        i = n - len(columns)
        if not columns:
            return [F(1)]
        result = [F(0)] * (len(columns) + 1)
        for pos, j in enumerate(columns):
            diag = i == j and i < degree
            if not constant[i][j] and not diag:
                continue
            minor = expand(columns[:pos] + columns[pos + 1:])
            for k, coeff in enumerate(minor):
                term = -coeff if pos % 2 else coeff
                result[k] += constant[i][j] * term
                if diag:
                    result[k + 1] += term
        return result

    return expand(tuple(range(n)))[:degree + 1]


def transfer(s):
    # The Schur complement of zI-A is D+C(zI-A)^(-1)B.
    n = len(s.A)
    base = [[-q for q in row] for row in s.A]
    block = [row + [-b] for row, b in zip(base, s.B, strict=True)] + [s.C + [s.D]]
    return determinant(block, n), determinant(base, n)


def check_moments(s, k, num, den):
    # At w = 1/z, H(1/w) = D + w K(w). Check coefficients after clearing den.
    series = [s.D] + k
    check(den[-1] == 1, "non-monic characteristic polynomial")
    for i in range(len(series)):
        coeff = sum(v * series[i - j] for j, v in enumerate(reversed(den)) if j <= i)
        check(coeff == (num[-1 - i] if i < len(num) else 0), "resolvent coefficients")


def matrix(a):
    return [list(map(str, row)) for row in a]


def encode(s):
    return {"A": matrix(s.A), "B": list(map(str, s.B)), "C": list(map(str, s.C)),
            "D": str(s.D)}


def decode(obj):
    return System([list(map(F, row)) for row in obj["A"]], list(map(F, obj["B"])),
                  list(map(F, obj["C"])), F(obj["D"]))


def systems():
    # V has eigenvectors (1, r, ..., r^(d-1)) as columns. V A V^-1 is companion.
    for d in (2, 3, 4, 5):
        roots = [F(-2, 3), F(1, 4), F(3, 5), F(-5, 7), F(2, 9)][:d]
        a = [[value * roots[i] for value in row] for i, row in enumerate(eye(d))]
        s = System(a, [F(i + 1, i + 2) for i in range(d)],
                   [F((-1)**i * (i + 2), i + 3) for i in range(d)], F(-3, 8))
        v = [[r**i for r in roots] for i in range(d)]
        p = [[q + j + 1 for j, q in enumerate(row)] for row in eye(d)]
        yield s, {"companion": inverse(v), "dense": p}


def inputs():
    yield [F(-5, 9)]
    yield [F(1)] + [F(0)] * 7
    for length in (13, 32, 33):
        yield [F((7*i*i + 5*i + 3) % 19 - 9, 1 + i % 7) for i in range(length)]


def generate():
    similarity, lti, wrap = [], [], []
    for modal, bases in systems():
        forms = {"diagonal": modal}
        d = len(modal.A)
        for name, p in bases.items():
            forms[name] = change(modal, p)
            num, den = transfer(forms[name])
            similarity.append({
                "form": name, "modal": encode(modal), "basis": matrix(p),
                "target": encode(forms[name]), "num": list(map(str, num)),
                "den": list(map(str, den)), "kernel": list(map(str, impulse(modal, 2*d+4))),
            })
        for name, s in forms.items():
            for x in inputs():
                lti.append({
                    "form": name, "system": encode(s), "x": list(map(str, x)),
                    "kernel": list(map(str, impulse(s, len(x)))),
                    "y": list(map(str, recurrence(s, x))),
                    "padded": 1 << (2 * len(x) - 2).bit_length(),
                })
    for length in (2, 4, 6, 7, 8, 11, 14, 16, 19, 27, 32, 38, 63, 64):
        n = 1 << (length - 1).bit_length()
        r = (F(1), F(-3, 5), F(2, 3))[length % 3]
        excess = 2 * length - 1 - n
        wrap.append({
            "length": length, "ratio": str(r), "circular": n,
            "padded": 1 << (2 * length - 2).bit_length(),
            "residual": [str(max(excess - t, 0) * r**(n + t)) for t in range(n)],
        })
    return {"lti.jsonl": lti, "similarity.jsonl": similarity, "wrap.jsonl": wrap}


def verify_similarity(row):
    s, t = decode(row["modal"]), decode(row["target"])
    p = [list(map(F, values)) for values in row["basis"]]
    d = len(p)
    check(all(s.A[i][j] == 0 for i in range(d) for j in range(d) if i != j), "modal")
    if row["form"] == "companion":
        check(t.A[:-1] == eye(d)[1:], "companion shifts")
    else:
        check(row["form"] == "dense" and all(all(line) for line in t.A), "dense form")
    # Use intertwining equations, independent of the inversion in change().
    check(determinant(p, 0)[0] != 0, "singular transform")
    check(mm(s.A, p) == mm(p, t.A) and mv(p, t.B) == s.B
          and t.C == vm(s.C, p) and t.D == s.D, "basis change")
    k = list(map(F, row["kernel"]))
    check(impulse(s, 2*d+4) == k == impulse(t, len(k)), "similar kernel")
    pair = (list(map(F, row["num"])), list(map(F, row["den"])))
    check(transfer(s) == pair == transfer(t), "transfer polynomial")
    check_moments(s, k, *pair)


def verify_lti(row):
    s = decode(row["system"])
    x, k, y = (list(map(F, row[key])) for key in ("x", "kernel", "y"))
    check(impulse(s, len(x)) == k, "rational impulse")
    check(recurrence(s, x) == y, "rational recurrence")
    convolution = [s.D * value + dot(k[:i+1], x[i::-1]) for i, value in enumerate(x)]
    check(convolution == y, "rational duality")


def verify_wrap(row):
    length, n, r = row["length"], row["circular"], F(row["ratio"])
    end = 2 * length - 1
    check(length <= n < end and n & (n - 1) == 0, "invalid circular length")
    size = 1 << (end - 1).bit_length()
    check(size == row["padded"], "invalid padded length")
    x = [r**i for i in range(length)]
    y = recurrence(System([[r]], [F(1)], [F(1)], F(0)), x)
    circular, padded = [F(0)] * n, [F(0)] * size
    for i, a in enumerate(x):
        for j, b in enumerate(x):
            circular[(i + j) % n] += a * b
            padded[(i + j) % size] += a * b
    check(padded[:length] == y and not any(padded[end:]), "rational padding")
    delta = [circular[t] - padded[t] for t in range(n)]
    check(delta == list(map(F, row["residual"])), "rational alias formula")
    check(delta == padded[n:end] + [0] * (2*n - end) and all(delta[:end-n]),
          "tail support")
