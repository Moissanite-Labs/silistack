"""Exact reference rotations. All Sylvester indices are in natural binary order."""

from fractions import Fraction
from functools import cache

SYLVESTER = (2, 4, 8, 16, 32, 64, 128, 256)
PALEY = (12, 20, 28)
BLOCKS = ((12, 16), (12, 32), (12, 128), (20, 128), (28, 128))
KERNELS = (256, 1024, 1536, 4096, 8192)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def signs(n, seed):
    result = []
    for _ in range(n):
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        result.append(-1 if seed >> 31 else 1)
    return result


def fwht(v):
    n = len(v)
    require(n > 0 and n & (n - 1) == 0, "invalid FWHT size")
    out = list(v)
    step = 1
    while step < n:
        for start in range(0, n, 2 * step):
            for a in range(start, start + step):
                b = a + step
                u, w = out[a], out[b]
                out[a], out[b] = u + w, u - w
        step *= 2
    return out


def field_sum(a, b, q):
    if q != 27:
        return (a + b) % q
    return sum(((a // k + b // k) % 3) * k for k in (1, 3, 9))


def square(a, q):
    if q != 27:
        return (a * a) % q
    # GF(3)[t]/(t^3 - t - 1), low coefficient first.
    x, y, z = a % 3, a // 3 % 3, a // 9
    return ((x*x + 2*y*z) % 3
            + 3 * ((2*x*y + 2*y*z + z*z) % 3)
            + 9 * ((y*y + 2*x*z + z*z) % 3))


@cache
def matrix(n):
    if n in SYLVESTER:
        return tuple(tuple((-1) ** ((i & j).bit_count() & 1) for j in range(n))
                     for i in range(n))
    require(n in PALEY, "unsupported Paley size")
    q = n - 1
    residues = {square(i, q) for i in range(1, q)}
    require(len(residues) == (q - 1) // 2 and 0 not in residues, "field squares")
    rows = [(1,) * n]
    for i in range(q):
        rows.append((1,) + tuple(1 if field_sum(i, j, q) in residues else -1
                                 for j in range(q)))
    return tuple(rows)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


def dense(h, x):
    return [dot(row, x) for row in h]


def gram(h):
    """Store a negative sign as a bit. XOR counts unequal entries exactly."""
    n = len(h)
    require(n > 0 and all(len(r) == n and all(e in (-1, 1) for e in r) for r in h), "signs")
    columns = tuple(zip(*h))
    require(columns == h, "symmetry")
    bits = [sum((x < 0) << i for i, x in enumerate(c)) for c in columns]
    for i, a in enumerate(bits):
        for j, b in enumerate(bits):
            require(n - 2 * (a ^ b).bit_count() == n * (i == j), "Gram")
    return n * n


def blocks(p, k, x):
    require(len(x) == p * k, "wrong tensor length")
    inner = [fwht(x[i:i+k]) for i in range(0, len(x), k)]
    cols = tuple(zip(*inner))
    return [dot(row, c) for row in matrix(p) for c in cols]


def tensor_reference(p, k, x):
    # Opposite evaluation order and dense inner products.
    cols = tuple(zip(*(x[i:i+k] for i in range(0, len(x), k))))
    out = []
    for row in matrix(p):
        out.extend(dense(matrix(k), [dot(row, c) for c in cols]))
    return out


def stats(x):
    n = len(x)
    energy = dot(x, x)
    require(energy > 0, "zero energy")
    mu = Fraction(n * max(map(abs, x)) ** 2, energy)
    kappa = Fraction(n * sum(v**4 for v in x), energy**2)
    require(1 <= kappa <= mu <= n, "moment bounds")
    return mu, kappa


def pair(n):
    return ([((i * 17 + n) % 43) - 21 for i in range(n)],
            [((i * i + 5 * i + 11) % 37) - 18 for i in range(n)])


def structural_records():
    for n in SYLVESTER + PALEY:
        h = matrix(n)
        yield f"MATRIX {n} {gram(h)}"
        if n in SYLVESTER:
            for i in range(n):
                basis = [int(i == j) for j in range(n)]
                require(tuple(fwht(basis)) == h[i], "butterfly columns")
        for i, row in enumerate(h):
            yield f"ROW {n} {i} " + "".join("+" if v == 1 else "-" for v in row)
        x, y = pair(n)
        for seed in (0, 19, 2026):
            s = signs(n, seed) if seed else [1] * n
            a, b = ([t * u for t, u in zip(s, v)] for v in (x, y))
            hx, hy = dense(h, a), dense(h, b)
            require(dot(hx, hy) == n * dot(x, y), "bilinear identity")
            if n in SYLVESTER:
                require(fwht(a) == hx and fwht(b) == hy, "butterfly")
            yield " ".join(map(str, ("PAIR", n, seed, dot(x, y), dot(hx, hy), *hx, *hy)))
        spike = [1] + [0] * (n - 1)
        flat = dense(h, spike)
        require(stats(spike) == (n, n) and stats(flat) == (1, 1), "spike")
        j = n // 2 + 1 if n > 2 else 1
        column = [row[j] for row in h]
        z = dense(h, column)
        require(z == [n * (i == j) for i in range(n)], "column concentration")
        require(stats(column) == (1, 1) and stats(z) == (n, n), "obstruction")
        yield f"SPIKE {n} {n} {n} 1 1 {j} 1 1 {n} {n}"
        if n == 256:
            seed = 42
            signed = [v*s for v, s in zip(column, signs(n, seed))]
            rotated = fwht(signed)
            mu, kappa = stats(rotated)
            require(rotated == dense(h, signed) and kappa < 3, "signed Walsh column")
            yield (f"WALSH {n} {j} {seed} {mu.numerator}/{mu.denominator} "
                   f"{kappa.numerator}/{kappa.denominator}")
    for p, k in BLOCKS:
        n = p * k
        # Every tensor Gram entry is a product of two certified entries.
        require(gram(matrix(p)) * gram(matrix(k)) == n * n, "tensor Gram size")
        x, y = pair(n)
        hx, hy = blocks(p, k, x), blocks(p, k, y)
        require(hx == tensor_reference(p, k, x) and hy == tensor_reference(p, k, y),
                "tensor action")
        require(dot(hx, hy) == n * dot(x, y) and blocks(p, k, hx) == [n*v for v in x],
                "tensor identity")
        yield f"TENSOR {p} {k} {n*n} {dot(x,y)} {dot(hx,hy)} {dot(hx,hx)}"


def kernel_records():
    for n in KERNELS:
        x = [((i * 17 + 23) % 257) - 128 for i in range(n)]
        for seed in (0, 42, 2026):
            s = signs(n, seed) if seed else [1] * n
            v = [t*u for t, u in zip(s, x)]
            h = (lambda w: blocks(12, 128, w)) if n == 1536 else fwht
            z = h(v)
            require(h(z) == [n*t for t in v], "kernel round trip")
            require(dot(z,z) == n * dot(x,x), "kernel energy")
            yield " ".join(map(str, ("KERNEL", n, seed, *z)))
