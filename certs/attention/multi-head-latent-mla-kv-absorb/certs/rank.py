"""Stack all K and V head maps, then certify the shared rank constraint."""

from fractions import Fraction as Q


def require(ok, message):
    if not ok:
        raise ValueError(message)


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Q(0))


def product(a, b):
    columns = transpose(b)
    return [[dot(x, y) for y in columns] for x in a]


def distance2(a, b):
    return sum((x - y)**2 for u, v in zip(a, b, strict=True)
               for x, y in zip(u, v, strict=True))


def rank(matrix):
    """Row elimination over Q, independent of the column projector."""
    rows = [list(map(Q, row)) for row in matrix]
    k = 0
    for j in range(len(rows[0])):
        pivot = next((i for i in range(k, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[pivot], rows[k] = rows[k], rows[pivot]
        for i in range(k + 1, len(rows)):
            scale = rows[i][j] / rows[k][j]
            if scale:
                rows[i] = [x - scale * y for x, y in zip(rows[i], rows[k], strict=True)]
        k += 1
    return k


def projector(matrix):
    """Unnormalised Gram-Schmidt avoids irrational square roots."""
    basis = []
    for v in transpose(matrix):
        for u, norm in basis:
            scale = dot(v, u) / norm
            v = [x - scale * y for x, y in zip(v, u, strict=True)]
        norm = dot(v, v)
        if norm:
            basis.append((v, norm))
    return [[sum((v[i] * v[j] / norm for v, norm in basis), Q(0))
             for j in range(len(matrix))] for i in range(len(matrix))]


def frame(m, r):
    # The first r columns of a Householder reflector in Q^(m x m).
    u = list(range(1, m + 1))
    norm = dot(u, u)
    return [[Q(i == j) - 2 * u[i] * u[j] / norm for j in range(r)]
            for i in range(m)]


def encode(matrix):
    return [list(map(str, row)) for row in matrix]


def records():
    for h, dk, dv, r, c in ((2, 1, 1, 4, 1), (2, 2, 1, 6, 2),
                            (3, 1, 2, 7, 3), (4, 2, 2, 12, 5)):
        m = h * (dk + dv)
        t = frame(m, r)
        for case in ("optimal", "dense", "dependent", "zero"):
            if case == "optimal":
                up = [row[:c] for row in t]
                down = [[Q(i == j) for j in range(r)] for i in range(c)]
            else:
                up = [[Q((i * (j + 1) + j * j) % 11 - 5, j + 2)
                       for j in range(c)] for i in range(m)]
                down = [[Q((i + 2 * j + i * j) % 7 - 3, i + 1)
                         for j in range(r)] for i in range(c)]
                if case == "dependent":
                    for row in up:
                        row[-1] = row[0] if c > 1 else Q(0)
                if case == "zero":
                    down = [[Q(0)] * r for _ in range(c)]
            kv = product(up, down)
            yield dict(kind=case, heads=h, key_width=dk, value_width=dv,
                       hidden=r, latent=c, target=encode(t), up=encode(up),
                       down=encode(down), stacked_rank=rank(kv), lower_bound2=r - c,
                       projection_error2=str(distance2(t, product(projector(kv), t))),
                       error2=str(distance2(t, kv)))


def verify(row):
    h, dk, dv, r, c = (row[k] for k in (
        "heads", "key_width", "value_width", "hidden", "latent"))
    m = h * (dk + dv)
    require(h >= 2 and min(dk, dv) > 0 and 0 < c < r <= m, "invalid rank case")

    def matrix(key, rows, cols):
        a = [list(map(Q, v)) for v in row[key]]
        require(len(a) == rows and all(len(v) == cols for v in a), "matrix shape")
        return a

    t = matrix("target", m, r)
    up = matrix("up", m, c)
    down = matrix("down", c, r)
    gram = product(transpose(t), t)
    require(rank(t) == r and all(gram[i][j] == (i == j)
            for i in range(r) for j in range(r)), "target frame")

    # Every key and value block uses the same down projection.
    kv = []
    for i in range(0, m, dk + dv):
        kv.extend(product(up[i:i + dk], down))
        kv.extend(product(up[i + dk:i + dk + dv], down))
    k = rank(kv)
    require(k == row["stacked_rank"] and k <= min(rank(up), rank(down)) <= c,
            "stacked rank")
    p = projector(kv)
    require(p == list(map(list, transpose(p))) and product(p, p) == p
            and product(p, kv) == kv and sum(p[i][i] for i in range(m)) == k,
            "orthogonal projector")
    pt = product(p, t)
    projection = distance2(t, pt)
    loss = distance2(t, kv)
    require(loss == projection + distance2(pt, kv), "Pythagorean split")
    require(projection == Q(row["projection_error2"]) and loss == Q(row["error2"]),
            "reconstruction error")
    require(projection >= r - k >= r - c == row["lower_bound2"] > 0,
            "capacity bound")
    if row["kind"] == "optimal":
        require(loss == r - c, "sharpness")
    if row["kind"] == "dependent":
        require(k < c, "dependent columns")
    if row["kind"] == "zero":
        require(k == 0 and loss == r, "zero reconstruction")


def mutations():
    count = 0
    for row in records():
        if row["kind"] != "optimal":
            continue
        verify(row)
        for key in ("target", "up", "down", "stacked_rank", "lower_bound2",
                    "projection_error2", "error2"):
            bad = row.copy()
            if isinstance(row[key], list):
                bad[key] = [v.copy() for v in row[key]]
                bad[key][0][0] = str(Q(bad[key][0][0]) + 1)
            else:
                bad[key] = -1
            try:
                verify(bad)
            except ValueError:
                count += 1
            else:
                raise ValueError("undetected rank mutation " + key)
    return count
