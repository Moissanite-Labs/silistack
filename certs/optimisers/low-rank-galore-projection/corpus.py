"""Generate exact witnesses with column vectors and weighted outer products.

Each family builds its own claims from the construction parameters. Transpose
once, at the output boundary, to store matrices as lists of rows.
"""

from fractions import Fraction as F


def rows(columns):
    return tuple(zip(*columns, strict=True))


def encode(value):
    if isinstance(value, dict):
        return {key: encode(entry) for key, entry in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(entry) for entry in value]
    return str(F(value))


def frame(size, seed):
    """Use a normalized 4-by-4 Hadamard frame or a Householder reflection."""
    if size == 4 and seed % 2 == 0:
        return tuple(tuple(F((-1) ** ((i & j).bit_count()), 2)
                           for i in range(4)) for j in range(4))
    v = tuple(1 + (3 * i + seed) % 7 for i in range(size))
    d = sum(x * x for x in v)
    return tuple(tuple(int(i == j) - F(2 * x * y, d)
                       for i, x in enumerate(v)) for j, y in enumerate(v))


def samples(m, n, seed):
    """Small rationals with mixed signs, zeros and varied denominators."""
    return tuple(tuple(F((13 * i + 7 * j + i * j + seed) % 23 - 11,
                         1 + (5 * i + j + seed) % 7)
                       for i in range(m)) for j in range(n))


def combine(vectors, weights):
    return tuple(sum(x * w for x, w in zip(entries, weights, strict=True))
                 for entries in zip(*vectors, strict=True))


def expand(basis, coords):
    return tuple(combine(basis, col) for col in coords)


def analyze(basis, columns):
    return tuple(tuple(sum(x * y for x, y in zip(u, g, strict=True))
                       for u in basis) for g in columns)


def energy(columns):
    return sum(x * x for col in columns for x in col)


def projection():
    for m in range(1, 9):
        for n in (m, m + 3):
            for r in range(1, m + 1):
                u = frame(m, n + r)
                g = samples(m, n, m + n + 2 * r)
                coords = analyze(u, g)
                kept = tuple(col[:r] for col in coords)
                discarded = tuple(col[r:] for col in coords)
                yield m, n, r, dict(U=rows(u), G=rows(g), R=rows(kept),
                                    projected=rows(expand(u[:r], kept)),
                                    total=energy(g), kept=energy(kept),
                                    discarded=energy(discarded))


def spectral(u, v, weights):
    """Sum w_i u_i v_i^T. The unused right directions contribute zero."""
    return expand(u, [tuple(w * x for w, x in zip(weights, col, strict=True))
                      for col in rows(v[:len(u)])])


def truncation():
    for m, n, r in ((3, 3, 2), (4, 6, 2), (5, 5, 3), (6, 8, 4), (7, 9, 2)):
        u = frame(m, n)
        v = frame(n, m + 1)
        for mode in ("gap", "tie", "within", "deficient", "null", "zero"):
            sigma = [F(m - i, 3) for i in range(m)]
            if mode == "tie":
                sigma[r] = sigma[r - 1]
            elif mode == "deficient":
                sigma[r:] = [F(0)] * (m - r)
            elif mode == "null":
                sigma[r - 1:] = [F(0)] * (m - r + 1)
            elif mode == "zero":
                sigma = [F(0)] * m

            # Cross the cutoff except when probing an in-span change of basis.
            a, b = (0, 1) if mode == "within" else (r - 1, r)
            c, s = F(3, 5), F(4, 5)
            q = list(u[:r])
            q[a] = combine((u[a], u[b]), (c, s))
            if b < r:
                q[b] = combine((u[a], u[b]), (-s, c))
            excess = 0 if b < r else s * s * (sigma[a] ** 2 - sigma[b] ** 2)
            yield m, n, r, dict(U=rows(u), V=rows(v), sigma=sigma,
                                G=rows(spectral(u, v, sigma)), Q=rows(q),
                                tail=sum(x * x for x in sigma[r:]), excess=excess)


def trajectory():
    for m, n, r in ((2, 2, 1), (3, 4, 2), (4, 6, 1), (4, 7, 2),
                    (5, 6, 3), (6, 6, 3), (7, 8, 2), (6, 10, 5)):
        u = frame(m, n)
        v = frame(n, m)
        windows = []
        cumulative = [F(0)] * m
        # A cyclic cover with an extra window exercises repeated directions.
        # Order each spectrum so the selected columns are leading singular
        # vectors of that window's gradient, with a strict gap at the cutoff.
        for t in range((m + r - 1) // r + 1):
            order = [(t * r + i) % m for i in range(m)]
            active = order[:r]
            eta = F(2, t + 3)
            gains = [F(0)] * m
            for i, axis in enumerate(order):
                gains[axis] = F(m + t - i, t + 2)
            change = [-eta * g if i in active else F(0) for i, g in enumerate(gains)]
            for i in active:
                cumulative[i] += change[i]
            windows.append(dict(P=rows([u[i] for i in active]), eta=eta,
                                G=rows(spectral(u, v, gains)),
                                delta=rows(spectral(u, v, change))))
        yield m, n, r, dict(windows=windows, cumulative=rows(spectral(u, v, cumulative)))


def memory():
    for a, b in ((1, 1), (2, 3), (3, 3), (5, 10), (7, 21), (12, 12),
                 (32, 80), (192, 384), (1024, 4096), (4096, 4096),
                 (3 << 32, 6 << 32)):
        full = 2 * a * b
        threshold = F(full, a + 2 * b)
        base = int(threshold)
        for r in sorted({1, a, base - 1, base, base + 1}):
            if 1 <= r <= a:
                state = a * r + 2 * b * r
                for m, n in ([(a, b), (b, a)] if a < b else [(a, b)]):
                    yield m, n, r, dict(full=full, projected=state,
                                        ratio=F(state, full), threshold=threshold)


def average(history, beta):
    """Evaluate the closed-form geometric sum independently at each prefix."""
    weights = tuple((1 - beta) * beta ** t for t in range(len(history)))
    return tuple(combine(cols, weights) for cols in zip(*reversed(history), strict=True))


def moments():
    for m, n, r in ((2, 3, 1), (3, 3, 2), (4, 6, 2),
                    (5, 7, 1), (6, 6, 4), (7, 8, 3)):
        p = frame(m, n)[:r]
        for beta in (F(1, 2), F(9, 10)):
            gradients = [samples(m, n, t) for t in range(3)]
            last = samples(r, n, m + n)
            gradients.append(expand(p, last))
            reduced = [analyze(p, g) for g in gradients[:-1]] + [last]
            lifted = expand(p, [tuple(x * x for x in col) for col in last])
            defect = tuple(tuple(x - y * y for x, y in zip(a, b, strict=True))
                           for a, b in zip(lifted, gradients[-1], strict=True))
            steps = range(1, len(gradients) + 1)
            yield m, n, r, dict(P=rows(p), beta=beta, gradients=list(map(rows, gradients)),
                                full=[rows(average(gradients[:i], beta)) for i in steps],
                                reduced=[rows(average(reduced[:i], beta)) for i in steps],
                                defect=rows(defect))


def stagnation():
    for m, n, r in ((2, 2, 1), (3, 4, 1), (4, 5, 1), (4, 6, 2),
                    (5, 5, 2), (6, 8, 3), (7, 9, 2), (8, 8, 4)):
        u = frame(m, n)
        p, fresh = u[:r], u[r:2 * r]
        target = samples(m, n, m + n)
        old = samples(r, n, 2 * m)
        residual = samples(r, n, 2 * n + 1)
        stalled = tuple(combine(pair, (1, 1))
                        for pair in zip(target, expand(fresh, residual), strict=True))
        initial = tuple(combine(pair, (1, 1))
                        for pair in zip(stalled, expand(p, old), strict=True))
        yield m, n, r, dict(P=rows(p), complement=rows(u[r:]), fresh=rows(fresh),
                            initial=rows(initial),
                            target=rows(target), stalled=rows(stalled),
                            loss=energy(residual) / 2, old=rows(old),
                            leakage=rows(expand(fresh, old)))


def records():
    for family in (projection, truncation, trajectory, memory, moments, stagnation):
        for m, n, r, payload in family():
            yield family.__name__, dict(m=m, n=n, r=r, **encode(payload))
