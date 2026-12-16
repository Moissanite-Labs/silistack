"""Generate the synthetic certificate file using direct coordinate sums."""

from random import Random

WIDTHS = (16, 32, 64, 128, 256)
SIZES = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
         127, 128, 129, 191, 192, 193, 255, 256)


def retrieval():
    """Numerators for the eight-document top-three example, in corpus order."""
    rng = Random(927)
    q = [12] * 16 + [rng.randint(-1, 1) for _ in range(240)]
    docs = [[4 * level] * 16 + [rng.randint(-1, 1) for _ in range(240)]
            for level in (3, 8, 1, 7, 2, 6, 5, 4)]
    return 7, q, docs


def _norm(x):
    return sum(a * a for a in x)


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _pair(scale, d, q, x, y):
    z = [a - b for a, b in zip(x, y, strict=True)]
    delta = _dot(q[:d], z[:d])
    qt, dt = _norm(q[d:]), _norm(z[d:])
    verdict = int(delta > 0 and delta * delta > qt * dt)
    return ('P', scale, d, *q, *x, *y, delta, qt, dt, _dot(q, z), verdict)


def _sparse(head, tail):
    return [head] + [0] * 15 + [tail] + [0] * 239


def _prefixes(rng):
    scale, q, docs = retrieval()
    extra = [[0] * 256, [-1000] * 256, _sparse(4, -2)]
    extra.extend([rng.randint(-1000, 1000) for _ in range(256)] for _ in range(20))
    for x in [q, *docs, *extra]:
        yield ('E', scale, *x, *(_norm(x[:d]) for d in WIDTHS))

    for d in WIDTHS:
        for i in (1, 3, 5):
            for j in (0, 2, 4, 6, 7):
                yield _pair(scale, d, q, docs[i], docs[j])
        for i, j in ((1, 3), (1, 5), (3, 5)):
            yield _pair(scale, d, q, docs[i], docs[j])
    for i in range(8):
        for d in WIDTHS:
            yield _pair(13, d, *extra[3 + i:6 + i])
    # Inversion, boundary tie, surviving order, negative gap, and a prefix tie.
    for head, tail in ((1, -2), (1, -1), (1, 2), (-3, 1), (0, 1)):
        yield _pair(1, 16, _sparse(1, 1), _sparse(head, tail), _sparse(0, 0))


def _quantized(rng):
    for d in SIZES:
        for case in range(4):
            u = [rng.choice((-1, 1)) for _ in range(d)]
            v = [rng.choice((-1, 1)) for _ in range(d)]
            if case == 0:
                v = u
            elif case == 1:
                v = [-t for t in u]
            h = sum(a != b for a, b in zip(u, v))
            yield ('B', d, *u, *v, h, _dot(u, v))

            a = [rng.randint(-1, 1) for _ in range(d)]
            b = [rng.randint(-1, 1) for _ in range(d)]
            pairs = list(zip(a, b))
            counts = [pairs.count(p) for p in ((1, 1), (-1, -1), (1, -1), (-1, 1))]
            yield ('T', d, *a, *b, *counts, _dot(a, b))

            q = [rng.randint(-128, 127) for _ in range(d)]
            q[0] = -128 if case % 2 == 0 else 127
            if case < 2:
                v = [(1 if t >= 0 else -1) * (-1 if case else 1) for t in q]
            yield ('A', d, *q, *v, _dot(q, v), sum(map(abs, q)))


def rows():
    rng = Random(97851)
    yield from _prefixes(rng)
    yield from _quantized(rng)
    for d in (4, 16, 64, 256):
        for j in range(4):
            x, y = [0] * d, [0] * d
            x[j], y[(j + 1) % d] = 3, 5
            # Distinct columns of a Sylvester matrix disagree in exactly half the rows.
            yield ('H', 7, d, *x, *y, 0, d // 2, 0, 9, 25)


def render():
    return ''.join(' '.join(map(str, row)) + '\n' for row in rows())


if __name__ == '__main__':
    print(render(), end='')
