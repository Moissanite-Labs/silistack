"""Verify exact grids, both axis choices, sharp bounds, window states and sizes."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'duplicate key')
    return result


def reject_number(text):
    raise ValueError(f'invalid number {text}')


def check(actual, expected, name):
    """Check every key, length and type, including canonical rational strings."""
    if isinstance(expected, F):
        expected = str(expected)
    require(type(actual) is type(expected), f'{name} type')
    if isinstance(expected, list):
        require(len(actual) == len(expected), f'{name} length')
        for i, item in enumerate(expected):
            check(actual[i], item, f'{name}[{i}]')
    elif isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f'{name} fields')
        for key, item in expected.items():
            check(actual[key], item, f'{name}.{key}')
    else:
        require(actual == expected, f'{name} expected {expected}')


def nearest(x, a, b):
    # Search the four reconstructions directly. A tie favours the larger code.
    if a == b:
        return 0, a
    points = [(a * (3 - i) + b * i) / 3 for i in range(4)]
    code = min(range(4), key=lambda i: (abs(points[i] - x), -i))
    return code, points[code]


def geometry():
    grids = []
    for a, b in ((F(0), F(1)), (F(-5), F(4)), (F(-7, 11), F(13, 17)),
                 (F(1, 2**80), F(2**60)), (F(-3), F(-3))):
        radius = (b - a) / 6
        probes = []
        tight = []
        for i in (-8, *range(-1, 26), 32) if radius else (0,):
            x = ((24 - i) * a + i * b) / 24
            c, y = nearest(x, a, b)
            err = abs(y - x)
            if a <= x <= b:
                require(err <= radius, 'point error')
                if radius and err == radius:
                    tight.append((i, c))
            if x <= a or x >= b:
                require(y == (a if x <= a else b), 'endpoint or clamp')
            probes.append([x, c, y, err])
        require(tight == ([(4, 1), (12, 2), (20, 3)] if radius else []), 'midpoints')
        grids.append(dict(low=a, high=b, step=2 * radius, radius=radius, probes=probes))
    return grids


def product(matrix, vector):
    return [sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix]


def diff(left, right):
    return [x - y for x, y in zip(left, right, strict=True)]


def unique_max(scores):
    winner = max(scores)
    require(scores.count(winner) == 1, 'ambiguous winner')
    return scores.index(winner)


def separation(m):
    u = m / 3
    keys = [[m, -m, F(a), F(b)] for a, b in zip([4, 1, 2, 3], [-1, 1, -1, -1])]
    bad = [[m, -m, u, u if i == 1 else -u] for i in range(4)]
    for j, col in enumerate(zip(*keys)):
        for i, x in enumerate(col):
            require(nearest(x, min(col), max(col))[1] == x, 'channel error')
            require(nearest(x, -m, m)[1] == bad[i][j], 'token error')
            if j >= 2:
                require(abs(x - bad[i][j]) == u - abs(x), 'ordinary channel')
    q = [F(1)] * 4
    weights = [F(1, 5), F(1, 5), F(2, 5), F(1, 5)]
    exact, wrong = product(keys, q), product(bad, q)
    winners = list(map(unique_max, (exact, exact, wrong)))
    require(exact == [3, 2, 1, 2] and wrong == [0, 2 * u, 0, 0]
            and winners == [0, 0, 1], 'logit reversal')
    # Transposing interchanges row and column grids. Evaluate output coordinates.
    output, other = product(keys, weights), product(bad, weights)
    error = max(map(abs, diff(output, other)))
    bound = sum(w * (max(v) - min(v)) for w, v in zip(weights, zip(*keys))) / 6
    require(error == (m - 3) / 5 > bound == F(4, 15), 'value separation')
    return dict(m=m, keys=keys, per_channel=keys, per_token=bad,
                query=q, weights=weights, logits=[exact, exact, wrong], winners=winners,
                key_error=u - 1, outputs=[output, output, other],
                value_error=error, value_bound=bound)


def sharp(a):
    query = [F(2), F(1, 3), F(5, 7)]
    alpha = [F(1, 6), F(1, 3), F(1, 2)]
    values, decoded = [], []
    for z, length in zip([-a, F(2), F(-3, 2)], [3 * a, 6 * a, 15 * a]):
        xs = [z, z + length / 6, z + length]
        values.append(xs)
        decoded.append([nearest(x, z, z + length)[1] for x in xs])
    # Coefficients from the three spans and the two fixed linear functionals.
    logit = F(131, 42) * a
    output = F(5, 3) * a
    for vec, bound in ((query, logit), (alpha, output)):
        change = diff(product(zip(*decoded), vec), product(zip(*values), vec))
        require(change == [0, bound, 0], 'sharpness')
    return dict(scale=a, values=values, reconstructed=decoded, query=query, weights=alpha,
                logit_change=[F(0), logit, F(0)], logit_bound=logit,
                output_change=[F(0), output, F(0)], output_bound=output)


def cell(x, group):
    a, b = min(group), max(group)
    y = nearest(x, a, b)[1]
    radius = (b - a) / 6
    require(abs(x - y) <= radius, 'group radius')
    return y, radius


def trial(keys, values, q, alpha, g, r):
    n = 8 - r
    k, v, bounds, output_bound = [], [], [], F(0)
    for t in range(8):
        if t >= n:
            k.append(keys[t])
            v.append(values[t])
            bounds.append(F(0))
            continue
        start = t - t % g
        block = keys[start:min(start + g, n)]
        key, value, logit_bound, worst = [], [], F(0), F(0)
        for j in range(7):
            y, radius = cell(keys[t][j], [row[j] for row in block])
            logit_bound += radius * abs(q[j])
            key.append(y)
            first = j - j % g
            y, radius = cell(values[t][j], values[t][first:first + g])
            worst = max(worst, radius)
            value.append(y)
        bounds.append(logit_bound)
        output_bound += alpha[t] * worst
        k.append(key)
        v.append(value)
    delta = diff(product(k, q), product(keys, q))
    output = product(zip(*v), alpha)
    error = max(map(abs, diff(output, product(zip(*values), alpha))))
    require(all(abs(x) <= limit for x, limit in zip(delta, bounds)), 'logit bound')
    require(all(x == 0 for x in delta[n:]), 'residual logit')
    require(error <= output_bound, 'convex combination')
    return dict(group=g, residual=r, keys=k, values=v, logit_change=delta,
                logit_bounds=bounds, output=output, output_error=error, output_bound=output_bound)


GROUPS = (1, 2, 3, 4, 5, 8, 16)


def windows():
    keys = [[F((t**2 + (7 + 3 * t) * j) % 29 - 14, 4) for j in range(7)]
            for t in range(8)]
    values = [[F(((5 + 2 * j) * t + j**2) % 23 - 11, 8) for j in range(7)]
              for t in range(8)]
    q = [F(i, 5) for i in range(-3, 4)]
    alpha = [F(i, sum(range(9))) for i in range(1, 9)]
    require(sum(alpha) == 1 and min(alpha) > 0, 'attention weights')
    cases = [trial(keys, values, q, alpha, g, r) for g in GROUPS for r in range(9)]
    require(any(x['output_error'] > 0 for x in cases), 'vacuous value test')
    require(any(any(x['logit_change']) for x in cases), 'vacuous logit test')
    return dict(keys=keys, values=values, query=q, weights=alpha, trials=cases)


def storage(t, d, g, r):
    n = t - r
    payload = 8 * n * len(range(0, d, 4)) + 16 * r * d
    key_bits = payload + 32 * len(range(0, n, g)) * d
    value_bits = payload + 32 * len(range(0, d, g)) * n
    bits = F(key_bits + value_bits, 2 * t * d)
    base = F(2 * g + 32, g)
    aligned = base + F(r, t) * (16 - base)
    require(bits >= aligned, 'under-counted storage')
    if d % 4 == d % g == n % g == 0:
        require(bits == aligned, 'aligned storage')
        require((bits < 16) == (g >= 3 and r < t), 'break-even')
        require((bits <= 4) == ((14 * g - 32) * r <= (2 * g - 32) * t),
                'fourfold crossover')
    return dict(group=g, residual=r, tokens=t, width=d, key_bytes=key_bits // 8,
                value_bytes=value_bits // 8, bytes_per_element=bits / 8,
                compression=16 / bits, full_group_bits=base)


def verify(path):
    data = json.loads(path.read_text(encoding='ascii'), object_pairs_hook=unique,
                      parse_float=reject_number, parse_constant=reject_number)
    require(type(data) is dict and set(data) == {'geometry', 'separation', 'sharp',
                                                 'window', 'storage'}, 'sections')
    check(data['geometry'], geometry(), 'geometry')
    magnitudes = [F(x) for x in (12, F(37, 3), 16, 48, 127, 1024, 2**32, 2**96)]
    check(data['separation'], [separation(m) for m in magnitudes], 'separation')
    check(data['sharp'], [sharp(a) for a in (F(1, 9), F(1), F(7, 3), F(2**64))], 'sharp')
    sizes = [storage(1664, 512, 2**p, r) for p in range(8) for r in (0, 128, 256, 1664)]
    sizes += [storage(8, 7, g, r) for g in GROUPS for r in range(9)]
    check(data['storage'], sizes, 'storage')
    check(data['window'], windows(), 'window')


if __name__ == '__main__':
    if len(sys.argv) > 2:
        sys.exit('usage: verify.py [input]')
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent / 'data/cache.json'
    try:
        verify(path)
    except (ValueError, OSError, RecursionError) as exc:
        sys.exit(f'cache verification failed: {exc}')
    print('Verified 117 grid probes, 8 reversals, 4 sharp pairs, 63 windows, 95 sizes')
