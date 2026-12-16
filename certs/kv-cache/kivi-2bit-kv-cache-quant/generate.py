"""Construct the cache certificates with rational arithmetic."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def grid(xs):
    z = min(xs)
    return z, F(max(xs) - z, 3)


def encode(x, z, step):
    if not step:
        return 0
    y = (x - z) / step + F(1, 2)
    return min(3, max(0, y.numerator // y.denominator))


def geometry(lo, hi):
    z, s = grid([lo, hi])
    probes = []
    # Include exterior saturation and both sides of all three decision cuts.
    for i in (-8, *range(-1, 26), 32) if s else (0,):
        x = z + i * s / 8
        code = encode(x, z, s)
        decoded = z + code * s
        probes.append([x, code, decoded, abs(decoded - x)])
    return dict(low=lo, high=hi, step=s, radius=s / 2, probes=probes)


def quantise(xs, size):
    decoded, radii = [], []
    for start in range(0, len(xs), size):
        group = xs[start:start + size]
        z, step = grid(group)
        for x in group:
            decoded.append(z + step * encode(x, z, step))
            radii.append(step / 2)
    return decoded, radii


def transpose(rows):
    return [list(col) for col in zip(*rows, strict=True)]


def rows(matrix, size):
    return tuple(map(list, zip(*(quantise(row, size) for row in matrix))))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def linear(matrix, vector):
    return [dot(row, vector) for row in matrix]


def distance(x, y):
    return max(abs(a - b) for a, b in zip(x, y, strict=True))


def separation(m):
    k = [[m, -m, F(a), F(b)] for a, b in ((4, -1), (1, 1), (2, -1), (3, -1))]
    v = transpose(k)
    token, _ = rows(k, 4)
    channel, _ = rows(v, 4)
    channel = transpose(channel)
    q = [F(1)] * 4
    alpha = [F(i, 5) for i in (1, 1, 2, 1)]
    scores = [linear(mat, q) for mat in (k, channel, token)]
    # V is the transpose of K. The same three matrices thus give V^T alpha.
    outputs = [linear(mat, alpha) for mat in (k, channel, token)]
    return dict(m=m, keys=k, per_channel=channel, per_token=token,
                query=q, weights=alpha, logits=scores,
                winners=[xs.index(max(xs)) for xs in scores],
                key_error=max(map(distance, token, k)), outputs=outputs,
                value_error=distance(outputs[0], outputs[2]),
                value_bound=dot(alpha, [grid(row)[1] / 2 for row in v]))


def sharp(scale):
    # Each column of K and each row of V has its middle entry at a tie.
    v = [[z, z + s / 2, z + 3 * s]
         for z, s in ((-scale, scale), (F(2), 2 * scale), (F(-3, 2), 5 * scale))]
    decoded, radii = rows(v, 3)
    q = [F(2), F(1, 3), F(5, 7)]
    alpha = [F(1, 6), F(1, 3), F(1, 2)]
    errors = [[a - b for a, b in zip(vh, vr)] for vh, vr in zip(decoded, v)]
    return dict(scale=scale, values=v, reconstructed=decoded, query=q, weights=alpha,
                logit_change=linear(transpose(errors), q),
                logit_bound=dot(q, transpose(radii)[1]),
                output_change=linear(transpose(errors), alpha),
                output_bound=dot(alpha, transpose(radii)[1]))


def window_example():
    # Small dyadic inputs are exactly representable in the residual store.
    keys = [[F((t * t + 7 * j + 3 * t * j) % 29 - 14, 4) for j in range(7)]
            for t in range(8)]
    values = [[F((5 * t + j * j + 2 * t * j) % 23 - 11, 8) for j in range(7)]
              for t in range(8)]
    q = [F(j - 3, 5) for j in range(7)]
    alpha = [F(t, 36) for t in range(1, 9)]
    trials = []
    for g in (1, 2, 3, 4, 5, 8, 16):
        for r in range(9):
            n = len(keys) - r
            cols, kr = rows(transpose(keys[:n]), g) if n else ([], [])
            k = transpose(cols) + keys[n:]
            v, vr = rows(values[:n], g) if n else ([], [])
            v += values[n:]
            delta = [a - b for a, b in zip(linear(k, q), linear(keys, q))]
            bounds = linear(transpose(kr), list(map(abs, q))) + [F(0)] * r
            output = linear(transpose(v), alpha)
            error = distance(output, linear(transpose(values), alpha))
            bound = dot(alpha[:n], [max(row) for row in vr])
            trials.append(dict(group=g, residual=r, keys=k, values=v,
                               logit_change=delta, logit_bounds=bounds,
                               output=output, output_error=error, output_bound=F(bound)))
    return dict(keys=keys, values=values, query=q, weights=alpha, trials=trials)


def storage(g, r, t, d):
    n = t - r
    common = n * ((d + 3) // 4) + 2 * r * d
    kb = common + 4 * d * ((n + g - 1) // g)
    vb = common + 4 * n * ((d + g - 1) // g)
    return dict(group=g, residual=r, tokens=t, width=d, key_bytes=kb, value_bytes=vb,
                bytes_per_element=F(kb + vb, 2 * t * d), compression=F(4 * t * d, kb + vb),
                full_group_bits=2 + F(32, g))


def certificate():
    sizes = [storage(g, r, 1664, 512)
             for g in (1, 2, 4, 8, 16, 32, 64, 128)
             for r in (0, 128, 256, 1664)]
    sizes.extend(storage(g, r, 8, 7)
                 for g in (1, 2, 3, 4, 5, 8, 16) for r in range(9))
    return dict(
        geometry=[geometry(F(lo), F(hi)) for lo, hi in (
            (0, 1), (-5, 4), (F(-7, 11), F(13, 17)), (F(1, 1 << 80), 1 << 60), (-3, -3))],
        separation=[separation(F(m)) for m in (12, F(37, 3), 16, 48, 127, 1024, 1 << 32, 1 << 96)],
        sharp=[sharp(s) for s in (F(1, 9), F(1), F(7, 3), F(1 << 64))],
        window=window_example(), storage=sizes)


def main():
    data = (json.dumps(certificate(), default=str, indent=2, sort_keys=True) + '\n').encode()
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_bytes(data)
    elif len(sys.argv) == 1:
        if data != (Path(__file__).parent / 'data' / 'cache.json').read_bytes():
            raise SystemExit('cache certificate differs from regeneration')
    else:
        raise SystemExit('usage: generate.py [output]')
    print(f'cache certificate: {len(data)} bytes')


if __name__ == '__main__':
    main()
