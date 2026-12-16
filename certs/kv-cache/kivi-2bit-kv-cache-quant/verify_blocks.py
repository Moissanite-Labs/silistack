"""Check the complete packed stream independently using integer cell intervals."""

import hashlib
import struct
import sys
from itertools import accumulate
from pathlib import Path


def expected_shape(index):
    if index < 32:
        return 64, 128, 32
    if index < 35:
        return 128, 512, 32
    if index < 163:
        k = index - 35
        return k + 1, 1 + (53 * k) % 128, 128 - k
    k = index - 163
    lengths = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33)
    groups = (1, 2, 3, 4, 7, 8, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128)
    return lengths[k % 14], 1 + k % 65, groups[k % 17]


def words(source, count):
    return struct.unpack(f'<{count}i', source.read(4 * count))


def unpack(source, t, d):
    stride = (d + 3) // 4
    raw = source.read(stride * t)
    if len(raw) != stride * t:
        raise ValueError('truncated codes')
    result = []
    for start in range(0, len(raw), stride):
        row = int.from_bytes(raw[start:start + stride], 'little')
        if (row >> (2 * d)) + 1 != 1 << (8 * stride - 2 * d):
            raise ValueError('bad padding')
        result.append([(row >> (2 * j)) & 3 for j in range(d)])
    return result


def extrema(raw, width, g, offsets, scales, transpose):
    """Prove that the metadata reaches both extrema of each raw group."""
    rows = len(raw) // width
    groups = (width + g - 1) // g
    for row in range(rows):
        vector = raw[row * width:(row + 1) * width]
        for group in range(groups):
            xs = vector[group * g:(group + 1) * g]
            idx = group * rows + row if transpose else row * groups + group
            if (offsets[idx] != 3 * min(xs) or
                    offsets[idx] + 3 * scales[idx] != 3 * max(xs)):
                raise ValueError('incorrect group extrema')


def in_cell(x, decoded, step, code):
    # The lower midpoint belongs to this code and the upper one to the next.
    if step == 0:
        return code == 0 and 3 * x == decoded
    return -step <= 2 * (3 * x - decoded) < step


def verify_block(source, index):
    t, d, g = words(source, 3)
    if (t, d, g) != expected_shape(index):
        raise ValueError('incorrect shape')
    q, weights = words(source, d), words(source, t)
    nk = d * ((t + g - 1) // g)
    nv = (d + g - 1) // g
    kz, ks = words(source, nk), words(source, nk)
    vz, vs = words(source, t * nv), words(source, t * nv)
    keys, values = unpack(source, t, d), unpack(source, t, d)

    if index in (32, 33):
        sign = 1 if index == 32 else -1
        if (q != (127 * sign,) * d or weights != (0,) * (t - 1) + (65536,) or
                kz != (4096,) * nk or ks != kz or vz != (4096 * sign,) * (t * nv) or
                vs != (4096 if sign == 1 else 0,) * (t * nv) or
                keys != [[3] * d] * t or values != keys):
            raise ValueError('incorrect extreme case')
        raw = None
    else:
        split = d + 2 * (t - 1)
        stream = hashlib.shake_256(index.to_bytes(4, 'little')).digest(split + 2 * t * d)
        cuts = sorted(x for x, in struct.iter_unpack('<H', stream[d:split]))
        if (q != tuple(x % 255 - 127 for x in stream[:d]) or
                list(accumulate(weights)) != cuts + [65536]):
            raise ValueError('incorrect query or weights')
        raw = memoryview(stream)[split:].cast('b')
        extrema(raw[:t * d], t, g, kz, ks, True)
        extrema(raw[t * d:], d, g, vz, vs, False)

    logits, outputs = [0] * t, [0] * d
    for i in range(t):
        for j in range(d):
            a, b = (i // g) * d + j, i * nv + j // g
            k = kz[a] + keys[i][j] * ks[a]
            v = vz[b] + values[i][j] * vs[b]
            if raw is not None:
                if not in_cell(raw[j * t + i], k, ks[a], keys[i][j]):
                    raise ValueError('incorrect key code')
                if not in_cell(raw[(t + i) * d + j], v, vs[b], values[i][j]):
                    raise ValueError('incorrect value code')
            logits[i] += q[j] * k
            outputs[j] += weights[i] * v
    if words(source, t) != tuple(logits):
        raise ValueError('incorrect logits')
    if words(source, d) != tuple(outputs):
        raise ValueError('incorrect weighted outputs')
    return t + d


def verify(path):
    with path.open('rb') as source:
        if words(source, 1) != (4096,):
            raise ValueError('incorrect block count')
        count = 0
        for index in range(4096):
            try:
                count += verify_block(source, index)
            except (ValueError, struct.error) as error:
                raise ValueError(f'block {index}: {error}') from error
        if source.read(1):
            raise ValueError('trailing bytes')
    print(f'verified 4096 packed blocks and {count} result words')


if __name__ == '__main__':
    if len(sys.argv) > 2:
        raise SystemExit('usage: verify_blocks.py [input]')
    try:
        verify(Path(sys.argv[1]) if len(sys.argv) == 2
               else Path(__file__).resolve().parent / 'build' / 'blocks.bin')
    except (ValueError, OSError, struct.error) as error:
        raise SystemExit(f'block verification failed: {error}') from error
