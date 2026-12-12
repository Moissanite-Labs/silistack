"""Generate packed kernel inputs and integer numerators from unpacked matrices.

The raw matrices and queries are integral. Store 3z and 3s so the dequantised
integers represent thirds. Weights are non-negative multiples of 1/65536.
Divide the logit words by 3 and the output words by 3*65536 for exact results.
"""

import hashlib
import struct
import sys
from itertools import chain
from pathlib import Path


def shapes():
    for _ in range(32):
        yield 64, 128, 32
    for _ in range(3):
        yield 128, 512, 32
    # Sweep all token counts and group sizes, including short final groups.
    for i in range(128):
        yield i + 1, 1 + 53 * i % 128, 128 - i
    lengths = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33)
    groups = (1, 2, 3, 4, 7, 8, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128)
    for i in range(4096 - 35 - 128):
        yield lengths[i % len(lengths)], 1 + i % 65, groups[i % len(groups)]


def quantise(row, group):
    """Quantise each group independently, breaking midpoint ties upwards."""
    offsets, scales, codes, decoded = [], [], [], []
    for start in range(0, len(row), group):
        xs = row[start:start + group]
        lo = min(xs)
        span = max(xs) - lo
        offsets.append(3 * lo)
        scales.append(span)
        if span:
            bins = [(6 * (x - lo) + span) // (2 * span) for x in xs]
        else:
            bins = [0] * len(xs)
        codes.extend(bins)
        decoded.extend(3 * lo + span * code for code in bins)
    return offsets, scales, codes, decoded


def matrix(raw, width, group):
    rows = (raw[i:i + width] for i in range(0, len(raw), width))
    return zip(*(quantise(row, group) for row in rows))


def extremes(rows, width, group, sign):
    """Exercise the full kernel contract, including metadata outside the raw set."""
    n = (width + group - 1) // group
    z = sign * 4096
    s = 4096 if sign > 0 else 0
    return ([[z] * n] * rows, [[s] * n] * rows,
            [[3] * width] * rows, [[z + 3 * s] * width] * rows)


def packed(rows):
    """Start each row in a fresh byte. Set every unused high bit to one."""
    data = bytearray()
    for row in rows:
        lanes = tuple(row) + (3, 3, 3)
        for j in range(0, len(row), 4):
            data.append(lanes[j] | lanes[j + 1] << 2 |
                        lanes[j + 2] << 4 | lanes[j + 3] << 6)
    return data


def words(xs):
    return struct.pack(f'<{len(xs)}i', *xs)


def dot(xs, ys):
    return sum(x * y for x, y in zip(xs, ys, strict=True))


def block(index, t, d, g):
    if not (1 <= t <= 128 and 1 <= d <= 512 and 1 <= g <= 128):
        raise ValueError('shape outside the kernel contract')
    if index in (32, 33):
        sign = 1 if index == 32 else -1
        q = [127 * sign] * d
        weights = [0] * (t - 1) + [65536]
        kz, ks, kc, keys = extremes(d, t, g, 1)
        vz, vs, vc, values = extremes(t, d, g, sign)
    else:
        # Deterministic octets with signed matrix entries, no sampling library.
        stream = hashlib.shake_256(struct.pack('<I', index)).digest(
            d + 2 * (t - 1) + 2 * t * d)
        q = [b % 255 - 127 for b in stream[:d]]
        cuts = sorted(struct.unpack_from(f'<{t - 1}H', stream, d))
        weights = [b - a for a, b in zip([0] + cuts, cuts + [65536])]
        raw = memoryview(stream)[-2 * t * d:].cast('b')
        # Generate keys column by column, values row by row.
        kz, ks, kc, keys = matrix(raw[:t * d], t, g)
        vz, vs, vc, values = matrix(raw[t * d:], d, g)

    if max(map(abs, q)) > 127 or min(weights) < 0 or sum(weights) != 65536:
        raise ValueError('query or weights outside the kernel contract')
    if (any(abs(x) > 4096 for x in chain.from_iterable(kz + vz)) or
            any(not 0 <= x <= 4096 for x in chain.from_iterable(ks + vs))):
        raise ValueError('metadata outside the kernel contract')

    # Compute both answers before transposing metadata or packing any codes.
    logits = [dot(q, row) for row in zip(*keys)]
    outputs = [dot(weights, col) for col in zip(*values)]
    data = bytearray(struct.pack('<III', t, d, g))
    data.extend(words(q))
    data.extend(words(weights))
    for rows in (zip(*kz), zip(*ks), vz, vs):
        data.extend(words(tuple(chain.from_iterable(rows))))
    data.extend(packed(zip(*kc)))
    data.extend(packed(vc))
    data.extend(words(logits))
    data.extend(words(outputs))
    return data


def main(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = list(shapes())
    digest = hashlib.sha256()
    results = 0
    with path.open('wb') as target:
        header = struct.pack('<I', len(cases))
        target.write(header)
        digest.update(header)
        for index, (t, d, g) in enumerate(cases):
            data = block(index, t, d, g)
            target.write(data)
            digest.update(data)
            results += t + d
    print(f'{len(cases)} blocks, {results} result words, SHA-256 {digest.hexdigest()}')


if __name__ == '__main__':
    if len(sys.argv) > 2:
        raise SystemExit('usage: blocks.py [output]')
    main(Path(sys.argv[1]) if len(sys.argv) == 2
         else Path(__file__).resolve().parent / 'build' / 'blocks.bin')
