"""Integer certificates. Python uses packed, biased states and exact integers."""

from struct import Struct
from time import monotonic_ns


def _stream(length, dim, seed):
    if (length not in (256, 1024, 4096, 16384) or dim not in (64, 128)
            or not 0 <= seed <= 255):
        raise ValueError("kernel shape")
    last = [0] * dim
    pattern = (1, 2, 1, 3, 2, 1, 1, 2)
    for t in range(length):
        shift = pattern[(seed + t + t // 8) % 8]
        base = (t + 1) * 257 + seed * 7919
        stride = 3 * (t + 1) + 641
        words = range(base + stride, base + (dim + 1) * stride, stride)
        current = [((z ^ (z >> 7) ^ (z >> 15)) % 256 - 128) * 16 for z in words]
        yield shift, [h - (u >> shift) for u, h in zip(last, current)]
        last = current


def _checksum(value, row):
    for x in row:
        value = ((value ^ (x & 0xffffffff)) * 1099511628211) & 0xffffffffffffffff
    return value


def _chunks(width, records, carry, projection):
    """Chunk transition and causal attention checked at each row."""
    for start in range(0, len(records), width):
        p, local, columns = 0, 0, []
        for shift, b, h, dot, y, sign in records[start:start + width]:
            p += shift
            local += b << p
            if local + carry != h << p:
                raise ValueError("integer chunk state")
            columns.append(dot << p)
            if sign * (sum(columns) + projection) != y << p:
                raise ValueError("integer chunk projection")
        if p != 13 * (width // 8):
            raise ValueError("chunk exponent")
        carry = (local + carry) >> p
        projection = (sum(columns) + projection) >> p
    return carry, projection


def _tree(records, entering):
    """Independent Brent-Kung prefix network for 64 packed affine maps."""
    def join(left, right):
        p, u = left
        q, v = right
        return p + q, u + (v << p)

    tree = [(s, b << s) for s, b, *_ in records]
    span = 1
    while span < len(tree):
        for i in range(2 * span - 1, len(tree), 2 * span):
            tree[i] = join(tree[i - span], tree[i])
        span *= 2
    span //= 4
    while span:
        for i in range(3 * span - 1, len(tree), 2 * span):
            tree[i] = join(tree[i - span], tree[i])
        span //= 2
    for (p, numerator), record in zip(tree, records):
        if entering + numerator != record[2] << p:
            raise ValueError("integer tree mismatch")
    return (entering + numerator) >> p


def kernel(length, dim, seed):
    """Return the word checksum after exact recurrence and SSD checks."""
    source = _stream(length, dim, seed)
    if dim not in (64, 128):
        raise ValueError("kernel shape")
    # Translating each state by 8192 makes states and updates positive.
    # Each 128-bit lane has room for 104 shift bits plus 14 state bits.
    layout = Struct("<" + "I12x" * dim)

    def pack(row):
        return int.from_bytes(layout.pack(*row), "little")

    previous = [0] * dim
    checksum = 14695981039346656037
    initial = pack([8192] * dim)
    prefix = initial
    boundaries = {16: (initial, 0), 64: (initial, 0)}
    # C_t is a sign times a fixed vector. Linearity lets all attention
    # columns use a single dot product per input token.
    weights = [(-1 if d % 2 else 1) * (1 + d // 2 % 2) for d in range(dim)]
    records = []
    for t, (s, row) in enumerate(source):
        if s not in (1, 2, 3) or min(row) < -3072 or max(row) > 3072:
            raise ValueError("integer kernel input")
        if any(u % (1 << s) for u in previous):
            raise ValueError("inexact dyadic shift")
        state = [(u >> s) + b for u, b in zip(previous, row)]
        if min(state) < -2048 or max(state) > 2048:
            raise ValueError("integer kernel state")
        checksum = _checksum(checksum, state)
        sign = (-1) ** ((t + seed) % 2)
        offset = 8192 - (8192 >> s)
        biased = pack([offset + b for b in row])
        result = pack([8192 + h for h in state])
        dot = sum(w * b for w, b in zip(weights, row))
        y = sign * sum(w * h for w, h in zip(weights, state))
        records.append((s, biased, result, dot, y, sign))
        previous = state
        if len(records) == 64:
            prefix = _tree(records, prefix)
            for width, boundary in boundaries.items():
                boundaries[width] = _chunks(width, records, *boundary)
            if boundaries[16] != boundaries[64] or prefix != boundaries[64][0]:
                raise ValueError("integer chunk boundary")
            records.clear()
    return checksum


def _blocked_scan(shifts, rows, out):
    """Balanced eight-token prefix with the same logical work as the C path."""
    zero = [0] * len(rows[0])
    for t in range(0, len(rows), 8):
        p = 0
        powers = []
        for s in shifts[t:t + 8]:
            p += s
            powers.append(p)
        p0, p1, p2, p3, p4, p5, p6, p7 = powers
        h0, h1, h2, h3, h4, h5, h6, h7 = out[t:t + 8]
        carry = out[t - 1] if t else zero
        for d, values in enumerate(zip(*rows[t:t + 8])):
            b0, b1, b2, b3, b4, b5, b6, b7 = values
            x0, x2, x4, x6 = b0 << p0, b2 << p2, b4 << p4, b6 << p6
            x1, x3 = x0 + (b1 << p1), x2 + (b3 << p3)
            x5, x7 = x4 + (b5 << p5), x6 + (b7 << p7)
            x3 += x1
            x7 += x5 + x3
            x5 += x3
            start = carry[d]
            h0[d], h1[d] = (start + x0) >> p0, (start + x1) >> p1
            h2[d], h3[d] = (start + x1 + x2) >> p2, (start + x3) >> p3
            h4[d], h5[d] = (start + x3 + x4) >> p4, (start + x5) >> p5
            h6[d], h7[d] = (start + x5 + x6) >> p6, (start + x7) >> p7


def kernel_bench(length, dim, seed):
    expected = kernel(length, dim, seed)
    shifts, rows = zip(*_stream(length, dim, seed))
    out = [[0] * dim for _ in rows]
    samples = []
    for trial in range(6):
        start = monotonic_ns()
        _blocked_scan(shifts, rows, out)
        ns = monotonic_ns() - start
        checksum = 14695981039346656037
        for row in out:
            checksum = _checksum(checksum, row)
        if checksum != expected or ns <= 0:
            raise ValueError("invalid timing run")
        if trial:
            samples.append(ns)
    print("python", length, dim, expected, *samples)
