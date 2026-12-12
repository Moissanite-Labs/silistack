"""Rational affine scans and structured state-space duality."""

from fractions import Fraction as F


def _rational(x):
    if type(x) not in (int, F):
        raise ValueError("expected an exact scalar")
    return F(x)


def _vector(v, n):
    if not isinstance(v, (tuple, list)) or len(v) != n:
        raise ValueError("wrong vector length")
    return tuple(_rational(x) for x in v)


def _matrix(a, n):
    if not isinstance(a, (tuple, list)) or len(a) != n:
        raise ValueError("wrong matrix height")
    return tuple(_vector(row, n) for row in a)


def _eye(n, scale=1):
    return tuple(tuple(F(scale if i == j else 0) for j in range(n)) for i in range(n))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _mv(a, v):
    return tuple(_dot(row, v) for row in a)


def _mm(a, b):
    columns = tuple(zip(*b, strict=True))
    return tuple(_mv(columns, row) for row in a)


def _plus(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _scale(a, v):
    return tuple(a * x for x in v)


def _apply(event, v):
    a, b = event
    return _plus(_mv(a, v) if isinstance(a, tuple) else _scale(a, v), b)


def _compose(later, earlier):
    a, _ = later
    b, v = earlier
    return (_mm(a, b) if isinstance(a, tuple) else a * b, _apply(later, v))


def _tree(events):
    """Kogge–Stone. Each round reads only the preceding round."""
    layer = list(events)
    stride = 1
    while stride < len(layer):
        layer = layer[:stride] + [
            _compose(layer[t], layer[t - stride]) for t in range(stride, len(layer))
        ]
        stride *= 2
    return layer


def _chunk_prefixes(events, identity, widths):
    if any(type(w) is not int or w <= 0 for w in widths) or sum(widths) != len(events):
        raise ValueError("invalid partition")
    blocks = []
    start = 0
    for width in widths:
        local = []
        partial = identity
        for event in events[start:start + width]:
            partial = _compose(event, partial)
            local.append(partial)
        start += width
        blocks.append(local)
    carries = [identity] + _tree([local[-1] for local in blocks])[:-1]
    return [
        _compose(prefix, carry)
        for local, carry in zip(blocks, carries, strict=True)
        for prefix in local
    ]


def check_affine(events, initial, partitions):
    """Check one nonempty sequence and one or more lists of positive widths."""
    n = len(initial)
    if not events or not n or not partitions:
        raise ValueError("empty affine problem")
    initial = _vector(initial, n)
    state = initial
    dense = isinstance(events[0][0], (tuple, list))
    events = [
        (_matrix(a, n) if dense else _rational(a), _vector(b, n))
        for a, b in events
    ]
    identity = (_eye(n) if dense else F(1), (F(0),) * n)
    history = []
    for e in events:
        if _compose(e, identity) != e or _compose(identity, e) != e:
            raise ValueError("affine identity")
        state = _apply(e, state)
        history.append(state)
    for a, b, c in zip(events, events[1:], events[2:]):
        if _compose(_compose(c, b), a) != _compose(c, _compose(b, a)):
            raise ValueError("affine associativity")
    prefixes = _tree(events)
    if [_apply(p, initial) for p in prefixes] != history:
        raise ValueError("tree recurrence mismatch")
    for widths in partitions:
        if _chunk_prefixes(events, identity, widths) != prefixes:
            raise ValueError("chunk composition mismatch")
    return history


def affine(length, dense, block, seed):
    """Replay the scalar or dense fixture with fixed and irregular partitions."""
    sizes = (3, 4, 7, 8, 16)
    if (any(type(v) is not int for v in (length, dense, block, seed))
            or length not in (8, 16, 32, 64) or dense not in (0, 1)
            or block not in sizes or not 0 <= seed <= 10000):
        raise ValueError("invalid affine parameters")
    matrices = (
        ((1, 1), (-1, 1)),
        ((1, -1), (-1, -1)),
        ((1, 1), (1, -1)),
    )
    gates = (F(1, 2), F(-2, 3), F(0), F(1), F(1, 3), F(-1, 2), F(3, 2))
    events = []
    for q in range(seed, seed + length):
        if dense:
            a = tuple(_scale(F(1, 2), row) for row in matrices[q % 3])
        else:
            a = gates[q % len(gates)]
        b = (F(7 * q % 17 - 8, 3), F((3 * q + 5) % 19 - 9, 5))
        events.append((a, b))
    if dense and all(_mm(a, b) == _mm(b, a) for (a, _), (b, _) in zip(events, events[1:])):
        raise ValueError("dense fixture lost noncommutativity")
    fixed = [min(block, length - i) for i in range(0, length, block)]
    mixed = [1]
    k = sizes.index(block)
    while sum(mixed) < length:
        mixed.append(min(sizes[k], length - sum(mixed)))
        k = (k + 1) % len(sizes)
    states = check_affine(events, (F(2, 3), F(-1, 7)), [fixed, mixed])
    return sum(t * (v[0] + 2 * v[1]) for t, v in enumerate(states, 1))


def _causal(decay, inputs, outputs):
    # A separate reverse product per row, with the diagonal's empty product.
    rows = []
    for i, c in enumerate(outputs):
        row = [F(0)] * len(decay)
        product = F(1)
        for j in range(i, -1, -1):
            row[j] = product * _dot(c, inputs[j])
            product *= decay[j]
        rows.append(tuple(row))
    return tuple(rows)


def _chunk_ssd(decay, inputs, outputs, x, width):
    starts = range(0, len(x), width)
    summaries = []
    intra = []
    for start in starts:
        sl = slice(start, start + width)
        local = _causal(decay[sl], inputs[sl], outputs[sl])
        intra.extend(_mv(local, x[sl]))
        # The last state of this block as an affine function of its first carry.
        total = (F(0),) * len(inputs[0])
        product = F(1)
        for j in reversed(range(start, start + width)):
            total = _plus(total, _scale(product * x[j], inputs[j]))
            product *= decay[j]
        summaries.append((product, total))
    carries = [(F(0),) * len(inputs[0])] + [v for _, v in _tree(summaries)[:-1]]
    result = []
    for start, carry in zip(starts, carries, strict=True):
        product = F(1)
        for t in range(start, start + width):
            product *= decay[t]
            result.append(intra[t] + product * _dot(outputs[t], carry))
    return tuple(result)


def _check_basis(decay, inputs, outputs, reference, change, inverse):
    n = len(change)
    eye = _eye(n)
    if _mm(change, inverse) != eye or _mm(inverse, change) != eye:
        raise ValueError("invalid basis inverse")
    transformed = []
    for a in decay:
        conjugate = _mm(change, _mm(_eye(n, a), inverse))
        if conjugate != _eye(n, a):
            raise ValueError("basis conjugation")
        transformed.append(conjugate[0][0])
    b = [_mv(change, v) for v in inputs]
    c = [_mv(tuple(zip(*inverse, strict=True)), v) for v in outputs]
    if _causal(transformed, b, c) != reference:
        raise ValueError("basis changed the causal map")


def check_ssd(decay, inputs, outputs, x, width, bases=()):
    """Check SSD and optional (change, inverse) pairs on zero initial state."""
    length = len(decay)
    if (not length or type(width) is not int or width <= 0 or length % width
            or not len(inputs) == len(outputs) == len(x) == length or not inputs[0]):
        raise ValueError("invalid SSD shape")
    n = len(inputs[0])
    decay = tuple(map(_rational, decay))
    if any(not 0 < a < 1 for a in decay):
        raise ValueError("decay outside (0,1)")
    inputs = [_vector(b, n) for b in inputs]
    outputs = [_vector(c, n) for c in outputs]
    x = _vector(x, length)

    matrix = _causal(decay, inputs, outputs)
    y = _mv(matrix, x)
    h = (F(0),) * n
    for t in range(length):
        h = _plus(_scale(decay[t], h), _scale(x[t], inputs[t]))
        if _dot(outputs[t], h) != y[t]:
            raise ValueError("SSD recurrence mismatch")
    if _chunk_ssd(decay, inputs, outputs, x, width) != y:
        raise ValueError("SSD boundary mismatch")
    for change, inverse in bases:
        _check_basis(decay, inputs, outputs, matrix, _matrix(change, n), _matrix(inverse, n))
    return y


def ssd(length, chunk, seed):
    if (any(type(v) is not int for v in (length, chunk, seed))
            or length not in (8, 16, 32, 64) or not 0 <= seed <= 10000):
        raise ValueError("invalid SSD parameters")
    q = range(seed, seed + length)
    decay = [(F(1, 2), F(2, 3), F(1, 3))[i % 3] for i in q]
    b = [(F((7 * i + 1) % 13 - 6, 2), F((5 * i + 2) % 11 - 5, 3)) for i in q]
    c = [(F((3 * i + 2) % 7 - 3, 5), F((i + 6) % 13 - 6, 2)) for i in q]
    x = [F((11 * i + 4) % 17 - 8, 7) for i in q]

    rotation = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
    shear_scale = ((2, 1), (-1, 1))
    bases = [
        (rotation, tuple(zip(*rotation, strict=True))),
        (shear_scale, ((F(1, 3), F(-1, 3)), (F(1, 3), F(2, 3)))),
    ]
    if _mm(shear_scale, tuple(zip(*shear_scale, strict=True))) == _eye(2):
        raise ValueError("expected a nonorthogonal change of basis")
    if seed == 17:
        # The decay mask alone has rank-one off-diagonal blocks. M can have rank two.
        m = _causal(decay[:4], b[:4], c[:4])
        if m[2][0] * m[3][1] - m[2][1] * m[3][0] != F(17, 45):
            raise ValueError("SSD rank witness")
    y = check_ssd(decay, b, c, x, chunk, bases)
    return sum(t * value for t, value in enumerate(y, 1))
