"""Exact attention over positive rational weights and formal exponential sums."""
from fractions import Fraction as Q
from functools import reduce
from itertools import cycle

TILES = (1, 2, 3, 4, 7, 8, 16, 32)


def partitions(n):
    for b in (*TILES, n):
        yield tuple(min(b, n - i) for i in range(0, n, b))
    for pattern in ((1, 5, 2, 9), (7, 3, 1)):
        left, blocks = n, []
        for b in cycle(pattern):
            blocks.append(min(b, left))
            left -= blocks[-1]
            if not left:
                break
        yield tuple(blocks)


def _merge(a, b):
    # Each state carries the gauge (absolute weight) at its maximum.
    m, wa, la, ua = a
    n, wb, lb, ub = b
    w = max(wa, wb)
    x, y = wa / w, wb / w
    if not (0 < x <= 1 and 0 < y <= 1):
        raise ValueError("rescale outside unit interval")
    return (max(m, n), w, x * la + y * lb,
            tuple(x * u + y * v for u, v in zip(ua, ub, strict=True)))


def _reduce(leaves, blocks, merge, right):
    chunks, start = [], 0
    for size in blocks:
        if type(size) is not int or size <= 0 or start + size > len(leaves):
            raise ValueError("invalid block partition")
        chunks.append(reduce(merge, leaves[start:start + size]))
        start += size
    if start != len(leaves):
        raise ValueError("incomplete block partition")
    if right:
        return reduce(lambda b, a: merge(a, b), reversed(chunks))
    return reduce(merge, chunks)


def _rational(x):
    if type(x) not in (int, Q):
        raise ValueError("expected int or Fraction")
    return Q(x)


def _inputs(scores, weights, values):
    s = tuple(map(_rational, scores))
    w = tuple(map(_rational, weights))
    v = tuple(tuple(map(_rational, row)) for row in values)
    if not (s and len(s) == len(w) == len(v) and v[0] and min(w) > 0
            and all(len(row) == len(v[0]) for row in v)):
        raise ValueError("invalid row")
    order = sorted(zip(s, w))
    for (a, x), (b, y) in zip(order, order[1:]):
        if (a == b and x != y) or x > y:
            raise ValueError("inconsistent score gauge")
    return s, w, v


def online(scores, weights, values, blocks, *, right=False):
    """Return exact normalized output for any ordered positive weight table."""
    s, w, v = _inputs(scores, weights, values)
    leaves = [(a, b, Q(1), row) for a, b, row in zip(s, w, v)]
    _, _, mass, sums = _reduce(leaves, blocks, _merge, right)
    return tuple(x / mass for x in sums)


def _reference(weights, values):
    return tuple(sum(w * x for w, x in zip(weights, col)) / sum(weights)
                 for col in zip(*values))


def _check_row(scores, weights, values, shift):
    s, w, v = _inputs(scores, weights, values)
    leaves = [(a, b, Q(1), row) for a, b, row in zip(s, w, v)]
    top = max(w)
    mass = sum(w) / top
    ref = _reference(w, v)
    expected = max(s), top, mass, tuple(x * mass for x in ref)
    for blocks in partitions(len(s)):
        for right in (False, True):
            if _reduce(leaves, blocks, _merge, right) != expected:
                raise ValueError("tile state")
    # A shift translates the table's argument and can change its common scale.
    shifted = online([a + shift for a in s], [x * Q(7, 3) for x in w], v,
                     next(partitions(len(s))))
    if shifted != ref:
        raise ValueError("common shift")
    return ref


def _formal_merge(a, b):
    # Map gap g to the integer multiplicity and value sum multiplying exp(-g).
    m = max(a[0], b[0])
    result = {}
    for top, terms in (a, b):
        for g, coeff in terms.items():
            k = g + (m - top)
            if k in result:
                coeff = tuple(x + y for x, y in zip(result[k], coeff))
            result[k] = coeff
    return m, result


def _formal_reference(s, v):
    top = max(s)
    direct = {}
    for score, row in zip(s, v):
        gap = top - score
        prev = direct.get(gap, (0,) * (len(row) + 1))
        direct[gap] = tuple(a + b for a, b in zip(prev, (1, *row)))
    return direct


def _formal(s, v, shift):
    top, direct = max(s), _formal_reference(s, v)
    leaves = [(x + shift, {0: (1, *row)}) for x, row in zip(s, v)]
    for blocks in partitions(len(s)):
        for right in (True, False):
            if _reduce(leaves, blocks, _formal_merge, right) != (top + shift, direct):
                raise ValueError("formal exponential coefficients")
    return direct


def bracket(gap):
    """Alternating Taylor sums S7 and S8 for exp(-gap), 0 <= gap <= 1."""
    g = _rational(gap)
    if not 0 <= g <= 1:
        raise ValueError("Taylor domain")
    total = term = Q(1)
    for k in range(1, 9):
        term *= -g / k
        total += term
    lower = total - term
    if not 0 < lower <= total <= 1:
        raise ValueError("Taylor enclosure")
    return lower, total


def _endpoints(s):
    top = max(s)
    return tuple(bracket(top - x) for x in s)


def _enclose(pairs, v):
    mass = tuple(map(sum, zip(*pairs)))
    for col in zip(*v):
        terms = [sorted((x * l, x * u)) for (l, u), x in zip(pairs, col)]
        corners = [t / z for t in map(sum, zip(*terms)) for z in mass]
        yield min(corners)
        yield max(corners)


def certify_exp(scores, values, blocks, *, shift=0, last=None):
    """Return (weight intervals, output intervals) for a visible prefix.

    The blocks partition that prefix. A gap g = k+r, k integral, 0 <= r < 1,
    uses the product of the enclosures for exp(-1)^k and exp(-r). For very
    large k the exact endpoint numerators and denominators grow linearly in k.
    """
    scores = tuple(scores)
    s, _, v = _inputs(scores, (1,) * len(scores), values)
    if last is None:
        last = len(s) - 1
    if type(last) is not int or not 0 <= last < len(s):
        raise ValueError("mask index")
    shift = _rational(shift)
    s, v = _visible(s, last), _visible(v, last)
    blocks = tuple(blocks)
    leaves = [(x + shift, {0: (1, *row)}) for x, row in zip(s, v)]
    top, reference = max(s), _formal_reference(s, v)
    for right in (True, False):
        if _reduce(leaves, blocks, _formal_merge, right) != (top + shift, reference):
            raise ValueError("exponential tile state")
    unit = bracket(1)
    pairs = []
    for x in s:
        k, r = divmod(top - x, 1)
        pairs.append(tuple(a**k * b for a, b in zip(unit, bracket(r))))
    for w in zip(*pairs):
        if online(s, w, v, blocks) != _reference(w, v):
            raise ValueError("endpoint tile state")
    bounds = iter(_enclose(pairs, v))
    return tuple(pairs), tuple(zip(bounds, bounds, strict=True))


def _visible(rows, last):
    return tuple(x for j, x in enumerate(rows) if j <= last)


def _claims(kind, s, w, v, last, shift, check):
    if kind == 'T':
        yield from (x for pair in _endpoints(s) for x in pair)
    for n in (len(s), last + 1):
        a, b, rows = s[:n], w[:n], v[:n]
        if check:
            _formal(a, rows, shift)
        if kind == 'A':
            yield from (_check_row(a, b, rows, shift) if check else _reference(b, rows))
        else:
            pairs = _endpoints(a)
            if check:
                if pairs != _endpoints(tuple(x + shift for x in a)):
                    raise ValueError("shifted bracket")
                for side in zip(*pairs):
                    _check_row(a, side, rows, shift)
            yield from _enclose(pairs, rows)
    if check:
        # Alter every masked logit, weight and value before applying the mask.
        bad = tuple((x, y, row) if j <= last else
                    (Q(10000 + j), Q(1 << 40) + j, tuple(u + 99 for u in row))
                    for j, (x, y, row) in enumerate(zip(s, w, v)))
        kept = _visible(bad, last)
        if kept != tuple(zip(s, w, v))[:last + 1]:
            raise ValueError("causal mask leak")
        a, b, rows = zip(*kept)
        if kind == 'T':
            if _endpoints(a) != _endpoints(s[:last + 1]):
                raise ValueError("causal bracket")
        elif online(a, b, rows, (len(a),)) != _reference(w[:last + 1], v[:last + 1]):
            raise ValueError("causal output")


def _pack(items):
    for x in items:
        yield x.numerator
        yield x.denominator


def _extreme(s, v, check):
    if min(s) != -10000 or max(s) != 10000:
        raise ValueError("missing extremes")
    if check:
        # S7(1)>1/4 and S8(1)<1/2 imply 2^(-2g) <= exp(-g) <= 2^(-g).
        lo, hi = bracket(1)
        if not (Q(1, 4) < lo <= hi < Q(1, 2) and 2**max(s) > 2**1024):
            raise ValueError("binary64 range")
        for gap in {max(s) - x for x in s}:
            if not 0 < Q(1, 1 << (2 * gap)) <= Q(1, 1 << gap) <= 1:
                raise ValueError("extreme scale")
        direct = _formal(s, [(x,) for x in v], -123)
    else:
        direct = {max(s) - x: (s.count(x), sum(y for z, y in zip(s, v) if x == z))
                  for x in s}
    for gap in sorted(direct):
        yield gap
        yield from direct[gap]
        yield -2 * gap
        yield -gap


def verify(kind, fields):
    if not fields or not 1 <= fields[0] <= 64:
        raise ValueError("row length")
    n = fields[0]
    if kind == 'X':
        if len(fields) < 1 + 2 * n or any(abs(x) > 10000 for x in fields[1:1+2*n]):
            raise ValueError("extreme input")
        s, v = fields[1:1+2*n:2], fields[2:1+2*n:2]
        if tuple(_extreme(s, v, True)) != fields[1+2*n:]:
            raise ValueError("extreme claim")
        return
    if kind not in ('A', 'T') or len(fields) < 5:
        raise ValueError("attention record")
    d, last = fields[1:3]
    if not (1 <= d <= 8 and 0 <= last < n):
        raise ValueError("row geometry")
    stride = 2 + 2 * d + (3 if kind == 'A' else 0)
    end = 5 + n * stride
    if len(fields) != end + (4 * d if kind == 'A' else 4 * n + 8 * d):
        raise ValueError("attention length")

    def read(i):
        a, b = fields[i:i+2]
        if abs(a) > 10000 or b <= 0 or 60 % b:
            raise ValueError("input grid")
        q = Q(a, b)
        if (q.numerator, q.denominator) != (a, b):
            raise ValueError("fraction encoding")
        return q

    shift = read(3)
    s, w, v = [], [], []
    for i in range(5, end, stride):
        s.append(read(i))
        if kind == 'A':
            k, r = fields[i+2], read(i+3)
            if not (-12 <= k <= 12 and 1 <= r < 2):
                raise ValueError("weight")
            w.append(Q(2)**k * r)
        else:
            if 4 % s[-1].denominator:
                raise ValueError("Taylor score grid")
            w.append(Q(1))
        v.append(tuple(read(j) for j in range(i + stride - 2*d, i + stride, 2)))
    expected = tuple(_pack(_claims(kind, s, w, v, last, shift, True)))
    if fields[end:] != expected:
        raise ValueError("attention claim")


def records():
    for kind in ('A', 'T'):
        for seed, n in enumerate((1, 2, 3, 5, 7, 8, 13, 17, 31, 32, 33, 47, 64)):
            d = 1 + seed % 5
            last = (n - 1) * 2 // 3
            shift = Q((-1)**seed * (seed + 1), 3)
            head = [kind, n, d, last, *_pack([shift])]
            s, w, v = [], [], []
            for i in range(n):
                k = (i * 7 + 3 * seed) % 25 - 12
                r = Q(12 + k % 10, 12)
                s.append(Q(k, 3) if kind == 'A' else Q((i * 3 + seed) % 5 - seed, 4))
                w.append(Q(2)**k * r)
                v.append(tuple(Q((17*i + 11*j + seed) % 41 - 20, j+1) for j in range(d)))
                head.extend(_pack(s[-1:]))
                if kind == 'A':
                    head.extend((k, *_pack([r])))
                head.extend(_pack(v[-1]))
            yield (*head, *_pack(_claims(kind, s, w, v, last, shift, False)))
    for s in ((-10000, 10000), (10000, -10000, 0, 10000),
              (*range(-10000, 10000, 500), 10000, -10000)):
        v = tuple(i * 3 - 7 for i in range(len(s)))
        yield ('X', len(s), *(x for pair in zip(s, v) for x in pair), *_extreme(s, v, False))
