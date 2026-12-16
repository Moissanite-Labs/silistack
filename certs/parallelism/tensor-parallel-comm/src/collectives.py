"""Exact, synchronous point-to-point collectives and sequence attention."""

from fractions import Fraction
from itertools import accumulate
from typing import NamedTuple


def _matrix(rows, *, integers=False):
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected a nonempty rectangular matrix")
    allowed = (int,) if integers else (int, Fraction)
    if any(type(x) not in allowed for row in rows for x in row):
        raise TypeError("matrix entries must use exact arithmetic")
    return [list(row) if integers else list(map(Fraction, row)) for row in rows]


def _widths(size, p):
    width, extra = divmod(size, p)
    return [width + (r < extra) for r in range(p)]


def _offsets(widths, size, p):
    if (len(widths) != p or not p or any(type(w) is not int or w < 0 for w in widths)
            or sum(widths) != size):
        raise ValueError("invalid partition")
    return list(accumulate(widths, initial=0))


def _exchange(rows, sent, transfers, reduce):
    # Freeze every payload before writing the first destination in this round.
    wire = [(src, dst, lo, hi, rows[src][lo:hi]) for src, dst, lo, hi in transfers]
    for src, dst, lo, hi, payload in wire:
        sent[src] += len(payload)
        if reduce:
            payload = [x + y for x, y in zip(rows[dst][lo:hi], payload)]
        rows[dst][lo:hi] = payload


def _ring(inputs, widths=None, *, truncate=False):
    rows = _matrix(inputs)
    p, n = len(rows), len(rows[0])
    cuts = _offsets(_widths(n, p) if widths is None else widths, n, p)
    sent = [0] * p
    # Scatter starts from each rank's own chunk. Rank r ends with chunk r+1.
    for reduce in (True, False):
        for step in range(p - 1):
            transfers = []
            for r in range(p):
                if truncate and reduce and r == p - 1 and step == p - 2:
                    continue
                c = (r + (0 if reduce else 1) - step) % p
                transfers.append((r, (r + 1) % p, cuts[c], cuts[c + 1]))
            _exchange(rows, sent, transfers, reduce)
    return rows, sent


def ring(rows, widths=None):
    """Return the sum at every rank. Optional chunk widths may include zeros."""
    return _ring(rows, widths)[0]


def _rabenseifner(inputs):
    rows = _matrix(inputs)
    p, n = len(rows), len(rows[0])
    q = 1 << (p.bit_length() - 1)
    cuts = _offsets(_widths(n, q), n, q)
    sent = [0] * p

    # Fold adjacent pairs until the active ranks form a power of two.
    inactive = range(0, 2 * (p - q), 2)
    active = list(range(1, 2 * (p - q), 2)) + list(range(2 * (p - q), p))
    _exchange(rows, sent, [(r, r + 1, 0, n) for r in inactive], True)

    # Halve from the high bit down. Double in reverse order for the gather.
    for reduce in (True, False):
        mask = q // 2 if reduce else 1
        while 0 < mask < q:
            transfers = []
            for i, rank in enumerate(active):
                peer = i ^ mask
                first = ((peer if reduce else i) // mask) * mask
                transfers.append((rank, active[peer], cuts[first], cuts[first + mask]))
            _exchange(rows, sent, transfers, reduce)
            mask = mask // 2 if reduce else mask * 2

    _exchange(rows, sent, [(r + 1, r, 0, n) for r in inactive], False)
    return rows, sent


def rabenseifner(rows):
    """Recursive halving and doubling, including the fold and unfold."""
    return _rabenseifner(rows)[0]


def check_bandwidth(p, claimed):
    """Lower bound on mean sent words per rank divided by input vector length.

    For each uncoded coordinate, the first complete sum needs a connected
    graph of contributors. At least p-1 point-to-point sends precede or
    complete it. Each other rank still needs at least one delivery.
    """
    if type(p) is not int or p < 1 or type(claimed) not in (int, Fraction):
        raise ValueError("invalid bandwidth parameters")
    if claimed < Fraction(2 * (p - 1), p):
        raise ValueError("claim below the all-reduce lower bound")


class Summary(NamedTuple):
    maximum: int
    numerator: tuple
    denominator: Fraction


def merge(a, b):
    """Express both blocks at a common score maximum before adding them."""
    for block in (a, b):
        if (type(block.maximum) is not int or type(block.denominator) not in (int, Fraction)
                or any(type(z) not in (int, Fraction) for z in block.numerator)):
            raise TypeError("summary must have an integer maximum and exact entries")
    if (not a.numerator or len(a.numerator) != len(b.numerator)
            or min(a.denominator, b.denominator) <= 0):
        raise ValueError("incompatible summaries")
    m = max(a.maximum, b.maximum)
    x = Fraction(1, 1 << (m - a.maximum))
    y = Fraction(1, 1 << (m - b.maximum))
    num = tuple(x * u + y * v for u, v in zip(a.numerator, b.numerator))
    return Summary(m, num, x * a.denominator + y * b.denominator)


def _block(query, keys, values):
    scores = [sum(x * y for x, y in zip(query, key)) for key in keys]
    m = max(scores)
    weights = [Fraction(1, 1 << (m - s)) for s in scores]
    num = tuple(sum(w * v for w, v in zip(weights, col)) for col in zip(*values))
    return Summary(m, num, sum(weights))


def attention(queries, keys, values, widths):
    """Return online summaries for self-attention with integer scores and base 2."""
    queries = _matrix(queries, integers=True)
    keys = _matrix(keys, integers=True)
    values = _matrix(values)
    n, p = len(queries), len(widths)
    if len(keys) != n or len(values) != n or len(queries[0]) != len(keys[0]):
        raise ValueError("incompatible attention shapes")
    cuts = _offsets(widths, n, p)
    if 0 in widths:
        raise ValueError("attention needs nonempty blocks")
    blocks = [(keys[a:b], values[a:b]) for a, b in zip(cuts, cuts[1:])]
    states = [None] * n
    for step in range(p):
        for r, (k, v) in enumerate(blocks):
            for i in range(cuts[r], cuts[r + 1]):
                part = _block(queries[i], k, v)
                states[i] = part if step == 0 else merge(states[i], part)
        blocks = blocks[-1:] + blocks[:-1]
    return states


def _strings(rows):
    return [list(map(str, row)) for row in rows]


def _allreduce_record(widths):
    p, n = len(widths), sum(widths)
    rows = [[Fraction((r + 3) * (i + 1) % 23 - 11, r + i + 1)
             for i in range(n)] for r in range(p)]
    reference = list(map(sum, zip(*rows)))
    a, ring_sent = _ring(rows, widths)
    b, recursive_sent = _rabenseifner(rows)
    bound = Fraction(2 * (p - 1), p)
    for outputs, sent in ((a, ring_sent), (b, recursive_sent)):
        volume = Fraction(sum(sent), p * n)
        check_bandwidth(p, volume)
        if volume != bound or outputs != [reference] * p:
            raise ArithmeticError("incorrect collective output or volume")
    if len(set(widths)) == 1 and ring_sent != [bound * n] * p:
        raise ArithmeticError("unbalanced equal-width ring")
    return {
        "kind": "allreduce", "p": p, "widths": widths, "inputs": _strings(rows),
        "sum": list(map(str, reference)), "ring_sent": ring_sent,
        "rabenseifner_sent": recursive_sent, "lower_bound": str(bound), "residual": "0",
    }


def _attention_record(p):
    n = 11
    widths = _widths(n, p)
    queries = [[i % 5 - 2, (3 * i) % 7 - 3] for i in range(n)]
    keys = [[(5 * i) % 7 - 3, i % 4 - 2] for i in range(n)]
    values = [[Fraction(i - 5, i + 1), Fraction((-1) ** i, i + 2)] for i in range(n)]
    states = attention(queries, keys, values, widths)
    outputs = []
    for (x, y), state in zip(queries, states):
        # Independent dense calculation with unshifted weights.
        scores = [x * u + y * v for u, v in keys]
        weights = [Fraction(2) ** score for score in scores]
        den = sum(weights)
        num = [sum(weights[j] * values[j][c] for j in range(n)) for c in range(2)]
        scale = Fraction(2) ** state.maximum
        result = [z / state.denominator for z in state.numerator]
        if (state.maximum != max(scores) or scale * state.denominator != den
                or [scale * z for z in state.numerator] != num
                or result != [z / den for z in num]):
            raise ArithmeticError("attention differs from dense evaluation")
        outputs.append(result)
    return {
        "kind": "attention", "p": p, "widths": widths, "queries": queries, "keys": keys,
        "values": _strings(values), "maxima": [s.maximum for s in states],
        "numerators": _strings(s.numerator for s in states),
        "denominators": [str(s.denominator) for s in states],
        "output": _strings(outputs), "residual": "0",
    }


def records():
    """Recompute every claim with exact arithmetic before emitting its record."""
    for p in (1, 2, 3, 4, 8):
        yield _allreduce_record([2] * p)
        yield _allreduce_record([1] * (p - 1) + [p + 2])
        yield _attention_record(p)

    rows = [[10 ** r * i for i in range(1, 5)] for r in range(4)]
    expected = list(map(sum, zip(*rows)))
    broken, sent = _ring(rows, truncate=True)
    observed = expected.copy()
    observed[1] = rows[0][1]
    if broken != [observed] * 4 or observed == expected or sum(sent) != 23:
        raise ArithmeticError("truncated scatter failed to isolate one chunk")
    yield {
        "kind": "truncated_ring", "p": 4, "inputs": rows, "ring_sent": sent,
        "expected": expected, "observed": observed, "bad_chunk": 1,
    }
    claim = Fraction(5, 4)
    try:
        check_bandwidth(4, claim)
    except ValueError:
        yield {"kind": "forged_bandwidth", "p": 4, "claimed": str(claim), "lower_bound": "3/2"}
    else:
        raise ArithmeticError("forged bandwidth accepted")
