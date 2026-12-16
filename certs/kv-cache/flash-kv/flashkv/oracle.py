"""Global dot, transform, code and softmax oracles independent of the kernels."""

from fractions import Fraction as Q
from functools import lru_cache


@lru_cache(maxsize=1024)
def decay(gap):
    """Bound exp(-gap) by reciprocating a *positive* series, on a dyadic grid."""
    if type(gap) is not int or gap < 0:
        raise ValueError("expected a nonnegative integer gap")
    grid = 1 << 224
    if not gap:
        return Q(1), Q(1)
    if gap >= 224:  # e > 2
        return Q(0), Q(1, grid)
    power = total = factorial = 1
    for i in range(1, 8 * gap + 112):
        power *= gap
        total = i * total + power
        factorial *= i
    # total/i! is the partial sum, later term ratios are at most gap/(i+2).
    den = (i + 1) * (i + 2 - gap)
    high = total * den + power * gap * (i + 2)
    return (Q((grid * factorial * den) // high, grid),
            Q((grid * factorial + total - 1) // total, grid))


def average(scores, values):
    """Exact input integers. Collapse equal scores before enclosing the quotient."""
    if not scores or len(scores) != len(values):
        raise ValueError("incompatible lengths")
    buckets = {}
    for score, value in zip(scores, values):
        if type(score) is not int or type(value) is not int:
            raise TypeError("integer fixtures required")
        count, total = buckets.get(score, (0, 0))
        buckets[score] = count + 1, total + value
    maximum = max(buckets)
    nl = nu = dl = du = Q()
    for score, (count, total) in buckets.items():
        a, b = decay(maximum - score)
        dl += a * count
        du += b * count
        nl += min(total * a, total * b)
        nu += max(total * a, total * b)
    return nl / (du if nl > 0 else dl), nu / (dl if nu > 0 else du)


def walsh(x):
    """Direct character table, without a butterfly or stage ordering."""
    return [sum((-v if (i & j).bit_count() % 2 else v)
                for j, v in enumerate(x)) for i in range(len(x))]


def nearest(keys, bits):
    """Enumerate the reproduction alphabet. Ties favor the larger magnitude."""
    if bits not in (2, 4) or not keys or len(keys) % 32:
        raise ValueError("invalid format")
    bound = {2: 1, 4: 7}[bits]
    scales, fields, recovered = [], [], []
    for start in range(0, len(keys), 32):
        block = list(map(Q, keys[start:start + 32]))
        scale = max(map(abs, block)) / bound
        scales.append(scale)
        table = [i * scale for i in range(-bound, bound + 1)]
        for v in block:
            k = min(range(len(table)), key=lambda i: (abs(v - table[i]), -abs(table[i])))
            fields.append(k if scale else bound)
            recovered.append(table[k])
    # Treat the entire stream as a single unsigned little-endian integer.
    payload = sum(k << (i * bits) for i, k in enumerate(fields))
    return scales, payload.to_bytes(len(keys) * bits // 8, "little"), recovered


def dots(query, keys):
    d = len(query)
    return [sum(Q(q) * k for q, k in zip(query, keys[j:j+d]))
            for j in range(0, len(keys), d)]
