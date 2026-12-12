"""Count-space implementation of the native API, with unbounded intermediates.

The sampler and scan assume nonempty count vectors with the same positive
denominator. Use verify() to check an untrusted scan before sampling.
"""


def scan(p, q):
    """Return overlap, positive differences, and inclusive residual prefixes."""
    accepted = prefix = 0
    res, cdf = [], []
    for i in range(len(p)):
        a = p[i] if p[i] < q[i] else q[i]
        accepted += a
        res.append(p[i] - a)
        prefix += res[i]
        cdf.append(prefix)
    return accepted, tuple(res), tuple(cdf)


def draw(cdf, ticket):
    """Return the first index above the ticket, or len(cdf) if none."""
    if type(ticket) is not int or ticket < 0:
        raise ValueError("invalid ticket")
    lo, hi = 0, len(cdf)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if cdf[mid] <= ticket:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _count(x):
    return type(x) is int and 0 <= x < 2**32


def verify(p, q, d, res, cdf, overlap):
    """Validate a complete native witness, including the exact output identity."""
    if not _count(d) or not _count(overlap):
        return False
    arrays = p, q, res, cdf
    if any(type(a) not in (list, tuple) or not a for a in arrays):
        return False
    n = len(p)
    if any(len(a) != n or not all(map(_count, a)) for a in arrays):
        return False
    if not d or overlap > d:
        return False
    sp = sq = z = 0
    for i in range(n):
        sp += p[i]
        sq += q[i]
        z += res[i]
        if sp > d or sq > d or z > d or cdf[i] != z:
            return False
        diff = p[i] - q[i] if p[i] > q[i] else 0
        if res[i] != diff:
            return False
    if sp != d or sq != d or overlap + z != d:
        return False
    h = z if z else 1
    for i in range(n):
        a = p[i] if p[i] < q[i] else q[i]
        b = q[i] if q[i] else 1
        direct = q[i] * h * a
        fallback = (d - overlap) * b * res[i]
        if direct + fallback != p[i] * b * h:
            return False
    return True


def emit(p, qc, cdf, rank):
    """Map a rank to an output token using proposal and residual prefixes."""
    n = len(p)
    if type(rank) is not int or rank < 0 or not n:
        return n
    d, r = qc[n - 1], cdf[n - 1]
    h = r if r else 1
    if rank >= d * h:
        return n
    ticket = rank // h
    j = draw(qc, ticket)
    if j == n:
        return n
    start = qc[j - 1] if j else 0
    if ticket - start < p[j]:
        return j
    return draw(cdf, rank % h)


def cell(p, q, rejection, i, j):
    """Number of ranks realizing output i with draft j."""
    h = rejection if rejection else 1
    diag = p[i] if p[i] < q[i] else q[i]
    deficit = p[i] - diag
    excess = q[j] - p[j] if q[j] > p[j] else 0
    return diag * h if i == j else deficit * excess
