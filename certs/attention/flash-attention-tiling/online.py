"""Query-tiled online attention. Only one score tile is live at a time."""

from fractions import Fraction


def _spans(ends, length):
    start = 0
    for stop in ends:
        if type(stop) is not int or not start < stop <= length:
            raise ValueError("invalid tile endpoint")
        yield start, stop
        start = stop
    if start != length:
        raise ValueError("incomplete partition")


def stream(q, k, v, base, offsets, causal, row_ends, col_ends):
    base = Fraction(base)
    if base <= 0:
        raise ValueError("expected positive base")
    col_ends = tuple(col_ends)
    width = len(v[0])
    for top, bottom in _spans(row_ends, len(q)):
        rows = range(top, bottom)
        maxima = {i: None for i in rows}
        sums = {i: Fraction(0) for i in rows}
        acc = {i: [Fraction(0)] * width for i in rows}
        for left, right in _spans(col_ends, len(k)):
            if causal and left >= bottom:
                continue
            tile = []
            for i in rows:
                limit = min(i + 1, right) if causal else right
                block = []
                for j in range(left, limit):
                    score = offsets[i]
                    for t in range(len(q[i])):
                        score += q[i][t] * k[j][t]
                    block.append(score)
                tile.append(block)
            for i, block in zip(rows, tile, strict=True):
                if not block:
                    continue
                old = maxima[i]
                new = max(block) if old is None else max(old, max(block))
                if old is not None and new > old:
                    scale = base ** (old - new)
                    sums[i] *= scale
                    acc[i] = [a * scale for a in acc[i]]
                maxima[i] = new
                for j, logit in enumerate(block, left):
                    weight = base ** (logit - new)
                    sums[i] += weight
                    for c in range(width):
                        acc[i][c] += weight * v[j][c]
        for i in rows:
            if maxima[i] is None:
                raise ValueError("undefined empty attention row")
            yield (maxima[i], sums[i], tuple(acc[i]),
                   tuple(x / sums[i] for x in acc[i]))
