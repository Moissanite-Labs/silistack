"""Construct routes from each owner's path and a recursive split of rank groups."""

from fractions import Fraction


def ring(n):
    reduce = [[] for _ in range(n - 1)]
    gather = [[] for _ in range(n - 1)]
    for owner in range(n):
        path = [(owner + i) % n for i in range(n + 1)]
        for s in range(n - 1):
            reduce[s].append([path[s + 1], path[s + 2], owner, owner + 1])
            gather[s].append([path[s], path[s + 1], owner, owner + 1])
    return reduce, gather


def halving(n):
    rounds = [[] for _ in range(n.bit_length() - 1)]

    def split(lo, hi, depth):
        if hi - lo == 1:
            return
        mid = (lo + hi) // 2
        for left, right in zip(range(lo, mid), range(mid, hi), strict=True):
            rounds[depth].append([left, right, mid, hi])
            rounds[depth].append([right, left, lo, mid])
        split(lo, mid, depth + 1)
        split(mid, hi, depth + 1)

    split(0, n, 0)
    gather = [[[b, a, lo, hi] for a, b, lo, hi in batch] for batch in reversed(rounds)]
    return rounds, gather


def rows():
    for n in (*range(1, 10), 13, 16, 31, 32):
        for size, unit in ((3 * n, 2), (n + 1, 4), (1, 2)):
            matrix = [[(17 * i + j * j + 3 * i * j) % 101 - 50 for j in range(size)]
                      for i in range(n)]
            mean = Fraction((n - 1) * size * unit, n)
            width = (size + n - 1) // n
            sent = (n - 1) * width * unit
            schedules = {"ring": ring(n)}
            if n & (n - 1) == 0:
                schedules["rabenseifner"] = halving(n)
            for name, (reduce, gather) in schedules.items():
                yield {
                    "ranks": n, "schedule": name, "item_bytes": unit, "input": matrix,
                    "sum": [sum(column) for column in zip(*matrix, strict=True)],
                    "reduce": reduce, "gather": gather,
                    "ideal_step": [str(k * mean) for k in (2, 2, 2, 3)],
                    "wire_step": [k * sent for k in (2, 2, 2, 3)],
                    "allreduce_bound": ((2 * (n - 1) * size + n - 1) // n) * unit,
                    "ratio": "3/2" if n > 1 else "undefined",
                }
