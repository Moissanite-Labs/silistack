"""Produce closed-form memory claims. Each tensor is padded separately."""

from fractions import Fraction


def layout(size, ranks):
    width = (size + ranks - 1) // ranks
    counts = [min(width, max(size - rank * width, 0)) for rank in range(ranks)]
    return {"size": size, "width": width, "pad": width * ranks - size, "owned": counts}


def rows():
    for n in (*range(1, 18), 31, 32, 63, 64):
        for sizes in ([1], [2 * n], [n + 1, 2 * n - 1, 4 * n], [3, 13, 29],
                      [2**60 + 17, 10**30 + n, 1]):
            parts = [layout(size, n) for size in sizes]
            total = sum(sizes)
            capacity = sum(p["width"] for p in parts)
            used = [sum(p["owned"][rank] for p in parts) for rank in range(n)]
            stages = []
            for replica, shard in ((16, 0), (4, 12), (2, 14), (0, 16)):
                mean = replica * total + Fraction(shard * total, n)
                stages.append({
                    "mean": str(mean),
                    "global": int(mean * n),
                    "live": [replica * total + shard * k for k in used],
                    "allocated": replica * total + shard * capacity,
                })
            buffer = 2 * max(sizes)
            yield {"ranks": n, "tensors": parts, "parameters": total, "stages": stages,
                   "transient": buffer, "ideal_peak": str(Fraction(16 * total, n) + buffer),
                   "allocated_peak": 16 * capacity + buffer}
