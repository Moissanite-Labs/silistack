"""Check the complete integer fixture by unscaled rational accounting."""

from fractions import Fraction
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    ranks = set()
    crossings = set()
    overlaps = set()
    for row, line in enumerate(path.read_bytes().splitlines(keepends=True), start=1):
        fields = list(map(int, line.split()))
        require(len(fields) == 27 and line == (" ".join(map(str, fields)) + "\n").encode(),
                f"malformed row {row}")
        p, n, k, ns, bw, batch, length, rate = fields[:8]
        a, b, c, d = fields[8:12]
        bounds = (2**36 - 1, 65536, 256, 2**32 - 1, 4096, 65536, 65536, 2**32 - 1)
        require(all(0 < x <= limit for x, limit in zip(fields, bounds))
                and all(abs(x) <= 2**60 for x in (a, b, c, d)), f"domain at row {row}")
        require(n not in ranks, f"repeated rank count at row {row}")
        ranks.add(n)

        shard = Fraction(p, n)
        # Optimiser, gradients and weights start sharding at stages 1, 2 and 3.
        state = [sum(size * (shard if stage >= start else p)
                     for start, size in enumerate((12, 2, 2), 1)) for stage in range(4)]
        gather = p - shard
        scatter = (n - 1) * shard
        once = scatter + gather
        full = 2 * gather + scatter
        naive = k * full
        deferred = k * (full - scatter) + scatter
        require([Fraction(x, n) for x in fields[12:20]] == state + [once, full, naive, deferred],
                f"state or traffic at row {row}")

        # Each communicated element costs two bytes. GB/s is bytes/ns.
        num, den, dominates, scale, hides, ring, tree = fields[20:]
        require(Fraction(num, n) == ns * bw + 2 * once and Fraction(den, n) == 2 * full,
                f"crossover coefficients at row {row}")
        delta = Fraction(2 * (naive - once), bw) - ns
        crossings.add((delta > 0) - (delta < 0))
        slack = Fraction(6 * batch * length, rate) - Fraction(2, bw)
        overlaps.add((slack > 0) - (slack < 0))
        require(dominates == int(delta > 0) and hides == int(slack >= 0)
                and 2 * scale == 6 * length * bw, f"timing at row {row}")
        require(ring == tree == (a + d) + (c + b), f"reduction at row {row}")
        if n == 4:
            require((a, b, c, d) == (2**25, 1, -2**25, 1) and ring == 2, "fixed-point witness")
        if n == 8:
            require(p == 2**20 and ns * bw == 7 * 7 * 2**18 and k == 3 and delta == 0,
                    "whole-step crossover tie")
        require(all(abs(x) < 2**63 for x in fields[12:]), f"word overflow at row {row}")
    require(len(ranks) == 8195 and set(range(1, 4097)) <= ranks and 65536 in ranks, "rank coverage")
    require(crossings == overlaps == {-1, 0, 1}, "timing boundary coverage")
    print("native oracle: 8195 distinct rank counts, both timing boundaries covered")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
