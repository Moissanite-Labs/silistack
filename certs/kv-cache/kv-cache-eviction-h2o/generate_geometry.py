"""Generate exact subset and causal attention certificates."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


# Each tuple gives a name, unnormalized masses, value numerators and value scale.
CASES = (
    ("singleton", [1], [[-2]], 3),
    ("constant", [1, 2, 4], [[3, -7]] * 3, 5),
    ("zero", [0, 2, 0, 5], [[9], [1], [-8], [-3]], 1),
    ("mixed", [1, 2, 3, 5, 7], [[-5, 2], [2, -3], [1, 6], [3, 0], [-4, 1]], 3),
    ("space", [9, 7, 5, 3, 2, 1],
     [[2, -7, 3], [0, 1, 6], [5, 3, 2], [2, -1, -5], [-4, 3, 1], [1, 0, 2]], 7),
    ("antipodal", [1, 3, 2, 7], [[5], [-5], [5], [-5]], 2),
    ("corners", [1, 1, 1, 1], [[3, -3, 3]] * 2 + [[-3, 3, -3]] * 2, 1),
)


def difference(x, y):
    return [a - b for a, b in zip(x, y)]


def inf_norm(vector):
    return max(map(abs, vector))


def squared_norm(vector):
    return sum(x * x for x in vector)


def centroid(p, v, indices):
    mass = sum((p[i] for i in indices), Fraction(0))
    if not mass:
        return mass, None
    return mass, [
        sum(p[i] * column[i] for i in indices) / mass for column in zip(*v)
    ]


def subsets():
    for name, weights, numerators, scale in CASES:
        p = [Fraction(a, sum(weights)) for a in weights]
        v = [[Fraction(x, scale) for x in row] for row in numerators]
        tokens = range(len(p))
        _, full = centroid(p, v, tokens)
        edges = [difference(u, w) for u, w in combinations(v, 2)]
        geometry = {
            "case": name, "p": p, "v": v, "full": full,
            "diam_inf": max(map(inf_norm, edges), default=Fraction(0)),
            "diam2_sq": max(map(squared_norm, edges), default=Fraction(0)),
            "radius_inf": max(map(inf_norm, v)),
            "radius2_sq": max(map(squared_norm, v)),
        }
        for mask in range(1, 1 << len(p)):
            keep = [i for i in tokens if mask & (1 << i)]
            alpha, kept = centroid(p, v, keep)
            if not alpha:
                continue
            delta, evicted = centroid(p, v, [i for i in tokens if i not in keep])
            shift = difference(kept, full)
            yield {
                **geometry, "keep": keep, "alpha": alpha, "delta": delta,
                "kept": kept, "evicted": evicted, "shift": shift,
                "error_inf": inf_norm(shift), "error2_sq": squared_norm(shift),
            }


def trajectories():
    epsilon = Fraction(1, 1024)
    sink = Fraction(3, 4)
    for w in (2, 4, 8, 16):
        for t in range(16 * w, 16 * w + 8):
            old = t - w + 1
            p = [sink] + [epsilon / old] * old + [(1 - sink - epsilon) / (w - 1)] * (w - 1)
            v = [[1]] + [[-1]] * t
            _, full = centroid(p, v, range(t + 1))
            window_mass, window = centroid(p, v, range(t - w + 1, t + 1))
            sink_mass, protected = centroid(p, v, [0, *range(t - w + 2, t + 1)])
            window_error = abs(window[0] - full[0])
            sink_error = abs(protected[0] - full[0])
            yield {
                "w": w, "t": t, "p": p, "epsilon": epsilon, "full": full[0],
                "window_mass": window_mass, "sink_mass": sink_mass,
                "window_error": window_error, "sink_error": sink_error,
                "ratio": window_error / sink_error,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("envelope", subsets()), ("sink", trajectories())):
        with (output / f"{name}.jsonl").open("w", encoding="ascii", newline="\n") as stream:
            for record in records:
                line = json.dumps(record, default=str, sort_keys=True, separators=(",", ":"))
                stream.write(line + "\n")


if __name__ == "__main__":
    main()
