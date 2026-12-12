"""Encode finite probability trees and beam traces as rational certificates."""

import json
import sys
from fractions import Fraction
from functools import cmp_to_key
from pathlib import Path

# Leaf weights. A missing branch has probability zero, a leaf ends the sequence.
TREES = {
    "greedy": (0, {"00": 31, "01": 29, "10": 39, "11": 1}),
    "binary": (0, {"000": 16, "001": 15, "010": 15, "011": 14,
                   "100": 27, "101": 1, "110": 7, "111": 5}),
    "ternary": (0, {"00": 15, "01": 14, "02": 11, "10": 13, "11": 12,
                    "12": 10, "20": 20, "21": 3, "22": 2}),
    "fixed_drop": (1, {
        "0000": 139, "0001": 1, "0010": 61, "0011": 59,
        "0100": 64, "0101": 63, "0110": 62, "0111": 61,
        "1000": 130, "1001": 120, "1010": 117, "1011": 113,
        "1100": 4, "1101": 2, "1110": 3, "1111": 1,
    }),
    "mixed_drop": (3, {"0": 280, "100": 47, "101": 45, "102": 44,
                       "110": 46, "111": 45, "112": 43, "2": 230, "3": 220}),
    "reversal": (1, {"00": 21, "100": 19}),
    "unsafe": (1, {"0": 51, "10": 49}),
    "dyadic": (1, {"0": 4, "100": 2, "1010": 1, "1011": 1}),
}


def certificate(name, alpha, leaves):
    weights = {}
    for path, count in leaves.items():
        for n in range(len(path) + 1):
            key = path[:n]
            weights[key] = weights.get(key, 0) + count
    p = {s: Fraction(w, weights[""]) for s, w in weights.items()}

    def compare(x, y, xlen=None):
        # Compare scores by raising both probabilities to opposite denominators.
        a = p[x] ** ((5 + len(y)) ** alpha)
        b = p[y] ** ((5 + (xlen or len(x))) ** alpha)
        return (b > a) - (b < a)

    def raw(s):
        return -p[s], s

    def ranked(paths):
        return sorted(sorted(paths), key=cmp_to_key(compare))

    def run(policy, width):
        beam = [""]
        trace = []
        while any(s not in leaves for s in beam):
            options = [s for s in beam if s in leaves]
            options.extend(s for s in p if s and s[:-1] in beam)
            if policy == "separate":
                active = sorted((s for s in options if s not in leaves), key=raw)
                beam = active[:width] + [s for s in options if s in leaves]
            elif policy == "raw":
                beam = sorted(options, key=raw)[:width]
            else:
                beam = ranked(options)[:width]
            trace.append(sorted(beam))
        return {"trace": trace, "winner": ranked(beam)[0]}

    horizon = max(map(len, leaves))
    cuts = {}
    for depth in range(1, horizon):
        done = [s for s in leaves if len(s) <= depth]
        live = [s for s in p if len(s) == depth and s not in leaves]
        if done and live:
            best = ranked(done)[0]
            strongest = min(live, key=raw)
            cuts[str(depth)] = {
                "raw": p[min(done, key=raw)] >= p[strongest],
                "naive": compare(strongest, best) >= 0,
                "bounded": compare(strongest, best, horizon) >= 0,
                "exact": compare(ranked(leaves)[0], best) >= 0,
            }

    record = {
        "case": name, "alpha": alpha,
        "nodes": {s: [str(p[s] / p[s[:-1]]), str(p[s])] for s in p if s},
        "map": min(leaves, key=raw), "optimum": ranked(leaves)[0],
        "runs": {f"{policy}/{width}": run(policy, width)
                 for policy in ("separate", "raw", "joint") for width in (1, 2, 3)},
        "stopping": cuts,
    }
    if name == "dyadic":
        record["log2"] = {s: w.bit_length() - weights[""].bit_length()
                          for s, w in weights.items()}
    return record


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data/beam.jsonl"
    with output.open("w", encoding="ascii", newline="\n") as stream:
        for tree, (power, counts) in TREES.items():
            row = certificate(tree, power, counts)
            print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=stream)
