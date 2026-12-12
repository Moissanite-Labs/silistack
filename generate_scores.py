"""Generate fixed-support, moving-window, retrieval and rounding certificates."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


def stationary():
    for n in (6, 8, 10):
        steps = n + 1
        for stride in (1, 2):
            weights = [n - i // stride * stride for i in range(n)]
            scale = Fraction(steps, sum(weights))
            order = sorted(range(n), key=lambda i: (weights[i], i))
            for budget in range(1, 6):
                # Removing the lowest (score, index) preserves larger tied indices.
                top = sorted(order[-budget:])
                mass = scale * sum(weights[i] for i in top)
                window = scale * sum(weights[-budget:])
                totals = [sum(group) for group in combinations(weights, budget)]
                best = max(totals)
                optimum = scale * best
                yield {
                    "weights": weights,
                    "budget": budget,
                    "steps": steps,
                    "scores": [str(scale * w) for w in weights],
                    "top": top,
                    "mass": str(mass),
                    "optimum": str(optimum),
                    "gap": str(optimum - mass),
                    "window_mass": str(window),
                    "window_gap": str(optimum - window),
                    "subsets": len(totals),
                    "maximizers": totals.count(best),
                }


def replay(rows, budget, pinned):
    scores = {}
    victims = []
    for t, weights in enumerate(rows):
        scores[t] = Fraction(0)
        live_sum = sum(weights[i] for i in scores)
        for i in scores:
            scores[i] += Fraction(weights[i], live_sum)
        if len(scores) > budget:
            victim = min((scores[i], i) for i in scores if i != pinned)[1]
            victims.append(victim)
            del scores[victim]
    # Reinsert just the last victim to recover the final query's candidate set.
    return victims, sorted([*scores, victims[-1]]), sorted(scores)


def moving():
    for budget in (2, 3, 4):
        rows = [[1] * n for n in range(1, budget + 1)]
        greedy, window, optimum = [], [], []
        subsets = 0
        for t in range(budget, 3 * budget):
            row = [32] * budget + [0] * (t - budget) + [1]
            rows.append(row)
            victims, _, keep = replay(rows, budget, None)
            total = sum(row)
            greedy.append(Fraction(sum(row[i] for i in keep), total))
            window.append(Fraction(sum(row[-budget:]), total))
            totals = [sum(group) for group in combinations(row, budget)]
            optimum.append(Fraction(max(totals), total))
            subsets += len(totals)
        yield {
            "budget": budget,
            "rows": rows,
            "victims": victims,
            "greedy_mass": list(map(str, greedy)),
            "window_mass": list(map(str, window)),
            "optimum": list(map(str, optimum)),
            "gap": str(sum(greedy) - sum(window)),
            "subsets": subsets,
        }


def output(weights, values, keep):
    return Fraction(sum(weights[i] * values[i] for i in keep),
                    sum(weights[i] for i in keep))


def needle():
    for budget in (2, 4, 8):
        for q in (16, 256, 65536):
            rows = [[1], [4095, 1]]
            for t in range(2, 2 * budget + 1):
                rows.append([2049 - t] + [1] * (t - 1) + [2048])
            rows.append([1, q - 1] + [0] * (2 * budget))
            values = [-1, 1] + [-1] * (2 * budget)
            victims, live, keep = replay(rows, budget, None)
            protected, live_pin, keep_pin = replay(rows, budget, 1)
            full = output(rows[-1], values, range(len(values)))
            greedy = output(rows[-1], values, keep)
            pinned = output(rows[-1], values, keep_pin)
            yield {
                "budget": budget,
                "q": q,
                "rows": rows,
                "values": values,
                "victims": victims,
                "pinned_victims": protected,
                "keep": live,
                "pinned_keep": live_pin,
                "final_keep": keep,
                "final_pinned_keep": keep_pin,
                "full": str(full),
                "greedy": str(greedy),
                "pinned": str(pinned),
                "error": str(abs(greedy - full)),
                "pinned_error": str(abs(pinned - full)),
            }


def rounded_sum(total, precision):
    """Round nonnegative dyadic sums to a fixed significand, ties to even.

    Every nonzero sum in these runs lies in the normal range of both formats.
    """
    if total == 0:
        return total
    # The denominator is a power of two.
    exponent = total.numerator.bit_length() - total.denominator.bit_length()
    quantum = Fraction(2) ** (exponent - precision + 1)
    return round(total / quantum) * quantum


def rounding():
    basis = [[Fraction(int(i == j)) for j in range(4)] for i in range(4)]
    tail = [Fraction(1, 4096), Fraction(0), Fraction(15, 4096), Fraction(255, 256)]
    for name, precision in (("binary16", 11), ("bfloat16", 8)):
        for kind in ("tail", "saturation"):
            repeats = 1 if kind == "tail" else 1 << precision
            runs = [(repeats, row) for row in basis]
            runs.append((1, tail if kind == "tail" else basis[0]))
            exact = [Fraction(0)] * 4
            rounded = [Fraction(0)] * 4
            for count, row in runs:
                for i, weight in enumerate(row):
                    exact[i] += count * weight
                    if weight:
                        for _ in range(count):
                            rounded[i] = rounded_sum(rounded[i] + weight, precision)

            yield {
                "format": name,
                "kind": kind,
                "runs": [[count, list(map(str, row))] for count, row in runs],
                "exact": list(map(str, exact)),
                "rounded": list(map(str, rounded)),
                "victim": exact.index(min(exact)),
                "rounded_victim": rounded.index(min(rounded)),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    for produce in (stationary, moving, needle, rounding):
        with (directory / (produce.__name__ + ".jsonl")).open("w", encoding="ascii") as out:
            for record in produce():
                out.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
