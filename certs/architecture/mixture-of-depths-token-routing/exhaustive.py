"""Exhaust all ternary inputs, capacities and proper nonempty prefixes to length six."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb


def check(condition, message):
    if not condition:
        raise ValueError(message)


def global_mask(x, c):
    """Check the rank rule against every size-c subset in lexicographic order."""
    indices = range(len(x))
    chosen = sorted(indices, key=lambda i: (-x[i], i))[:c]
    boundary = x[chosen[-1]]
    slots = c - sum(v > boundary for v in x)
    scores = {s: sum(x[i] for i in s) for s in combinations(indices, c)}
    best = max(scores.values())
    winners = [s for s, score in scores.items() if score == best]
    check(winners[0] == tuple(sorted(chosen)), "unstable maximum")
    check(len(winners) == comb(x.count(boundary), slots), "wrong tie count")
    return tuple(i in chosen for i in indices)


def online_mask(x, c, force):
    """Take positive scores up to capacity. Optionally force the last needed slots."""
    slots = c
    mask = []
    for i, score in enumerate(x):
        remaining = len(x) - i
        take = slots > 0 and (score > 0 or (force and slots == remaining))
        slots -= take
        mask.append(take)
        check(slots >= 0 and (not force or slots < remaining), "infeasible budget")
    return tuple(mask)


def outputs(x, mask):
    """Gate a causal block by x_i, with block value 1 + sum of routed squares so far."""
    value = 1
    result = []
    for token, take in zip(x, mask):
        if take:
            value += token * token
        result.append(token + token * value if take else token)
    return tuple(result)


def unequal_pairs(items):
    counts = Counter(items)
    return comb(sum(counts.values()), 2) - sum(comb(k, 2) for k in counts.values())


def calibration(n, c):
    """Enumerate independent +/- scores with Pr(score > 0) exactly c/n."""
    p = Fraction(c, n)
    mass = mean = squared_error = Fraction(0)
    for scores in product((-1, 1), repeat=n):
        count = sum(v > 0 for v in scores)
        weight = p**count * (1-p)**(n-count)
        mass += weight
        mean += count * weight
        squared_error += (count-c)**2 * weight
    check(mass == 1 and mean == c, "incorrect calibration")
    check(squared_error == c*(1-p), "incorrect count variance")
    check((squared_error > 0) == (c < n), "unexpected exact budget")


def main():
    cases = subsets = groups = pairs = mask_changes = output_changes = calibrated = 0
    for n in range(1, 7):
        for c in range(1, n + 1):
            calibration(n, c)
            calibrated += 1
            by_prefix = defaultdict(list)
            budgets = set()
            leaks = 0
            for x in product((-1, 0, 1), repeat=n):
                batch = global_mask(x, c)
                y = outputs(x, batch)
                raw = tuple(v > 0 for v in x)
                capped = online_mask(x, c, False)
                filled = online_mask(x, c, True)
                budgets.add(sum(raw))
                positives = [i for i, v in enumerate(x) if v > 0]
                fallback = [i for i in reversed(range(n)) if x[i] <= 0]
                check([i for i in range(n) if capped[i]] == positives[:c], "incorrect cap")
                # Forced slots use the last nonpositives if too few positives appear.
                expected = sorted((positives + fallback)[:c])
                check([i for i in range(n) if filled[i]] == expected, "incorrect fill")
                check(sum(filled) == sum(batch) == c, "incorrect exact capacity")
                causal = [(m, outputs(x, m)) for m in (raw, capped, filled)]
                for t in range(1, n):
                    signature = tuple((m[:t], z[:t]) for m, z in causal)
                    by_prefix[x[:t]].append((signature, batch[:t], y[:t]))
                cases += 1
                subsets += comb(n, c)
            check(budgets == set(range(n + 1)), "incomplete threshold counts")
            check(len(by_prefix) == sum(3**t for t in range(1, n)), "missing prefix")
            for prefix, rows in by_prefix.items():
                check(len(rows) == 3 ** (n - len(prefix)), "missing suffix")
                check(len({s for s, _, _ in rows}) == 1, "causal prefix changed")
                groups += 1
                pairs += comb(len(rows), 2)
                mask_changes += unequal_pairs(m for _, m, _ in rows)
                leaks += unequal_pairs(z for _, _, z in rows)
            check((leaks > 0) == (c < n), "unexpected global leakage")
            output_changes += leaks
    print(f"exhaustive cases={cases} subsets={subsets} calibrated_laws={calibrated} "
          f"prefix_groups={groups} suffix_pairs={pairs} "
          f"causal_changes=0 global_mask_changes={mask_changes} "
          f"global_output_changes={output_changes}")


if __name__ == "__main__":
    main()
