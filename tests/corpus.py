"""Recreate the finite certificate corpus or require byte-for-byte equality."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import attention
import records


def normalize(weights):
    weights = list(weights)
    total = sum(weights)
    return [str(Fraction(x, total)) for x in weights]


def trees():
    yield [-1]
    yield [-1, 0]
    yield [-1, 0, 0, 1, 2, 1, 3, 4]
    yield [-1, 0, 0, 0, 0, 0, 0, 0, 0]
    yield list(range(-1, 9))
    for key in range(5, 16):
        yield [-1] + [(17 * key + i * i + i // 2) % i for i in range(1, key + 1)]


def contexts(parents, key):
    tokens, laws = [0] * len(parents), []
    for i in range(len(parents)):
        children = [j for j, p in enumerate(parents) if p == i]
        if not children:
            laws.append(None)
            continue
        for token, child in enumerate(children):
            tokens[child] = token
        # One extra symbol allows accepted but unexpanded alternatives.
        n = len(children) + 1
        p = normalize(1 + (i + key + 5 * j) % 11 for j in range(n))
        q = normalize(1 + (2 * i + 3 * key + j) % 7 for j in range(n))
        laws.append([p, q])
    return tokens, laws


def generate():
    grid = [normalize([x, y, 4 - x - y]) for x in range(5) for y in range(5 - x)]
    for p, q in product(grid, repeat=2):
        yield records.issue("coupling", {"p": p, "q": q})
    for a, b in [([1], [1]), ([1, 2, 3, 4], [5, 0, 1, 1]),
                 ([1, 10**24], [10**24 - 1, 2])]:
        yield records.issue("coupling", {"p": normalize(a), "q": normalize(b)})
    for alpha, k in product(("0", "1/7", "1/2", "2/3", "7/8", "999/1000", "1"),
                            (0, 1, 2, 8, 32)):
        yield records.issue("chain", {"alpha": alpha, "k": k})
    for key, parents in enumerate(trees()):
        tokens, laws = contexts(parents, key)
        costs = [0] + [1 + ((i + key) % 3 if key % 2 else 0) for i in range(1, len(parents))]
        yield records.issue("allocation", {"parents": parents, "tokens": tokens, "laws": laws,
                                           "costs": costs, "budget": (sum(costs) + 1) // 2})
        yield records.issue("attention", {"parents": parents, "tokens": tokens,
                                          "masks": attention.ancestor_masks(parents)})
    for name in ("unnormalized", "greedy", "stale", "binary32", "bf16"):
        yield records.issue("obstruction", {"name": name})


if __name__ == "__main__":
    rows = list(generate())
    if len(rows) != 300 or len(set(rows)) != len(rows):
        raise RuntimeError("unexpected record count or duplicate")
    data = b"".join(rows)
    if sys.argv[1:] == ["--write"]:
        records.CORPUS.write_bytes(data)
    elif sys.argv[1:] or records.CORPUS.read_bytes() != data:
        raise SystemExit("expected the canonical corpus (regenerate with --write)")
    print(f"unique records={len(rows)} bytes={len(data)}")
