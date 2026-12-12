"""Rebuild the finite rational grids without importing the verifier."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
QUARTERS = tuple(Q(i, 4) for i in range(5))
ALPHAS = (*QUARTERS[:-1], Q(4, 5), Q(9, 10), Q(1))
OVERHEADS = (
    (Q(1, 100), Q(0)),
    (Q(1, 20), Q(1, 20)),
    (Q(3, 20), Q(1, 20)),
    (Q(1, 8), Q(1, 8)),
    (Q(1, 2), Q(0)),
    (Q(3, 4), Q(1, 4)),
    (Q(1), Q(1, 4)),
)


def prefix_rows():
    for k in range(5):
        for rates in product(QUARTERS, repeat=k):
            live = Q(1)
            pmf = []
            for rate in rates:
                pmf.append(live * (1 - rate))
                live *= rate
            pmf.append(live)
            mean = sum(tokens * mass for tokens, mass in enumerate(pmf, start=1))
            yield dict(rates=rates, pmf=pmf, mean=mean)


def markov_rows():
    for first, after_yes, after_no in product(QUARTERS, repeat=3):
        both = first * after_yes
        first_only = first * (1 - after_yes)
        second = both + (1 - first) * after_no
        mean = (1 - first) + 2 * first_only + 3 * both
        independent = 1 + first * (1 + second)
        yield dict(first=first, after_yes=after_yes, after_no=after_no,
                   second=second, joint=both, mean=mean,
                   independent=independent, bias=mean - independent)


def distance(p, q):
    return sum(abs(x - y) for x, y in zip(p, q)) / 2


def rejection_rows():
    simplex = [(Q(i, 6), Q(j, 6), Q(6 - i - j, 6))
               for i in range(7) for j in range(7 - i)]
    for p, q in product(simplex, repeat=2):
        accept = [min(Q(1), x / y) if y else Q(0) for x, y in zip(p, q)]
        kept = [y * a for y, a in zip(q, accept)]
        rate = sum(kept)
        extra = [max(Q(0), x - y) for x, y in zip(p, q)]
        norm = sum(extra)
        # With identical distributions the rejection branch is unreachable.
        residual = [x / norm for x in extra] if norm else None
        output = kept if residual is None else [
            z + (1 - rate) * r for z, r in zip(kept, residual)
        ]
        naive = [z + (1 - rate) * x for z, x in zip(kept, p)]
        greedy = [Q(0)] * len(q)
        greedy[q.index(max(q))] = Q(1)
        yield dict(p=p, q=q, accept=accept, rate=rate, residual=residual,
                   output=output, tv=distance(p, q),
                   naive_tv=distance(p, naive), greedy_tv=distance(p, greedy))


def speeds(alpha, c):
    k, mean = 0, Q(1)
    while True:
        yield k, mean, mean / (1 + c * k)
        k += 1
        mean = 1 + alpha * mean


def optimum(alpha, c):
    """Smallest global maximizer and whether it has company."""
    if alpha == 1:
        return (None if c < 1 else 0), c == 1
    # Below unit acceptance the speeds eventually decrease. The first
    # non-increase settles the optimum, even beyond the displayed depths.
    steps = speeds(alpha, c)
    _, _, previous = next(steps)
    for k, _, current in steps:
        if previous >= current:
            return k - 1, previous == current
        previous = current


def depth_rows():
    for alpha, (head, kv) in product(ALPHAS, OVERHEADS):
        c = head + kv
        best, tied = optimum(alpha, c)
        steps = speeds(alpha, c)
        k, mean, speed = next(steps)
        while k <= 12:
            following = next(steps)
            yield dict(alpha=alpha, head=head, kv=kv, k=k, mean=mean,
                       speed=speed, threshold=c * speed, delta=following[2] - speed,
                       best=best, tied=tied)
            k, mean, speed = following


def corpus():
    tables = {
        "depth.jsonl": depth_rows,
        "markov.jsonl": markov_rows,
        "prefix.jsonl": prefix_rows,
        "rejection.jsonl": rejection_rows,
    }
    files = {}
    manifest = []
    for name, rows in tables.items():
        lines = (json.dumps(row, default=str, sort_keys=True, separators=(",", ":"))
                 for row in rows())
        content = "".join(line + "\n" for line in lines).encode("ascii")
        files[name] = content
        manifest.append(f"{sha256(content).hexdigest()}  {name}\n")
    files["SHA256SUMS"] = "".join(manifest).encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare bytes (default)")
    mode.add_argument("--write", action="store_true", help="replace generated files")
    args = parser.parse_args()
    files = corpus()
    if args.write:
        DATA.mkdir(exist_ok=True)
        for name, content in files.items():
            (DATA / name).write_bytes(content)
    for name, expected in files.items():
        path = DATA / name
        if not path.is_file() or path.read_bytes() != expected:
            raise SystemExit(f"missing or changed file: data/{name}")
    extra = sorted(path.name for path in DATA.glob("*.jsonl") if path.name not in files)
    if extra:
        raise SystemExit(f"unexpected JSONL files: {extra}")
    print("Reproduced", ", ".join(files))


if __name__ == "__main__":
    main()
