"""Generate canonical certificates from exact, materialized distributions."""

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import combinations
from math import lcm
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASES = (Fraction(2), Fraction(3, 2), Fraction(3), Fraction(5, 4))


def normalize(weights):
    total = sum(weights)
    return [Fraction(w, total) for w in weights]


def row(base, logits, shift, target, smooth, direction, competitor, chunks):
    terms = [base**z for z in logits]
    p = normalize(terms)
    q = p if competitor is None else competitor
    gradient = [pi - yi for pi, yi in zip(p, target)]
    # Assemble the weighted graph Laplacian one edge at a time.
    hessian = [[Fraction(0)] * len(p) for _ in p]
    for i, j in combinations(range(len(p)), 2):
        weight = p[i] * p[j]
        hessian[i][i] += weight
        hessian[j][j] += weight
        hessian[i][j] -= weight
        hessian[j][i] -= weight
    first = sum(pi * v for pi, v in zip(p, direction))
    second = sum(pi * v**2 for pi, v in zip(p, direction))
    # Removing the logarithm and clearing the target denominators keeps
    # the entire loss witness rational, even for fractional labels.
    d = lcm(*(yi.denominator for yi in target))
    power = sum(int(d * yi) * zi for yi, zi in zip(target, logits))
    return {
        "b": base, "z": logits, "shift": shift, "y": target, "smooth": smooth,
        "v": direction, "q": q, "chunks": chunks, "p": p, "g": gradient,
        "H": hessian, "quad": second - first**2,
        "brier_gap": sum((qi - pi)**2 for qi, pi in zip(q, p)),
        "loss_power": sum(terms)**d / base**power,
    }


def partition(width, variant):
    indices = list(range(width))
    if variant == 0:
        return [indices]
    if variant == 1:
        return [indices[::2], indices[1::2]]
    if variant == 2:
        indices.reverse()
    if variant == 3:
        indices = indices[1::2] + indices[::2]
    # At width 17 the four chunks have respective sizes 2, 3, 5, 7.
    return [part for part in (indices[:2], indices[2:5], indices[5:10], indices[10:])
            if part]


def rows():
    # Include the degenerate Hessian, two exact smoothing optima, and a
    # nearly one-hot prediction with a nonzero smoothed gradient.
    for logits, epsilon in [([0], 0), ([1, 0, 0], Fraction(3, 4)),
                            ([4] * 5, 1), ([30, -1, -1], Fraction(1, 4))]:
        width = len(logits)
        y = [Fraction(epsilon, width)] * width
        y[0] += 1 - epsilon
        yield row(Fraction(2), logits, -19, y, [0, Fraction(epsilon)],
                  [Fraction(i) for i in range(width)], None,
                  [[i] for i in range(width)] if width <= 3 else partition(width, 1))

    for k, width in enumerate((2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 17, 19)):
        for variant in range(5):
            base = BASES[(k + variant) % len(BASES)]
            indices = range(width)
            z = [(i * (i + variant + 2) + width) % 7 - 3 for i in indices]
            shift = (-1)**(k + variant) * (13 + k + variant)
            if variant < 3:
                label = (2 * variant + k) % width
                epsilon = (Fraction(0), Fraction(1, 10), Fraction(2, 3))[variant]
                y = [epsilon / width] * width
                y[label] += 1 - epsilon
                smooth = [label, epsilon]
            else:
                y = normalize([(i + k) % 5 + (variant - 3) for i in indices])
                smooth = None
            v = ([Fraction(-2, 3)] * width if variant == 1 else
                 [Fraction((3 * i + k) % 11 - 5, 1 + variant) for i in indices])
            q = None if variant == 3 else normalize([1 + (2 * i + k) % 7 for i in indices])
            yield row(base, z, shift, y, smooth, v, q, partition(width, variant))


def batch_record(base, batches):
    width = len(batches[0][0][0])
    counts, sums = [], []
    for batch in batches:
        count = 0
        total = [Fraction(0)] * width
        for logits, label in batch:
            if label == -100:
                continue
            count += 1
            p = normalize([base**z for z in logits])
            for i, pi in enumerate(p):
                total[i] += pi - (i == label)
        counts.append(count)
        sums.append(total)
    n = sum(counts)
    global_mean = [sum(col) / n for col in zip(*sums)] if n else None
    naive_mean = bias = None
    if all(counts):
        naive_mean = [sum(g / c for g, c in zip(col, counts)) / len(batches)
                      for col in zip(*sums)]
        bias = [u - v for u, v in zip(naive_mean, global_mean)]
    return {"b": base, "batches": batches, "counts": counts, "sums": sums,
            "global_mean": global_mean, "naive_mean": naive_mean, "bias": bias}


def batch_cases():
    left, right, masked = ([0, 0], 0), ([0, 0], 1), ([0, 0], -100)
    for batches in (
        [[left, masked], [right, right, masked, right]],
        [[left, masked], [right, masked]],
        [[left], [left, left, masked, left]],
        [[masked], [right, left, right]],
        [[masked], [masked, masked]],
    ):
        yield batch_record(Fraction(2), batches)

    for k in range(13):
        width = 2 + k % 6
        batches = []
        for j in range(2 + k % 4):
            batch = []
            for t in range(3 + j):
                z = [((i + 1) * (j + 2) + k + t) % 9 - 4 for i in range(width)]
                label = -100 if t == j else (t + k + j) % width
                batch.append((z, label))
            batches.append(batch)
        yield batch_record(BASES[k % len(BASES)], batches)


def format_fraction(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f"unsupported value of type {type(value).__name__}")


def encode(records):
    lines = [json.dumps(record, sort_keys=True, separators=(",", ":"),
                        allow_nan=False, default=format_fraction) for record in records]
    return ("\n".join(lines) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare generated bytes to disk without writing")
    args = parser.parse_args()
    outputs = {"data/rows.jsonl": encode(rows()),
               "data/batches.jsonl": encode(batch_cases())}
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {path}\n"
                   for path, data in sorted(outputs.items()))
    outputs["SHA256SUMS"] = sums.encode("ascii")
    if args.check:
        for path in (ROOT / "data").glob("*.jsonl"):
            if path.relative_to(ROOT).as_posix() not in outputs:
                raise SystemExit(f"unexpected certificate file {path.name}")
        for name, data in outputs.items():
            path = ROOT / name
            if not path.is_file() or path.read_bytes() != data:
                raise SystemExit(f"missing or stale certificate file {name}")
    else:
        (ROOT / "data").mkdir(exist_ok=True)
        for name, data in outputs.items():
            (ROOT / name).write_bytes(data)


if __name__ == "__main__":
    main()
