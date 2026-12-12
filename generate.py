"""Produce the canonical rational fixtures using only the standard library."""

import argparse
import hashlib
import json
import runpy
from fractions import Fraction
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"


def layouts(head_counts):
    for heads in head_counts:
        for groups in range(1, heads + 1):
            if heads % groups == 0:
                yield heads, groups


def rooflines():
    # Vary one dimension at a time before increasing all four together.
    shapes = (
        (1, 1, 1, 1),
        (7, 1, 1, 1),
        (1, 257, 1, 1),
        (1, 1, 80, 1),
        (1, 1, 1, 4096),
        (32, 131072, 128, 8192),
    )
    machines = ((1, 4), (1, 1), (8, 1), (17, 3), (300 * 10**12, 10**12))
    for heads, groups in layouts((1, 6, 8, 12, 32, 64)):
        for width in (1, 2, 4):
            for batch, context, dim, length in shapes:
                unit = 2 * batch * context * dim
                mqa = unit * width
                mha = mqa * heads
                kv = mqa * groups
                flops = 2 * unit * heads
                ai = Fraction(flops, kv)
                input_width = heads * dim
                projection = input_width * (input_width + 2 * groups * dim)
                weight_bytes = projection * width
                projection_flops = 2 * projection * batch * length
                for peak, bandwidth in machines:
                    ridge = Fraction(peak, bandwidth)
                    compute = Fraction(flops, peak)
                    memory = Fraction(kv, bandwidth)
                    time = max(compute, memory)
                    baseline = max(compute, Fraction(mha, bandwidth))
                    wall = "ridge"
                    if memory > compute:
                        wall = "memory"
                    elif compute > memory:
                        wall = "compute"
                    yield dict(
                        B=batch, S=context, H=heads, G=groups, d=dim, b=width,
                        L=length, peak=peak, bandwidth=bandwidth,
                        kv=kv, mha=mha, mqa=mqa, flops=flops, ai=ai, ridge=ridge,
                        threshold=width * ridge / 2, time=time, speedup=baseline / time,
                        prefill=ai * length, causal=ai * (length + 1) / 2, wall=wall,
                        weight_bytes=weight_bytes, projection_flops=projection_flops,
                        projection_ai=Fraction(projection_flops, weight_bytes),
                    )


def squared_norm(matrix):
    return sum(value**2 for row in matrix for value in row)


def broadcast(heads, groups, context, dim, uniform):
    # With constant keys, the uniform probabilities are exact softmax values.
    # Otherwise p is a separate rational input to the value product.
    q = [[Fraction((-1)**(h + j) * (h + 2 * j + 1), j + 2)
          for j in range(dim)] for h in range(heads)]
    k = [[[Fraction((-1)**j * (i + 2 + j + (0 if uniform else t * (j + 1))), i + 3)
           for j in range(dim)] for t in range(context)] for i in range(groups)]
    v = [[[Fraction((3 * i + 5 * t + 7 * j) % 23 - 11, j + t + 2)
           for j in range(dim)] for t in range(context)] for i in range(groups)]
    logits, p, y = [], [], []
    for h, query in enumerate(q):
        group = h // (heads // groups)
        logits.append([sum(a * b for a, b in zip(query, key)) for key in k[group]])
        mass = [1 if uniform else h + t + 1 for t in range(context)]
        total = sum(mass)
        row = [Fraction(x, total) for x in mass]
        p.append(row)
        y.append([sum(a * b for a, b in zip(row, col)) for col in zip(*v[group])])
    return dict(
        H=heads, G=groups, S=context, d=dim, q=q, k=k, v=v, logits=logits, p=p, y=y,
        logits_sq=squared_norm(logits), p_sq=squared_norm(p), y_sq=squared_norm(y),
    )


def broadcasts():
    for heads, groups in layouts((1, 6, 8, 12)):
        for context, dim in ((1, 1), (3, 2), (5, 3), (7, 5)):
            yield broadcast(heads, groups, context, dim, True)
            if context > 1:
                yield broadcast(heads, groups, context, dim, False)


def centroid(heads, masses):
    size, rows, cols = len(heads), len(heads[0]), len(heads[0][0])
    total = sum(masses)
    weights = [Fraction(m, total) for m in masses]

    def combine(coefficients):
        return [[sum(c * head[t][j] for c, head in zip(coefficients, heads))
                 for j in range(cols)] for t in range(rows)]

    def error(approximation):
        return sum((head[t][j] - approximation[t][j])**2
                   for head in heads for t in range(rows) for j in range(cols))

    mean = combine([Fraction(1, size)] * size)
    candidate = combine(weights)
    optimum, loss = error(mean), error(candidate)
    return dict(
        g=size, S=rows, d=cols, heads=heads, weights=weights, mean=mean,
        candidate=candidate, loss=loss, optimum=optimum, gap=loss - optimum,
    )


def centroids():
    for size in (1, 2, 3, 4, 8):
        for rows, cols in ((1, 1), (2, 3), (5, 4)):
            heads = [[[Fraction(i**2 + (t - j) * i + t + j - 1, t + 2 * j + 3)
                       for j in range(cols)] for t in range(rows)] for i in range(size)]
            select = [1] + [0] * (size - 1)
            yield centroid(heads, select)
            if size == 1:
                continue
            yield centroid(heads, [1] * size)
            yield centroid(heads, list(range(1, size + 1)))
            yield centroid([heads[0]] * size, select)
            if size == 3:
                # Both a single head and a nonuniform blend attain the mean.
                line = [[[Fraction(t - j + offset, j + 2)
                          for j in range(cols)] for t in range(rows)]
                        for offset in (-1, 0, 1)]
                yield centroid(line, [0, 1, 0])
                yield centroid(line, [1, 2, 1])


def encode(records):
    return b"".join(
        (json.dumps(row, default=str, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for row in records
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    witnesses = runpy.run_path(str(Path(__file__).with_name("witnesses.py")))
    files = {
        "broadcast.jsonl": encode(broadcasts()),
        "centroid.jsonl": encode(centroids()),
        "roofline.jsonl": encode(rooflines()),
        "witnesses.jsonl": encode(witnesses["rows"]()),
    }
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}\n"
        for name, content in sorted(files.items())
    ).encode()
    if args.check:
        if {p.name for p in DATA.iterdir()} != files.keys():
            raise SystemExit("unexpected or missing entries in data/")
        for name, expected in files.items():
            path = DATA / name
            if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
                raise SystemExit(f"regeneration mismatch in data/{name}")
        print("Data and SHA256SUMS match regeneration")
    else:
        DATA.mkdir(exist_ok=True)
        if DATA.is_symlink() or any((DATA / name).is_symlink() for name in files):
            raise SystemExit("refusing to overwrite through a symlink")
        for name, content in files.items():
            (DATA / name).write_bytes(content)


if __name__ == "__main__":
    main()
