"""Construct the exact certificates. The default operation only compares bytes."""

import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
from hashlib import sha256
from itertools import accumulate, combinations_with_replacement, permutations
import json
from math import prod
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = ROOT / "SHA256SUMS"


def law(w):
    total = sum(w)
    return [Q(x, total) for x in w]


def nucleus(w, p):
    return 1 + bisect_left(list(accumulate(w)), p * sum(w))


def minimum(w, tau):
    return sum(x >= tau * w[0] for x in w)


def entropy_power(w):
    """exp(sum(w) * H(w/sum(w))) with the zero terms omitted."""
    total = sum(w)
    return Q(total**total, prod(x**x for x in w if x))


def inverse(w, grid):
    edges = list(accumulate(law(w)))
    return [bisect_right(edges, Q(j, grid)) for j in range(grid)]


def filters():
    for v in range(1, 7):
        for parts in combinations_with_replacement(range(9), v):
            if sum(parts) != 8:
                continue
            w = parts[::-1]
            for r in range(1, 17):
                p, tau = Q(r, 16), Q(17 - r, 16)
                k = 1 + (r - 1) % v
                m, h = nucleus(w, p), minimum(w, tau)
                kept = w[:m]
                q = law(kept) + [Q(0)] * (v - m)
                yield {
                    "weights": w, "k": k, "p": p, "tau": tau,
                    "top_k": law(w[:k]), "nucleus": m, "min_p": h,
                    "k_then_p": nucleus(w[:k], p), "p_then_k": min(m, k),
                    "mass": Q(sum(kept), sum(w)), "law": q,
                    "tv": sum(abs(x - y) for x, y in zip(law(w), q)) / 2,
                    "entropy_powers": [entropy_power(w), entropy_power(kept)],
                    "draws": inverse(kept, sum(kept)),
                }


def typical(w, p):
    # Compare exp(total * |surprisal - entropy|) without logarithms.
    total = sum(w)
    factor = prod(x**x for x in w if x)
    scores = {}
    for i, x in enumerate(w):
        if x:
            ratio = Q(factor, x**total)
            scores[i] = max(ratio, 1 / ratio)
    order = sorted(scores, key=scores.get)
    length = nucleus([w[i] for i in order], p)
    return {"order": order, "scores": [scores[i] for i in order],
            "support": order[:length]}


def temperatures():
    for base in ([5, 3, 2], [4, 2, 2, 1], [3, 2, 1, 0], [2, 1, 1],
                 [3, 3, 1, 0], [1, 1, 1, 1], [1, 0], [1]):
        steps = []
        for beta in (1, 2, 3):
            w = [x**beta for x in base]
            steps.append({"beta": beta, "law": law(w), "entropy_power": entropy_power(w),
                          "nucleus": nucleus(w, Q(3, 4)), "min_p": minimum(w, Q(1, 2)),
                          "typical": typical(w, Q(1, 2))})
        yield {"base": base, "steps": steps}


def flats():
    for v in (1, 2, 3, 7, 16, 31, 128, 1024, 65537):
        w = [1] * v
        for p in (Q(1, 65537), Q(1, 3), Q(1, 2), Q(9, 10), Q(1)):
            yield {"size": v, "p": p, "nucleus": nucleus(w, p), "min_p": minimum(w, p)}


def tie_case(method):
    w = [3, 3, 2, 1] if method == "top_k" else [4, 2, 2, 1]
    outcomes = []
    for perm in permutations(range(len(w))):
        order = sorted(perm, key=w.__getitem__, reverse=True)
        length = 1 if method == "top_k" else nucleus([w[i] for i in order], Q(2, 3))
        selected = order[:length]
        boundary = w[selected[-1]]
        group = [i for i in order if w[i] >= boundary]

        def labelled(tokens):
            return law([x if i in tokens else 0 for i, x in enumerate(w)])

        outcomes.append({"permutation": perm, "naive": labelled(selected),
                         "group": labelled(group)})
    cutoff = {"k": 1} if method == "top_k" else {"p": Q(2, 3)}
    return {"weights": w, **cutoff, "outcomes": outcomes}


def obstructions():
    w, k, p = [5, 3, 2], 2, Q(3, 5)
    a, b = nucleus(w[:k], p), min(k, nucleus(w, p))
    yield "composition", {"weights": w, "k": k, "p": p,
                          "k_then_p": law(w[:a]), "p_then_k": law(w[:b])}
    for name, tau in (("rejected_tail", Q(1, 2)), ("retained_tail", Q(1, 3))):
        # Refine a tail of two equal tokens into four equal children.
        rows = [[12, 8, 4, 4], [12, 8, 2, 2, 2, 2]]
        lengths = [nucleus(row, Q(13, 14)) for row in rows]
        kept = [row[:m] for row, m in zip(rows, lengths)]
        yield name, {"weights": rows, "tau": tau, "p": Q(13, 14),
                     "min_p": [minimum(row, tau) for row in rows],
                     "scaled_min_p": [minimum([7*x for x in row], tau) for row in rows],
                     "nucleus": lengths, "mass": [Q(sum(prefix), 28) for prefix in kept],
                     "head": [law(prefix)[0] for prefix in kept]}
    for method in ("top_k", "top_p"):
        yield method + "_tie", tie_case(method)
    yield "typical", {"weights": w, "p": Q(1, 2),
                      "typical": typical(w, Q(1, 2))["support"],
                      "nucleus": list(range(nucleus(w, Q(1, 2))))}
    yield "unaligned", {"weights": [2, 1], "grid": 2, "draws": inverse([2, 1], 2)}


def encode(records):
    return "".join(json.dumps(row, default=str, separators=(",", ":"), sort_keys=True,
                             allow_nan=False) + "\n" for row in records).encode("ascii")


def build():
    binary32 = runpy.run_path(str(ROOT / "rounding.py"))["generate"]()
    return {"filters.jsonl": encode(filters()), "temperature.jsonl": encode(temperatures()),
            "uniform.jsonl": encode(flats()), "obstructions.jsonl": encode(
                {"case": name, **row} for name, row in obstructions()),
            "rounding.jsonl": encode([binary32])}


def manifest(files):
    return "".join(f"{sha256(raw).hexdigest()}  data/{name}\n"
                   for name, raw in sorted(files.items())).encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace certificates and SHA256SUMS")
    args = parser.parse_args()
    files = build()
    if args.write:
        DATA.mkdir(exist_ok=True)
        for name, raw in files.items():
            (DATA / name).write_bytes(raw)
        MANIFEST.write_bytes(manifest(files))
    if {f.name for f in DATA.iterdir()} != files.keys():
        raise ValueError("certificate inventory mismatch")
    for name, raw in files.items():
        if (DATA / name).read_bytes() != raw:
            raise ValueError(f"regeneration failed for {name}")
    if MANIFEST.read_bytes() != manifest(files):
        raise ValueError("SHA256SUMS does not match the reconstructed files")
    print(f"byte-exact regeneration of {len(files)} files and SHA256SUMS")


if __name__ == "__main__":
    main()
