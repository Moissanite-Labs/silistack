"""Adversarial records with valid JSON, including internally consistent forgeries."""

import json
import sys
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus
import verify


def alter(value):
    """Change one leaf of a nonempty field while preserving the leaf type."""
    if type(value) is list:
        return [alter(value[0]), *value[1:]]
    if type(value) is int:
        return value + 1
    if type(value) is str:
        try:
            return str(F(value) + 1)
        except ValueError:
            return value + "x"
    raise TypeError("unexpected leaf")


def forgeries(obj):
    for field, value in obj.items():
        changed = [value[0] + 5, value[1]] if field == "indices" else alter(value)
        yield "field", {**obj, field: changed}
    kind = obj["kind"]
    if kind == "obs":
        # Feasible for the original support. Recompute both reported numbers
        # with the false update, so a loss-only checker would accept it.
        d = list(map(F, obj["delta"]))
        j = next(i for i in range(len(d)) if i not in obj["pruned"])
        d[j] = -d[j] if d[j] else F(1, 7)
        y = [sum(F(v) * b for v, b in zip(row, d, strict=True)) for row in obj["x"]]
        cost = sum(r * r for r in y) / 2
        yield "feasible", {**obj, "delta": d, "loss": cost, "gap": F(obj["naive"]) - cost}
        yield "noncanonical", {**obj, "loss": "0" + obj["loss"]}
        yield "pivot", {**obj, "pivots": [*obj["pivots"][:-1], "0"]}
    if kind == "mask":
        yield "overflow", {**obj, "code": obj["code"] + obj["m"] ** obj["n"]}
        yield "truncated", {**obj, "values": obj["values"][:-1]}
        yield "type", {**obj, "n": float(obj["n"])}
    if kind == "illegal" and obj["indices"] == [0, 0]:
        for legal in combinations(range(4), 2):
            yield "legal", {**obj, "indices": legal}
    if kind == "policy":
        yield "rank", {**obj, "joint": obj["by_magnitude"]}
    if kind == "ridge":
        yield "null", {**obj, "v": [0, 0, 0]}
    if kind == "drift":
        yield "residual", {**obj, "kkt": ["0", "0"]}


def main():
    verify.verify(corpus.DATA)
    counts = Counter()
    seen = set()
    data = corpus.DATA.read_bytes().splitlines(keepends=True)
    originals = set(data)
    for key, raw in zip(verify.catalogue(), data, strict=True):
        obj = json.loads(raw)
        for category, bad in forgeries(obj):
            trial = (corpus.line(bad) + "\n").encode("ascii")
            if trial in originals or trial in seen:
                raise RuntimeError(f"ineffective or repeated forgery {key} {category}")
            seen.add(trial)
            try:
                verify.check(trial, key)
            except ValueError:
                counts[category] += 1
            else:
                raise SystemExit(f"accepted forgery {key} {category}")
    if len(seen) < 500:
        raise SystemExit("too few distinct corruptions")
    print(f"corruptions rejected {sum(counts.values())}/{len(seen)} {dict(counts)}")


if __name__ == "__main__":
    main()
