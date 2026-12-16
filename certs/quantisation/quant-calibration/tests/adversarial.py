"""Targeted verifier mutants and a separate bank of corrupted JSON records."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus
import lattice


def mutations():
    # Remove one directed comparison at a time. x = 5r/8 for the omitted
    # root r lies across that facet and strictly inside all other half-spaces.
    # The false code is zero. Its best remaining gap is 2 - 2*(5/8).
    killed = 0
    for n, count in ((4, 24), (8, 240)):
        roots = lattice.ROOTS[n]
        if len(set(roots)) != count or len(roots) != count:
            raise AssertionError("invalid root set")
        for i, r in enumerate(roots):
            x = [Q(5*a, 16) for a in r]
            forgery = {"kind": "lattice", "scale": 1, "code2": [0]*n, "x": list(map(str, x)),
                       "energy": "25/32", "distance2": "25/32", "shell": "0",
                       "gap": "3/4", "ties": 0, "shadow": None}
            # A kill requires a differential. First demonstrate mutant acceptance.
            with patch.dict(lattice.ROOTS, {n: roots[:i] + roots[i+1:]}):
                lattice.verify(forgery)
            try:
                lattice.verify(forgery)
            except ValueError as exc:
                if str(exc) != "strictly closer neighbor":
                    raise
                killed += 1
            else:
                raise AssertionError(f"omitted inequality undetected for {r}")
    return killed


def _leaves(obj, path=()):
    if type(obj) is dict:
        for key, value in obj.items():
            yield from _leaves(value, (*path, key))
    elif type(obj) is list:
        for i, value in enumerate(obj):
            yield from _leaves(value, (*path, i))
    else:
        yield path, obj


def corruptions(record):
    for key in record:
        reduced = record.copy()
        del reduced[key]
        yield reduced
    yield dict(record, extra=False)
    kind = record["kind"]
    # Perturb claimed outputs and intermediate witnesses in their own domains.
    # Leave the design fixed. Changing inputs could describe a different valid case.
    claims = {
        "hessian": "h null lower pivots block_lower block_diagonal inverse steps quantized loss binary64",
        "gauge": "target uniform scaled pareto bound",
        "lattice": "energy shell gap ties distance2 shadow",
        "ternary": "y masks signs",
    }
    keys = claims[kind].split()
    for path, value in _leaves(record):
        if path[0] not in keys:
            continue
        if path[0] in ("masks", "signs"):
            for bit in range(len(value) * 4):
                raw = bytearray.fromhex(value)
                raw[bit//8] ^= 1 << (bit % 8)
                yield dict(record, **{path[0]: raw.hex()})
            continue
        changed = deepcopy(record)
        node = changed
        for key in path[:-1]:
            node = node[key]
        if type(value) is int:
            new = value + 1
        elif value is None:
            new = {}
        else:
            try:
                new = str(Q(value) + 1)
            except ValueError:
                new = "invalid"
        node[path[-1]] = new
        yield changed


def corruption_bank():
    seen = set()
    rejected = Counter()
    for line in corpus.DEFAULT.read_text(encoding="utf-8").splitlines():
        record = corpus.parse(line)
        corpus.check(record)
        for bad in corruptions(record):
            wire = json.dumps(bad, sort_keys=True, separators=(",", ":"))
            if wire in seen:
                raise AssertionError("duplicate corruption")
            seen.add(wire)
            try:
                corpus.check(corpus.parse(wire))
            except ValueError:
                rejected[record["kind"]] += 1
            else:
                raise AssertionError(f"accepted corrupted {record['kind']} record: {wire}")
    if sum(rejected.values()) < 500 or set(rejected) != set(corpus.FAMILIES):
        raise AssertionError("incomplete corruption bank")
    return rejected


if __name__ == "__main__":
    count = mutations()
    print(f"verifier mutants killed {count}/264")
    results = corruption_bank()
    n = sum(results.values())
    print(f"corruptions rejected {n}/{n} {dict(results)}")
