"""Forge canonical records with false claims, plus structural and byte errors."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import records


def perturb(x):
    if type(x) is int:
        return x ^ 1
    if type(x) is str:
        return str(Fraction(x) / 2) if Fraction(x) else "1/7"
    if type(x) is list and x:
        return [*x[:-1], perturb(x[-1])]
    raise RuntimeError("unhandled proof shape")


def corrupt(obj):
    # Each field of every proof. Preserve JSON types and reduced fractions.
    for field in obj["proof"]:
        forgery = deepcopy(obj)
        forgery["proof"][field] = perturb(obj["proof"][field])
        yield "false_claim", records.encode(forgery)
    case = obj["input"]
    if obj["kind"] == "attention":
        for i in range(len(case["parents"])):
            for bit in {0, i, len(case["parents"])}:
                forgery = deepcopy(obj)
                forgery["input"]["masks"][i] ^= 1 << bit
                yield "mask", records.encode(forgery)
        for field, value in (("parents", 0), ("tokens", False), ("masks", True)):
            forgery = deepcopy(obj)
            forgery["input"][field][0] = value
            yield "topology", records.encode(forgery)
    if obj["kind"] == "allocation":
        for field, value in (("budget", -1), ("costs", [0, 0]), ("laws", [True])):
            forgery = deepcopy(obj)
            forgery["input"][field] = value
            yield "budget_or_law", records.encode(forgery)
    if obj["kind"] == "coupling":
        forgery = deepcopy(obj)
        forgery["input"]["q"][-1] = "2"
        yield "invalid_simplex", records.encode(forgery)
        if case["p"] != case["q"]:
            forgery = deepcopy(obj)
            forgery["input"] = {"p": case["q"], "q": case["p"]}
            yield "swapped_laws", records.encode(forgery)
    if obj["kind"] == "chain" and (case["alpha"] != "0" or case["k"] == 0):
        for value in (True, -1, 129):
            forgery = deepcopy(obj)
            forgery["input"]["k"] = value
            yield "depth", records.encode(forgery)


def malformed():
    valid = records.issue("chain", {"alpha": "1/3", "k": 1})
    for replacement in (b'1.0', b'1e0', b'NaN', b'Infinity', b'null', b'true', b'[]'):
        yield valid.replace(b'"k":1', b'"k":' + replacement)
    for alpha in (b"01/3", b"2/6", b"1/0", b"-1", b"0.5", b" 1/2", b"9" * 31):
        yield valid.replace(b"1/3", alpha)
    yield valid.replace(b'"k":1', b'"k":0,"k":1')
    yield valid.replace(b'"proof"', b'"extra":1,"proof"')
    yield valid.replace(b'"chain"', b'"unknown"')
    yield valid.replace(b'"k":1', b'"K":1')
    yield valid.replace(b'"expected":"4/3"', b'"expected":true')
    yield valid.replace(b'"alpha"', b'"\\u0061lpha"')
    yield valid + valid
    yield valid[:-1]
    yield b" " + valid
    yield b"\xff"
    yield b"[" * 1500 + b"]" * 1500
    yield b" " * (records.MAX_LINE + 1)
    yield b""


def main():
    counts, seen = Counter(), set()

    def reject(category, line):
        if line in seen:
            raise RuntimeError(f"duplicate corruption in {category}")
        seen.add(line)
        try:
            records.verify(line)
        except ValueError:
            counts[category] += 1
        else:
            raise RuntimeError(f"accepted {category} corruption")

    with records.CORPUS.open("rb") as stream:
        for line in stream:
            records.verify(line)
            for category, forgery in corrupt(json.loads(line)):
                reject(category, forgery)
    for line in malformed():
        reject("encoding_or_schema", line)
    if len(seen) < 500:
        raise RuntimeError("insufficient corruptions")
    print(f"corruptions rejected={len(seen)}/{len(seen)}",
          *(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
