"""Require rejection of altered rows and deliberately broken computations."""

from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = spec_from_file_location(name, ROOT / f"verify_{name}.py")
    verifier = module_from_spec(spec)
    spec.loader.exec_module(verifier)
    return verifier


def encode(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def change(value):
    if isinstance(value, int):
        return value ^ 1
    if isinstance(value, str):
        return str(Fraction(value) + 1)
    if isinstance(value, list):
        return [change(value[0]), *value[1:]]
    raise TypeError(value)


def corruptions(name, lines):
    # Use a nontrivial ring and a rational head with no null fields.
    index = 0 if name == "bias" else 46
    row = json.loads(lines[index])

    def replace(i, alteration):
        return b"".join([*lines[:i], encode({**json.loads(lines[i]), **alteration}), *lines[i+1:]])

    for key, value in row.items():
        yield key, replace(index, {key: change(value)})
    if name == "bias":
        radical = json.loads(lines[12])
        for key in ("slope", "span", "ratio", "crossover", "bias"):
            yield f"{key} radical", replace(12, {key: [radical[key][0], 0]})
        for key in ("stride", "z", "tail", "bits"):
            yield f"spurious {key}", replace(12, {key: row[key]})
        yield "unreduced", replace(0, {"slope": ["2/8", 0]})
        yield "delayed loss", replace(0, {"first_loss": 14})
        yield "rounded slope", replace(12, {"slope": ["707/1000", 0]})
    else:
        yield "leaked path", replace(46, {"paths": [*row["paths"][:-1], 1]})
        yield "evicted sink retained", replace(46, {"sink": [9, 10, 10]})
        yield "slot reversal", replace(46, {"slots": row["slots"][::-1]})
    first = json.loads(lines[0])
    unit = "head" if name == "bias" else "s"
    yield "boolean for one", replace(0, {unit: True})
    yield "float for one", replace(0, {unit: 1.0})
    yield "unknown key", replace(0, {"extra": 1})
    del first[unit]
    yield "missing key", encode(first) + b"".join(lines[1:])
    original = b"".join(lines)
    yield "duplicate key", b'{"' + unit.encode() + b'":1,' + original[1:]
    yield "duplicate row", lines[0] + original
    yield "reordered", b"".join([lines[1], lines[0], *lines[2:]])
    yield "truncated", lines[0][:-2]
    yield "extra row", original + lines[0]
    yield "invalid byte", b"\xff" + original
    yield "missing first row", original[len(lines[0]):]
    yield "wrong line ending", original.replace(b"\n", b"\r\n", 1)


def check_files(name, verifier, scratch):
    # Bypass the manifest so mathematical verification must stand on its own.
    source = ROOT / "data" / f"{name}.jsonl"
    lines = source.read_bytes().splitlines(keepends=True)
    verifier.verify(source)
    seen = set()
    for label, data in corruptions(name, lines):
        if data in seen:
            raise RuntimeError(f"redundant {name} mutation {label}")
        seen.add(data)
        scratch.write_bytes(data)
        try:
            verifier.verify(scratch)
        except ValueError:
            continue
        raise RuntimeError(f"accepted {name} mutation {label}")
    return len(seen)


def check_faults(bias, window):
    matrix, binary32 = bias.matrix, bias.binary32
    layer, block = window.apply_layer, window.residual_block

    def absolute(c, start, length):
        result = matrix(c, start, length)
        result[0][0] += start
        return result

    def noncausal(rows, paths):
        result = layer(rows, paths)
        if len(result) > 1:
            result[0][-1] += 1
        return result

    def leakage(values, rows):
        result = block(values, rows)
        result[-1] += values[0]
        return result

    def wrong_precision(value):
        return float(value) if abs(value) > 1 else binary32(value)

    # Demand the intended diagnostic. A crash or an unrelated exception fails.
    cases = (
        (bias, "matrix", absolute, "large translation"),
        (bias, "binary32", wrong_precision, "absorption"),
        (bias, "binomial_times", lambda *_: {}, "geometric sum"),
        (window, "apply_layer", noncausal, "local path multiplicity"),
        (window, "coefficient", lambda *_: 0, "local path multiplicity"),
        (window, "residual_block", leakage, "sensitivity support"),
    )
    for verifier, name, fault, expected in cases:
        with patch.object(verifier, name, fault):
            try:
                verifier.verify(ROOT / "data" / f"{verifier.__name__}.jsonl")
            except ValueError as error:
                if expected not in str(error):
                    raise
            else:
                raise RuntimeError(f"missed fault in {name}")
    return len(cases)


def main():
    bias, window = load("bias"), load("window")
    with TemporaryDirectory() as temp:
        scratch = Path(temp) / "candidate.jsonl"
        n = check_files("bias", bias, scratch)
        m = check_files("window", window, scratch)
    faults = check_faults(bias, window)
    print(f"PASS Python mutations bias={n} window={m} faults={faults} rejected={n+m+faults}")


if __name__ == "__main__":
    main()
