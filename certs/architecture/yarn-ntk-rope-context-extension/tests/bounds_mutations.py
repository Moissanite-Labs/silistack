"""Alter every scalar, then challenge numerical checks with coherent faults."""

from fractions import Fraction as F
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = spec_from_file_location(name, ROOT / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("ascii")


def perturb(tree, root):
    for key in (tree if isinstance(tree, dict) else range(len(tree))):
        value = tree[key]
        if isinstance(value, (list, dict)):
            yield from perturb(value, root)
        else:
            tree[key] = value ^ 1 if type(value) is int else str(F(value) + 1)
            yield encode(root)
            tree[key] = value


def corrupt(raw):
    data = json.loads(raw)
    yield from perturb(data, data)
    yield encode({**data, "extra": 1})
    yield encode({**data, "temperature": data["temperature"][::-1]})
    yield encode({**data, "aliases": data["aliases"][:-1]})
    yield raw.replace(b'"aliases":', b'"aliases": [], "aliases":', 1)
    for token in (b"true", b"null", b"17408.0", b"NaN"):
        yield raw.replace(b"17408", token, 1)
    yield raw[:-1]
    yield raw[:-3]
    yield raw.replace(b'"1/32768"', b'"2/65536"', 1)
    for key in ("log", "inverse_temperature", "extended_entropy", "scaled_entropy"):
        row = data["temperature"][9]
        left, right = map(F, row[key])
        # Shift both endpoints by one grid step, preserving width and order.
        shifted = [str(right), str(2 * right - left)]
        with patch.dict(row, {key: shifted}):
            yield encode(data)


def faulty_computations(g):
    word, entropy, exponential = g.word, g.entropy, g.exponential
    log, temperature = g.logarithm, g.temperature

    def ties_up(x, w, b):
        # A tiny positive bias moves only halfway cases to a different side.
        return word(x + F(1, 2**32) if w == 10 else x, w, b)

    def unsquared(s):
        row = temperature(s)
        a, b = log(F(s))
        row["inverse_temperature"] = g.cell(1 + a / 10, 1 + b / 10, 20)
        return row

    cases = (
        ("word", lambda x, w, b: word(x, w, b + (w == 23)), "exact binary32"),
        ("word", ties_up, "binary16 rounding"),
        ("exponential", lambda x: exponential(x / 2), "entropy"),
        ("entropy", lambda n, a, b: entropy(n + 1, a, b), "entropy"),
        ("logarithm", lambda x: tuple(y * F(99, 100) for y in log(x)), "entropy"),
        ("temperature", unsquared, "temperature"),
    )
    for name, fault, diagnostic in cases:
        with patch.object(g, name, fault):
            yield g.generate(), diagnostic


def main():
    generator, verifier = load("generate_bounds"), load("verify_bounds")
    raw = (ROOT / "data" / "bounds.json").read_bytes()
    verifier.verify(raw)
    seen = {raw}

    def reject(blob, diagnostic=""):
        if blob in seen:
            raise RuntimeError("ineffective or repeated mutation")
        seen.add(blob)
        try:
            verifier.verify(blob)
        except ValueError as exc:
            if diagnostic not in str(exc):
                raise
        else:
            raise RuntimeError("accepted mutated bounds")

    for blob in corrupt(raw):
        reject(blob)
    files = len(seen) - 1
    for blob, diagnostic in faulty_computations(generator):
        reject(blob, diagnostic)
    total = len(seen) - 1
    print(f"PASS bounds mutations files={files} arithmetic={total-files} killed={total}/{total}")


if __name__ == "__main__":
    main()
