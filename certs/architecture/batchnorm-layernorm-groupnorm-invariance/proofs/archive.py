"""Canonical certificate files. Integers are numbers, other rationals are p/q strings."""

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("geometry", "batch", "cancellation")


def modules():
    for name in DOMAINS:
        yield name, run_path(str(ROOT / "proofs" / f"{name}.py"))


def _numbers(data):
    if type(data) is dict and all(type(k) is str for k in data):
        return {k: _numbers(v) for k, v in data.items()}
    if type(data) is list:
        return [_numbers(v) for v in data]
    if type(data) is Fraction:
        return data.numerator if data.denominator == 1 else str(data)
    if type(data) is int:
        return data
    raise ValueError("non-rational value in certificate")


def encode(data):
    return (json.dumps(_numbers(data), indent=2, sort_keys=True) + "\n").encode("ascii")


def _reject(token):
    raise ValueError(f"invalid number {token}")


def _fractions(value):
    if type(value) is dict:
        return {k: _fractions(v) for k, v in value.items()}
    if type(value) is list:
        return [_fractions(v) for v in value]
    if type(value) is int:
        return value
    if type(value) is str and value.count("/") == 1:
        p, q = value.split("/")
        if int(q) > 1:
            return Fraction(int(p), int(q))
    raise ValueError("expected an integer or a reduced fraction")


def decode(raw):
    data = _fractions(json.loads(raw, parse_float=_reject, parse_constant=_reject))
    if encode(data) != raw:
        raise ValueError("non-canonical certificate")
    return data


def manifest(generated):
    """Cover the source tree and derive the data digests from the new bytes."""
    files = dict(generated)
    for pattern in (".gitignore", "LICENSE", "Makefile", "*.md", "*.py",
                    "proofs/*.py", "tests/*.py", "native/*.c", "native/*.h"):
        for path in ROOT.glob(pattern):
            files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    return "".join(f"{sha256(contents).hexdigest()}  {name}\n"
                   for name, contents in sorted(files.items())).encode("ascii")
