"""Canonical JSON for exact certificates. A fraction is a reduced p/q string."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FILES = ("winograd", "strassen", "rounding")


def _encode(x):
    if type(x) is Fraction:
        return f"{x.numerator}/{x.denominator}"
    raise TypeError("expected rational data")


def _format(x, level=0):
    # Keep a row of a matrix on one line.
    if isinstance(x, (list, dict)) and x:
        indent = "  " * level
        if type(x) is dict:
            parts = [json.dumps(k) + ": " + _format(v, level+1)
                     for k, v in sorted(x.items())]
            brackets = "{}"
        elif any(isinstance(v, (list, dict)) for v in x):
            parts = [_format(v, level+1) for v in x]
            brackets = "[]"
        else:
            return json.dumps(x, default=_encode, allow_nan=False)
        return (brackets[0] + "\n" + ",\n".join(indent + "  " + p for p in parts)
                + "\n" + indent + brackets[1])
    return json.dumps(x, default=_encode, allow_nan=False)


def _decode(x):
    if type(x) is dict:
        return {k: _decode(v) for k, v in x.items()}
    if type(x) is list:
        return [_decode(v) for v in x]
    if type(x) is str:
        return Fraction(x) if re.fullmatch(r"-?[0-9]+/[1-9][0-9]*", x) else x
    if type(x) is int:
        return x
    raise ValueError("expected exact certificate values")


def reject_number(token):
    raise ValueError("invalid numeric token " + token)


def serialise(data):
    return (_format(data) + "\n").encode("ascii")


def parse(raw):
    doc = _decode(json.loads(raw, parse_float=reject_number, parse_constant=reject_number))
    if serialise(doc) != raw:
        raise ValueError("non-canonical certificate")
    return doc


def manifest(files):
    return "".join(f"{sha256(files[name]).hexdigest()}  certificates/{name}.json\n"
                   for name in sorted(files)).encode("ascii")
