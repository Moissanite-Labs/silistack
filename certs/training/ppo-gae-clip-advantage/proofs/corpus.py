"""Canonical JSON codec shared by the writer and the read-only checker."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

from proofs import advantage, moments, ratio

ROOT = Path(__file__).resolve().parents[1]
SUMS = ROOT / "SHA256SUMS"
DOMAINS = {"advantage": advantage, "moments": moments, "ratio": ratio}
RATIONAL = re.compile(r"-?[0-9]+/[0-9]+")


def path(domain):
    return ROOT / "certificates" / (domain + ".json")


def encode(value):
    if type(value) is Fraction:
        return f"{value.numerator}/{value.denominator}"
    if type(value) is int:
        return value
    if type(value) is str and not RATIONAL.fullmatch(value):
        return value
    if type(value) is list:
        return [encode(x) for x in value]
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: encode(x) for k, x in value.items()}
    raise TypeError(f"unrepresentable value {value!r}")


def decode(value):
    if type(value) is str and RATIONAL.fullmatch(value):
        return Fraction(value)
    if type(value) is list:
        return [decode(x) for x in value]
    if type(value) is dict:
        return {k: decode(x) for k, x in value.items()}
    return value


def forbidden_number(token):
    raise ValueError(f"non-integer JSON number {token}")


def serialise(records):
    return (json.dumps(encode(records), sort_keys=True, indent=2, ensure_ascii=False)
            + "\n").encode("utf-8")


def parse(blob):
    raw = json.loads(blob.decode("utf-8"), parse_float=forbidden_number,
                     parse_constant=forbidden_number)
    records = decode(raw)
    # Also rejects duplicate keys, unreduced fractions and trailing data.
    if serialise(records) != blob:
        raise ValueError("non-canonical certificate")
    if type(records) is not list or not records:
        raise ValueError("empty or malformed corpus")
    for record in records:
        if (type(record) is not dict or set(record) != {"name", "kind", "witness"}
                or type(record["name"]) is not str or not record["name"]
                or record["kind"] not in ("theorem", "counterexample")
                or type(record["witness"]) is not dict or not record["witness"]):
            raise ValueError("invalid record")
    return records


def manifest(blobs):
    return "".join(f"{sha256(blobs[key]).hexdigest()}  certificates/{key}.json\n"
                   for key in sorted(DOMAINS)).encode("ascii")
