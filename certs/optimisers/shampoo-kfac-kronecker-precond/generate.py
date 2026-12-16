"""Build one canonical table per mathematical domain."""

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # Resolve siblings relative to this file in isolated mode.

import algebra
import fisher
import precision
import shampoo
from exact import Q, require

SUITES = (algebra, fisher, precision, shampoo)
DATA = ROOT.joinpath("certificates")
MANIFEST = ROOT.joinpath("SHA256SUMS")


def number(value):
    if isinstance(value, Q):
        return value.numerator if value.denominator == 1 else str(value)
    raise TypeError("invalid numeric type")


def encode(suite, records):
    rows = {name: {"kind": suite.KINDS[name], "evidence": evidence}
            for name, evidence in records.items()}
    text = json.dumps(rows, sort_keys=True, indent=2, default=number, allow_nan=False)
    # Keep each row of a matrix on one line.
    compact = re.sub(r'\[([^\[\]{}]+)\]', lambda m: '[' + ' '.join(m[1].split()) + ']', text)
    return (compact + "\n").encode("ascii")


def render():
    tables = {}
    for suite in SUITES:
        records = suite.generate()
        suite.verify(records)
        tables[suite.__name__ + ".json"] = encode(suite, records)
    return tables


def manifest(tables):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  certificates/{name}\n"
                   for name, data in sorted(tables.items())).encode("ascii")


def main():
    tables = render()
    if sys.argv[1:] == ["--write"]:
        DATA.mkdir(exist_ok=True)
        for name, data in tables.items():
            DATA.joinpath(name).write_bytes(data)
        MANIFEST.write_bytes(manifest(tables))
    else:
        require(len(sys.argv) == 1, "usage: generate.py [--write]")
    sys.stdout.buffer.write(manifest(tables))


if __name__ == "__main__":
    main()
