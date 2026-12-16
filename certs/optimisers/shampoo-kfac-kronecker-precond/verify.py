"""Read and verify the committed tables, then reproduce their exact bytes."""

import ast
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from exact import Q, require
from generate import DATA, MANIFEST, SUITES, encode, manifest, render
from mutations import change_formulas, corrupt


def check_sources():
    for path in ROOT.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=path.name)):
            if isinstance(node, (ast.Assert, ast.Div)):
                raise ValueError(f"unchecked division or removable test in {path.name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
                raise ValueError(f"inexact constant in {path.name}")
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in {"float", "complex"}:
                raise ValueError(f"inexact conversion in {path.name}")


def reject_number(token):
    raise ValueError(f"inexact JSON number: {token}")


def evidence(value):
    if type(value) is int:
        return value
    if isinstance(value, list):
        return [evidence(item) for item in value]
    if isinstance(value, dict):
        return {key: evidence(item) for key, item in value.items()}
    require(isinstance(value, str) and re.fullmatch(r"-?[0-9]+/[1-9][0-9]*", value),
            "expected an integer or rational")
    return Q(value)


def decode(suite, data):
    rows = json.loads(data, parse_float=reject_number, parse_constant=reject_number)
    require({key: row["kind"] for key, row in rows.items()} == suite.KINDS, "claim inventory")
    records = {name: evidence(row["evidence"]) for name, row in rows.items()}
    require(encode(suite, records) == data, "non-canonical certificate")
    return records


def main():
    check_sources()
    names = {suite.__name__ + ".json" for suite in SUITES}
    require({p.name for p in DATA.iterdir()} == names, "unexpected table inventory")
    tables = {name: DATA.joinpath(name).read_bytes() for name in names}
    counts = Counter()
    fields = formulas = 0
    for suite in SUITES:
        records = decode(suite, tables[suite.__name__ + ".json"])
        suite.verify(records)
        counts.update(suite.KINDS.values())
        fields += corrupt(suite, records)
        formulas += change_formulas(suite, records)
    require(tables == render(), "regenerated tables differ")
    require(MANIFEST.read_bytes() == manifest(tables), "SHA256SUMS differs")
    print(f"Verified {counts['theorem']} theorem records and "
          f"{counts['counterexample']} counterexamples. Regeneration and SHA256SUMS passed.")
    print(f"Python mutations killed: {fields+formulas}/{fields+formulas} "
          f"({fields} fields, {formulas} formula changes)")


if __name__ == "__main__":
    main()
