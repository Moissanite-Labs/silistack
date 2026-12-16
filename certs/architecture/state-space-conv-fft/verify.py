#!/usr/bin/env python3
"""Generate or verify the complete corpus. Verification never writes certificates."""

import argparse
import copy
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = ROOT / "SHA256SUMS"
sys.path.insert(0, str(ROOT / "certs"))

import field
import rational
import scan
import stability


def check(condition, message):
    if not condition:
        raise ValueError(message)


def generate():
    tables = rational.generate() | scan.generate() | stability.generate()
    for row in tables["lti.jsonl"]:
        row["y_mod"] = list(map(field.residue, row["y"]))
    for row in tables["wrap.jsonl"]:
        row["residual_mod"] = list(map(field.residue, row["residual"]))
    return tables


def canonical(tables):
    def line(row):
        return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return {name: "".join(map(line, rows)).encode("ascii") for name, rows in tables.items()}


def manifest(files):
    return "".join(f"{hashlib.sha256(files[name]).hexdigest()}  data/{name}\n"
                   for name in sorted(files)).encode("ascii")


def check_files(files, sums, expected):
    check(files.keys() == expected.keys(), "unexpected or missing data file")
    check(sums == manifest(files), "digest mismatch")
    for name, content in files.items():
        check(content == expected[name], f"regeneration mismatch in {name}")


def verify(tables):
    field.verify_transform()
    vectors = []
    lti = tables["lti.jsonl"]
    systems = {}
    for row in tables["similarity.jsonl"]:
        rational.verify_similarity(row)
        field.verify_similarity(row)
        d = len(row["basis"])
        base = systems.setdefault((d, "diagonal"), row["modal"])
        check(base == row["modal"], "inconsistent modal system")
        systems[d, row["form"]] = row["target"]
    grid = {(d, form, length) for d in range(2, 6)
            for form in ("diagonal", "companion", "dense") for length in (1, 8, 13, 32, 33)}
    for row in lti:
        key = len(row["system"]["A"]), row["form"]
        check(systems.get(key) == row["system"], "unverified realization")
        case = (*key, len(row["x"]))
        check(case in grid, "repeated or unexpected system case")
        grid.remove(case)
        rational.verify_lti(row)
        vectors.append(("C", *field.verify_lti(row)))
    check(not grid, "missing system case")
    for row in tables["wrap.jsonl"]:
        rational.verify_wrap(row)
        field.verify_wrap(row)
    counts = {
        "rows": sum(map(len, tables.values())),
        "lti_cases": len(lti),
        "causal_samples": sum(len(r["y"]) for r in lti),
        "basis_changes": len(tables["similarity.jsonl"]),
        "wrap_cases": len(tables["wrap.jsonl"]),
        "aliased_bins": sum(sum(v != 0 for v in r["residual_mod"]) for r in tables["wrap.jsonl"]),
    }
    counts.update(scan.verify(tables))
    counts.update(stability.verify(tables))
    vectors.extend(("S", *v) for v in scan.vectors())
    return counts, vectors


def mutations(tables, expected):
    caught = scan.mutations() + stability.mutations()

    def reject(function, *args):
        nonlocal caught
        try:
            function(*args)
        except ValueError:
            caught += 1
        else:
            raise ValueError(f"missed mutation in {function.__name__}")

    # Each file must fail independently, even if a new manifest is supplied.
    sums = manifest(expected)
    for name, data in expected.items():
        changed = {**expected, name: data[:-1] + b" "}
        reject(check_files, changed, sums, expected)
        reject(check_files, changed, manifest(changed), expected)
    reject(check_files, {}, manifest({}), expected)
    reject(check_files, expected, sums[:-1], expected)

    # Mutate decoded certificates after all byte-level checks.
    def corrupt(table, validator, *paths):
        for path in paths:
            row = copy.deepcopy(tables[table + ".jsonl"][-1])
            target = row
            for key in path[:-1]:
                target = target[key]
            value = target[path[-1]]
            target[path[-1]] = value + 1 if isinstance(value, int) else str(Fraction(value) + 1)
            reject(validator, row)

    for module in (rational, field):
        corrupt("lti", module.verify_lti, ("system", "A", 0, 1), ("system", "B", 0),
                ("system", "C", 0), ("system", "D"), ("x", 1), ("kernel", 3), ("y", 1))
        corrupt("similarity", module.verify_similarity, ("num", 0), ("den", 2),
                ("target", "A", 1, 0), ("kernel", 3), ("basis", 0, 0))
        corrupt("wrap", module.verify_wrap, ("residual", 0), ("residual", -1))
    corrupt("lti", field.verify_lti, ("y_mod", 0), ("padded",))
    corrupt("wrap", field.verify_wrap, ("residual_mod", 1))
    corrupt("wrap", rational.verify_wrap, ("circular",), ("padded",))
    for n in (0, 3, 17):
        reject(field.transform, [0] * n)
    reject(field.residue, f"1/{field.P}")
    with patch.object(field, "G", 1):
        reject(field.verify_transform)

    # Fault the algorithms themselves while keeping the reference rows intact.
    row = tables["lti.jsonl"][-1]
    original = field.transform
    for direction in (False, True):
        def broken(values, inverse=False):
            result = original(values, inverse)
            if direction == inverse:
                result[-1] ^= 1
            return result
        with patch.object(field, "transform", broken):
            reject(field.verify_lti, row)

    advance = rational.recurrence
    with patch.object(rational, "recurrence", lambda s, x: advance(s._replace(D=0), x)):
        reject(rational.verify_lti, row)

    for name, key in (("scan.jsonl", "prefixes"), ("drift.jsonl", "blelloch_bits")):
        rows = copy.deepcopy(tables[name])
        rows[0][key].pop()
        reject(scan.verify, {**tables, name: rows})
    check(caught == 75, "incomplete mutation coverage")
    return caught


def run_native(program, vectors):
    def record(tag, a, b, result):
        return f"{tag} {len(a)} " + " ".join(map(str, a + b + result)) + "\n"

    payload = "".join(record(*v) for v in vectors)
    command = [program, "--vectors"]
    subprocess.run(command, input=payload, text=True, check=True)
    # Require a normal validation failure. A signal or sanitizer report is an error.
    invalid = ["", "X 1", "C 0", "S 1048577", "C 1 1 2", "S 1 -1 2 2",
               f"C 1 {field.P} 1 0", "C 1 1x 2 2", "C 1 2 3 7", "S 1 1 2 3"]
    for test in invalid:
        result = subprocess.run(command, input=test, text=True, capture_output=True)
        check(result.returncode == 1 and not result.stdout and result.stderr.startswith("FAIL ")
              and len(result.stderr.splitlines()) == 1, f"bad rejection {test!r} {result.stderr}")
    print(f"PASS native rejected {len(invalid)} invalid streams")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="rewrite JSONL and checksums")
    parser.add_argument("--native", type=Path, help="also check vectors in this executable")
    args = parser.parse_args()
    expected = canonical(generate())
    if args.generate:
        DATA.mkdir(exist_ok=True)
        for name, content in expected.items():
            (DATA / name).write_bytes(content)
        MANIFEST.write_bytes(manifest(expected))
    files = {p.name: p.read_bytes() for p in DATA.iterdir()}
    check_files(files, MANIFEST.read_bytes(), expected)
    tables = {name: [json.loads(line) for line in content.splitlines()]
              for name, content in files.items()}
    counts, vectors = verify(tables)
    counts["mutations_caught"] = mutations(tables, expected)
    print("PASS Python", *(f"{k}={v}" for k, v in counts.items()), flush=True)
    if args.native:
        run_native(args.native.resolve(), vectors)


if __name__ == "__main__":
    main()
