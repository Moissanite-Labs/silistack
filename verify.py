"""Validate the sealed JSON Lines datasets without importing the generators."""

import argparse
import ast
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
COUNTS = {"activation": 76, "network": 24, "precision": 18, "width": 72}
MUTATIONS = {"activation": 840, "network": 288, "precision": 369, "width": 504}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return 1
    raise RuntimeError(f"{fn.__name__} accepted corruption")


def inspect_sources():
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        require(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), path.name)


def check_manifest(files, manifest):
    paths = sorted(f"data/{name}.jsonl" for name in COUNTS)
    require(sorted(files) == paths, "unexpected dataset inventory")
    lines = manifest.decode("ascii").splitlines(keepends=True)
    require(len(lines) == len(paths), "manifest length")
    for line, path in zip(lines, paths):
        digest = hashlib.sha256(files[path]).hexdigest()
        require(line[:64] == digest and line[64:] == f"  {path}\n", f"manifest for {path}")


def types(value):
    if type(value) is dict:
        for child in value.values():
            types(child)
    elif type(value) is list:
        for child in value:
            types(child)
    else:
        require(value is None or type(value) in (int, str), "non-exact JSON scalar")


def parse(data, count):
    lines = data.decode("ascii").splitlines(keepends=True)
    require(len(lines) == len(set(lines)) == count, "wrong count or duplicate record")
    result = []
    for line in lines:
        row = json.loads(line)
        require(type(row) is dict, "record must be an object")
        types(row)
        # Byte equality also excludes duplicate keys, alternate encodings and CRLF.
        canonical = json.dumps(row, separators=(",", ":"), sort_keys=True)
        require(line == canonical + "\n", "non-canonical record")
        result.append(row)
    return result


def corruptions(files, manifest):
    n = rejects(check_manifest, files, manifest[:-1])
    n += rejects(check_manifest, files, manifest + manifest)
    for name, raw in files.items():
        damaged = bytes([raw[0] ^ 1]) + raw[1:]
        n += rejects(check_manifest, {**files, name: damaged}, manifest)
        n += rejects(check_manifest, {k: v for k, v in files.items() if k != name}, manifest)
    n += rejects(check_manifest, {**files, "extra": b""}, manifest)
    for malformed in (b'{"x":1,"x":2}\n', b'{"x":false}\n', b'{"x":1.0}\n',
                      b'{"x":NaN}\n', b'{}\r\n', b'{}', b'[]\n', b'\n'):
        n += rejects(parse, malformed, 1)
    return n + rejects(parse, b"{}\n{}\n", 2)


def coverage(name, records):
    if name == "width":
        dims = {r["d"] for r in records if r["dense"] == 4 * r["d"]}
        require(len(dims) == 21 and {768, 4096, 8192, 16384} <= dims, "model dimensions")
        for align in (64, 128, 256):
            subset = [r for r in records if r["multiple"] == align]
            shapes = {(r["d"], r["dense"]) for r in subset}
            standard = {(d, 4 * d) for d in dims}
            require(shapes == standard | {(512, n) for n in (1584, 1632, 1728)}, "alignment")
            require(any(2 * (2 * r["dense"] % (3 * align)) == 3 * align
                        for r in subset), "tie coverage")
    elif name == "network":
        ops = ("bilinear", "reglu", "swiglu", "geglu", "swiglu_gap", "geglu_gap")
        require(Counter(r["operator"] for r in records) == dict.fromkeys(ops, 4), "gates")
        for op in ops[-2:]:
            pairs = {(r["z"], r["alpha"]) for r in records if r["operator"] == op}
            require(pairs == {(z, a) for z in ("1", "-1") for a in ("2", "1/2")}, "gaps")
    elif name == "activation":
        groups = {key: [r for r in records if r["kind"] == key]
                  for key in ("point", "bound", "batch", "adam")}
        require({Fraction(r["x"]) for r in groups["point"]} ==
                {Fraction(i, 4) for i in range(-32, 33)}, "activation grid")
        require({r["name"] for r in groups["bound"]} ==
                {"rational", "hard", "squared_tail"}, "global bounds")
        require({len(r["w"]) for r in groups["batch"]} == {1, 2, 3, 4, 7, 13}, "batch widths")
        require({r["history"] for r in groups["adam"]} == {-1, 0}, "moment history")
    else:
        products = {(r["format"], int(r["g"]), r["activation"]) for r in records
                    if r["kind"] == "product"}
        cases = {"binary16": (255, 256, 260), "bfloat16": (260, 2**63, 2**64)}
        require(products == {(fmt, g, a) for fmt in cases for g in cases[fmt]
                             for a in ("silu", "bilinear")}, "overflow coverage")
        results = {(max(r["divisors"]), r["projection_error2"][1] == "0")
                   for r in records if r["kind"] == "balancing"}
        require(results == {(k, z) for k in (32, 64, 128) for z in (True, False)}, "INT8")


def native_row(row):
    """Evaluate the dispatched kernel's entire small batch over the rationals."""
    types(row)
    kind = row["kind"]
    divisor = row["divisor"]
    require(kind in ("bilinear", "reglu", "hardswish"), "kernel")
    require(divisor == (6 if kind == "hardswish" else 1), "fixed point scale")
    for field, b, d in (("x", 4, 8), ("wg", 8, 13), ("wu", 8, 13), ("wd", 13, 5),
                        ("z", 4, 13), ("y", 4, 5)):
        matrix = row[field]
        require(len(matrix) == b and all(len(line) == d for line in matrix), field)
        require(all(type(v) is int for line in matrix for v in line), field)
    for i, x in enumerate(row["x"]):
        z = []
        for g, u in zip(zip(*row["wg"]), zip(*row["wu"])):
            t = sum(a * b for a, b in zip(x, g))
            if kind == "reglu":
                t = max(0, t)
            elif kind == "hardswish":
                t *= min(1, max(0, Fraction(t + 3, 6)))
            z.append(t * sum(a * b for a, b in zip(x, u)))
        require([a * divisor for a in z] == row["z"][i], "native hidden")
        y = [sum(a * b for a, b in zip(z, col)) for col in zip(*row["wd"])]
        require([a * divisor for a in y] == row["y"][i], "native down")


def fixtures(path):
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    require([r["kind"] for r in rows] == ["bilinear", "reglu", "hardswish"], "fixture order")
    n = 0
    for row in rows:
        native_row(row)
        for key in ("z", "y"):
            mutant = deepcopy(row)
            mutant[key][-1][-1] ^= 1
            n += rejects(native_row, mutant)
        n += rejects(native_row, {**row, "divisor": row["divisor"] + 1})
    require(n == 9, "incomplete fixture suite")
    print(f"crosscheck batches={len(rows)} hidden=156 outputs=60 mutations={n} PASS")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="additional native fixture JSON Lines")
    args = parser.parse_args()
    inspect_sources()
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in (ROOT / "data").iterdir()}
    manifest = (ROOT / "SHA256SUMS").read_bytes()
    check_manifest(files, manifest)
    n = corruptions(files, manifest)
    require(n == 20, "incomplete integrity suite")
    print(f"integrity datasets={len(files)} mutations={n} PASS")
    for name, count in COUNTS.items():
        checker = runpy.run_path(str(ROOT / (name + "_verify.py")))
        verify = checker["verify"]
        records = parse(files[f"data/{name}.jsonl"], count)
        changes = 0
        for line, row in enumerate(records, 1):
            try:
                verify(row)
            except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError) as exc:
                raise ValueError(f"{name}.jsonl line {line} failed") from exc
            before = deepcopy(row)
            attempts = 0
            for altered in checker["mutations"](row):
                require(altered != before, "ineffective mutation")
                attempts += rejects(verify, altered)
            require(before == row and attempts > 0, "mutation protocol")
            changes += attempts
        require(changes == MUTATIONS[name], f"incomplete mutation suite for {name}")
        coverage(name, records)
        if name == "precision":
            ties = checker["midpoint_checks"]()
            require(ties == 31744 + 32640, "midpoint coverage")
            print(f"rounding midpoints={ties} PASS")
        print(f"{name} records={count} mutations={changes} PASS")
        n += changes
    if args.native:
        n += fixtures(args.native)
    print(f"python records={sum(COUNTS.values())} mutations_rejected={n} PASS")


if __name__ == "__main__":
    main()
