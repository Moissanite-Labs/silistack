"""Write deterministic certificates or verify a JSON Lines stream."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gauge
import hessian
import lattice
import native
import ternary


DEFAULT = ROOT / "data" / "certificates.jsonl"
FAMILIES = {m.__name__: m for m in (hessian, gauge, lattice, ternary)}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _invalid(token):
    raise ValueError(f"unexpected noninteger token {token!r}")


def parse(line):
    return json.loads(line, object_pairs_hook=_unique, parse_float=_invalid, parse_constant=_invalid)


def check(record, lib=None):
    if type(record) is not dict or type(record.get("kind")) is not str:
        raise ValueError("expected a certificate object")
    kind = record["kind"]
    if kind not in FAMILIES:
        raise ValueError("unknown family")
    FAMILIES[kind].verify(record)
    if kind == "lattice" and lib is not None:
        native.check_point(lib, list(map(Fraction, record["x"])), record["scale"], record["code2"])
    if kind == "ternary" and lib is not None:
        packed = ternary.Packed(len(record["matrix"]), len(record["x"]),
                                bytes.fromhex(record["masks"]), bytes.fromhex(record["signs"]))
        product = native.Product(lib, packed, record["scales"], record["x"])
        for path, name in native.PATHS.items():
            if path & lib.ternary_paths() and list(product.run(path)) != record["y"]:
                raise ValueError(f"product mismatch on {name}")


def generated():
    for family in FAMILIES.values():
        for record in family.records():
            check(record)
            yield json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"


def verify_file(path, lib):
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = parse(line)
                check(record, lib)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"line {number}: {exc}") from exc
            counts[record["kind"]] += 1
    if not counts:
        raise ValueError("empty corpus")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--write", action="store_true", help="regenerate the default corpus")
    parser.add_argument("--python-only", action="store_true", help="omit native replay")
    args = parser.parse_args()
    if args.write:
        if args.path != DEFAULT:
            parser.error("--write only applies to the default corpus")
        DEFAULT.write_text("".join(generated()), encoding="utf-8")
        return
    try:
        lib = None if args.python_only else native.library()
        counts = verify_file(args.path, lib)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    paths = [v for k, v in native.PATHS.items() if lib and k & lib.ternary_paths()]
    print(f"verified {sum(counts.values())} records {dict(counts)} paths={paths}")


if __name__ == "__main__":
    main()
