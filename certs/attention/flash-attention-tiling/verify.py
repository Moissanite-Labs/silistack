"""Build or validate the certificate bundle using only the standard library."""

import argparse
import hashlib
import json
from math import gcd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
# Isolated mode removes the script directory. Import only from this checkout.
sys.path.insert(0, str(ROOT))

import attention
import crosscheck
import mutations
import precision
import ring


SUITES = {"attention": attention, "native": crosscheck, "precision": precision, "ring": ring}


def serialize(rows):
    return b"".join((json.dumps(row, sort_keys=True, separators=(",", ":"),
                                allow_nan=False) + "\n").encode("ascii")
                    for row in rows)


def manifest(files):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  data/{name}.jsonl\n"
                   for name, data in sorted(files.items())).encode("ascii")


def validate(files, hashes):
    if set(files) != set(SUITES) or manifest(files) != hashes:
        raise ValueError("file set or SHA256SUMS differs")
    for name, module in SUITES.items():
        if files[name] != serialize(module.records()):
            raise ValueError(f"regenerated {name} data differs")


def check_bundle():
    files = {p.stem: p.read_bytes() for p in (ROOT / "data").glob("*.jsonl")}
    hashes = (ROOT / "SHA256SUMS").read_bytes()
    validate(files, hashes)
    return files, {name: [json.loads(line) for line in data.splitlines()]
                   for name, data in files.items()}


def integrity_tests(files):
    changed = {**files, "attention": files["attention"].replace(b'"base":"2"', b'"base":"3"', 1)}
    tests = [(changed, manifest(files)), (changed, manifest(changed)),
             (files, manifest(files)[:-1]), (dict(files, extra=b""), manifest(files))]
    for bad, hashes in tests:
        try:
            validate(bad, hashes)
        except ValueError:
            continue
        raise ValueError("integrity mutation survived")
    return len(tests)


def report(title, **fields):
    print(title, " ".join(f"{key}={value}" for key, value in fields.items()), flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--generate", action="store_true", help="replace data and hashes")
    group.add_argument("--native", type=Path, help="also test this native executable")
    group.add_argument("--native-only", type=Path, help="run just the native bridge tests")
    args = parser.parse_args()
    if args.generate:
        files = {name: serialize(module.records()) for name, module in SUITES.items()}
        (ROOT / "data").mkdir(exist_ok=True)
        for name, data in files.items():
            (ROOT / "data" / f"{name}.jsonl").write_bytes(data)
        (ROOT / "SHA256SUMS").write_bytes(manifest(files))
        return

    files, rows = check_bundle()
    report("data", **{name: len(rows[name]) for name in SUITES})
    if not args.native_only:
        report("attention", **attention.verify(rows["attention"]))
        ring.verify(rows["ring"])
        runs = pairs = 0
        for row in rows["ring"]:
            p, n = row["ranks"], len(row["q"])
            layouts = 2 * sum(gcd(s, p) == 1 for s in range(1, p + 1))
            runs += layouts
            pairs += layouts * (n * (n + 1) // 2)
        report("ring", runs=runs, pairs=pairs)
        precision.verify(rows["precision"])
        report("precision", intervals=precision.exhaustive())
        report("rejected", attention=mutations.self_test(), ring=ring.self_test(),
               precision=precision.self_test(), integrity=integrity_tests(files))
    binary = args.native or args.native_only
    if binary:
        report("crosscheck", **crosscheck.verify(rows["native"], binary.resolve()),
               rejected=crosscheck.self_test(binary.resolve()))
    print("PASS")


if __name__ == "__main__":
    run()
