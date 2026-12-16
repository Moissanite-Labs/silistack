"""Recreate the complete corpus in memory, verify each claim and reject mutations."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = ROOT / "SHA256SUMS"


def local_module(name):
    # Keep isolated mode's import path intact.
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def encode(records):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":"),
                              allow_nan=False) + "\n" for r in records).encode("ascii")


def checksums(files):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  data/{name}\n"
                   for name, data in sorted(files.items())).encode("ascii")


def validate(files, manifest, expected):
    if set(files) != set(expected):
        raise ValueError("dataset inventory differs")
    if checksums(files) != manifest:
        raise ValueError("manifest mismatch")
    for name, data in files.items():
        if data != expected[name]:
            raise ValueError(f"{name} differs from the deterministic reconstruction")


def corruptions(expected):
    manifest = checksums(expected)
    name = next(iter(expected))
    raw = expected[name]
    damaged = {**expected, name: raw[:-1]}
    tests = [
        (expected, manifest[:-1]), (damaged, manifest), (damaged, checksums(damaged)),
        ({}, b""), ({**expected, "unknown.jsonl": raw}, manifest),
    ]
    for files, seal in tests:
        try:
            validate(files, seal, expected)
        except ValueError:
            continue
        raise RuntimeError("surviving dataset mutation")
    return len(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="write verified data and digests")
    parser.add_argument("--native", type=Path, help="also check this native executable")
    args = parser.parse_args()
    suites = {key: local_module(key) for key in ("attention", "cache", "sharing", "cross")}
    expected = {name + ".jsonl": encode(module.records()) for name, module in suites.items()}
    files = expected
    if not args.generate:
        files = {path.name: path.read_bytes() for path in DATA.glob("*.jsonl")}
        validate(files, MANIFEST.read_bytes(), expected)
    total = 0
    faults = corruptions(expected)
    for name, module in suites.items():
        rows = [json.loads(line) for line in files[name + ".jsonl"].splitlines()]
        if name == "cross":
            if args.native:
                count = module.run(args.native.resolve(), rows)
                rejected = module.invalid_inputs(args.native.resolve())
                print(f"native cross-check integers={count} discrepancies=0 rejected={rejected}")
            else:
                for case in rows:
                    module.protocol(case)
        else:
            for record in rows:
                module.verify(record)
        changes = module.mutations()
        print(f"{name} records={len(rows)} mutations={changes}")
        faults += changes
        total += len(rows)
    transitions = suites["cache"].exhaustive()
    serial = suites["cache"].stack_check()
    if (transitions, serial) != (2916, 3240):
        raise RuntimeError("incomplete cache coverage")
    if args.generate:
        DATA.mkdir(exist_ok=True)
        for name, data in expected.items():
            (DATA / name).write_bytes(data)
        MANIFEST.write_bytes(checksums(expected))
    print(f"PASS records={total} cache_transitions={transitions} "
          f"serial_steps={serial} mutations={faults}")


if __name__ == "__main__":
    main()
