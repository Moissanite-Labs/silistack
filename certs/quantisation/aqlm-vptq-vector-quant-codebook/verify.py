"""Regenerate each suite in memory and check the committed proofs independently."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import additive
import binary16
import lattice
import reference

SUITES = {
    "additive": (additive.generate, reference.verify),
    "lattice": (lattice.generate, lattice.verify),
    "binary16": (binary16.generate, binary16.verify),
}
THEOREMS = {"additive", "storage", "crossover", "factorisation", "diagonal", "a2", "d4"}
COUNTEREXAMPLES = {"greedy", "collapse", "lut_drift", "argmin_reversal"}


def validate_types(value):
    if type(value) is dict and all(type(k) is str for k in value):
        for child in value.values():
            validate_types(child)
    elif type(value) is list:
        for child in value:
            validate_types(child)
    elif type(value) not in (str, int):
        raise ValueError("expected integer or string leaf")


def canonical(value):
    validate_types(value)
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def reject_real(token):
    raise ValueError(f"real number or non-finite value in certificate: {token}")


def parse(data):
    records = json.loads(data, parse_float=reject_real, parse_constant=reject_real)
    # Re-encoding also rules out duplicate keys, alternate encodings and trailing data.
    if canonical(records) != data:
        raise ValueError("expected canonical certificate bytes")
    return records


def regenerate(write):
    files = {}
    names = []
    for suite, (generate, check) in SUITES.items():
        records = generate()
        data = canonical(records)
        name = f"certificates/{suite}.json"
        check(parse(data if write else (ROOT / name).read_bytes()))
        files[name] = data
        names.extend(records)
    if len(set(names)) != len(names) or set(names) != THEOREMS | COUNTEREXAMPLES:
        raise ValueError("theorem and counterexample inventory mismatch")
    return files


def manifest(files):
    # Only deterministic inputs and proofs belong here. Timings and executables
    # are machine-dependent and never enter the release.
    payload = files.copy()
    for pattern in ("*.py", "Makefile", ".gitignore", "README.md", "LICENSE",
                    "native/*.[ch]", "native/Makefile"):
        for path in ROOT.glob(pattern):
            payload[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    return "".join(f"{sha256(data).hexdigest()}  {name}\n"
                   for name, data in sorted(payload.items())).encode("ascii")


def main(write):
    files = regenerate(write)
    files["SHA256SUMS"] = manifest(files)
    if write:
        (ROOT / "certificates").mkdir(exist_ok=True)
        for name, data in files.items():
            (ROOT / name).write_bytes(data)
    expected = {name for name in files if name.startswith("certificates/")}
    found = {path.relative_to(ROOT).as_posix() for path in (ROOT / "certificates").iterdir()}
    if found != expected:
        raise ValueError("missing or unexpected certificate file")
    for name, data in files.items():
        if (ROOT / name).read_bytes() != data:
            raise ValueError(f"{name} differs from byte-exact regeneration")
    print(f"Verified {len(THEOREMS)} theorems and {len(COUNTEREXAMPLES)} counterexamples. "
          "Regeneration and SHA256SUMS agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace proofs and manifest")
    main(parser.parse_args().write)
