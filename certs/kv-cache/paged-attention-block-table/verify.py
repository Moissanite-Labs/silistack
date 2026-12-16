"""Rebuild or independently replay the canonical certificate inputs."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load(name):
    # Isolated Python deliberately leaves the current directory off sys.path.
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def merge(groups):
    merged = {}
    for group in groups:
        overlap = merged.keys() & group.keys()
        if overlap:
            raise ValueError(f"duplicate keys {sorted(overlap)}")
        merged.update(group)
    return merged


def canonical(rows):
    return b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
         + "\n").encode("ascii") for row in rows
    )


def fixtures(expected, write):
    contents = {file: canonical(rows) for file, rows in expected.items()}
    manifest = "".join(
        f"{hashlib.sha256(content).hexdigest()}  data/{file}\n"
        for file, content in sorted(contents.items())
    ).encode("ascii")
    if write:
        DATA.mkdir(exist_ok=True)
        for file, content in contents.items():
            (DATA / file).write_bytes(content)
        (ROOT / "SHA256SUMS").write_bytes(manifest)

    if {path.name for path in DATA.iterdir()} != set(contents):
        raise ValueError("unexpected or missing file in data/")
    if (ROOT / "SHA256SUMS").read_bytes() != manifest:
        raise ValueError("manifest differs from deterministic reconstruction")
    data = {}
    for file, content in sorted(contents.items()):
        raw = (DATA / file).read_bytes()
        if raw != content:
            raise ValueError(f"noncanonical data in {file}")
        data[file] = [json.loads(line) for line in raw.splitlines()]
        if not data[file]:
            raise ValueError(f"empty dataset {file}")
        print(f"{file}  rows={len(data[file])}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true",
                        help="rewrite deterministic fixtures and SHA256SUMS before replay")
    args = parser.parse_args()
    attention, allocator, memory = map(load, ("attention", "allocator", "memory"))
    expected = merge(module.datasets() for module in (attention, allocator, memory))
    data = fixtures(expected, args.generate)
    results = merge((attention.verify(data), allocator.verify(data), memory.verify(data, allocator)))
    for label, count in sorted(results.items()):
        print(f"{label}={count}")
    print(f"PASS  rows={sum(map(len, data.values()))}")


if __name__ == "__main__":
    main()
