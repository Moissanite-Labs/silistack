"""Regenerate canonical witnesses in memory. Only --write changes files."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import corpus
import generate_drift


def render():
    groups = defaultdict(list)
    for name, row in corpus.records():
        groups[name].append(row)
    groups["drift"] = list(generate_drift.records())
    manifest = []
    for name, rows in sorted(groups.items()):
        path = f"data/{name}.jsonl"
        lines = [json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                 for row in rows]
        blob = ("\n".join(lines) + "\n").encode("ascii")
        manifest.append(f"{sha256(blob).hexdigest()}  {path}\n")
        yield path, blob
    yield "SHA256SUMS", "".join(manifest).encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    if write:
        (ROOT / "data").mkdir(exist_ok=True)
    for file, blob in render():
        path = ROOT / file
        if write:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise SystemExit(f"regeneration differs in {file}")
    print("Wrote corpus and manifest" if write else "Regeneration matches byte for byte")


if __name__ == "__main__":
    main()
