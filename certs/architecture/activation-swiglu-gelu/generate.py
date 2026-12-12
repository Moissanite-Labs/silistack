"""Reproduce the committed datasets in memory. Only --write changes files."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent


def reproduce():
    output = {}
    manifest = []
    for topic in ("activation", "network", "precision", "width"):
        module = runpy.run_path(str(ROOT / (topic + "_generate.py")))
        lines = [json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                 for row in module["rows"]()]
        path = "data/" + topic + ".jsonl"
        raw = ("\n".join(lines) + "\n").encode("ascii")
        output[path] = raw
        manifest.append(hashlib.sha256(raw).hexdigest() + "  " + path + "\n")
    output["SHA256SUMS"] = "".join(manifest).encode("ascii")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace datasets and manifest")
    args = parser.parse_args()
    files = reproduce()
    if args.write:
        (ROOT / "data").mkdir(exist_ok=True)
        for path, raw in files.items():
            (ROOT / path).write_bytes(raw)
    for path, raw in files.items():
        if raw != (ROOT / path).read_bytes():
            raise SystemExit(f"reproduction mismatch in {path}")
    print(f"reproduction datasets={len(files) - 1} manifest=SHA256SUMS PASS")


if __name__ == "__main__":
    main()
