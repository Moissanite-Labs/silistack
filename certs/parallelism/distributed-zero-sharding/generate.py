"""Deterministically build the datasets or compare every byte without writing."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace datasets and SHA256SUMS")
    args = parser.parse_args()
    files = {}
    for group in ("collectives", "memory", "obstructions", "optimizer"):
        source = runpy.run_path(str(ROOT / f"generate_{group}.py"))
        lines = [json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
                 for obj in source["rows"]()]
        files[f"data/{group}.jsonl"] = ("\n".join(lines) + "\n").encode("ascii")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode("ascii")
    if (ROOT / "data").is_symlink():
        raise ValueError("unexpected data symlink")
    if args.write:
        (ROOT / "data").mkdir(exist_ok=True)
    for name, data in files.items():
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f"unexpected symlink {name}")
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"regeneration mismatch in {name}")
    print("datasets written" if args.write else "byte-for-byte regeneration PASS")


if __name__ == "__main__":
    main()
