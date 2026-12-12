"""Regenerate in memory by default. Only --write updates published files."""

import argparse
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parent
archive = run_path(str(ROOT / "proofs/archive.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--write", action="store_true")
    args = parser.parse_args()
    generated = {}
    for name, domain in archive["modules"]():
        raw = archive["encode"](domain["generate"]())
        domain["verify"](archive["decode"](raw))
        generated[f"certificates/{name}.json"] = raw
    directory = ROOT / "certificates"
    if args.write:
        directory.mkdir(exist_ok=True)
    if set(directory.glob("*.json")) - {ROOT / path for path in generated}:
        raise ValueError("unexpected certificate file")
    generated["SHA256SUMS"] = archive["manifest"](generated)
    for path, raw in generated.items():
        if args.write:
            (ROOT / path).write_bytes(raw)
        elif (ROOT / path).read_bytes() != raw:
            raise ValueError(f"regeneration differs in {path}")
    print("Certificates and SHA256SUMS", "written" if args.write else "match byte for byte")


if __name__ == "__main__":
    main()
