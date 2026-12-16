"""Verify the checked-in records, then compare a fresh build byte for byte."""

from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import FILES, ROOT, manifest, parse
import generate
import rounding
import strassen
import winograd


def read_files(root):
    folder = root / "certificates"
    if set(folder.iterdir()) != {folder / (name + ".json") for name in FILES}:
        raise ValueError("unexpected certificate inventory")
    files = {name: (folder / (name + ".json")).read_bytes() for name in FILES}
    if manifest(files) != (root / "SHA256SUMS").read_bytes():
        raise ValueError("digest mismatch")
    return files


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="directory of regenerated files")
    other = parser.parse_args().compare
    files = read_files(ROOT)
    records = {k: parse(raw) for k, raw in files.items()}
    winograd.verify(records["winograd"])
    strassen.verify(records["strassen"])
    rounding.verify(records["rounding"])
    if files != (read_files(other) if other else generate.render()):
        raise ValueError("regeneration changed certificate bytes")
    tiles = [d for t in records["winograd"]["tiles"] for d in t["dimensions"]]
    print(f"Winograd: {len(tiles)} minimal filtering identities, "
          f"{sum(t['coefficients'] for t in tiles)} coefficients, 1 growth bound")
    print("Strassen: 1 ordered ring identity, 1 recursive count")
    print("Verified 9 theorems and 3 counterexamples (swap, binary16, binary32)")


if __name__ == "__main__":
    main()
